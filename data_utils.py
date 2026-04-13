"""
utils/data_utils.py
──────────────────────────────────────────────────────────────────────────────
Everything related to turning raw text into batches of (input_ids, targets).

Key classes:
  TokenizedDataset  – memory-maps a flat token array, serves (x, y) windows
  SFTDataset        – wraps JSONL chat data, masks prompt tokens in loss
  get_dataloaders   – convenience factory

Design choices:
  • Tokens are stored as a numpy uint16 array — 2 bytes/token vs 4 for int32.
    A 50 M-token corpus fits in ~100 MB RAM.
  • Train/val split is done by index, not by shuffling — keeps training
    distribution contiguous (better for language modelling).
  • SFTDataset pads/truncates to seq_len and builds a loss_mask so the model
    only trains on the assistant's response tokens.
"""

import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────
# Tokenizer wrapper
# ─────────────────────────────────────────────────────────────

class Tokenizer:
    """
    Thin wrapper around a SentencePiece model with helpers for
    the special tokens used in SFT.
    """

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)

        # Core IDs (must match TokenizerConfig)
        self.pad_id = self.sp.pad_id()   # 0
        self.unk_id = self.sp.unk_id()   # 1
        self.bos_id = self.sp.bos_id()   # 2
        self.eos_id = self.sp.eos_id()   # 3

        # Chat-format special tokens
        # SentencePiece stores them as normal pieces if added at training time
        self._user_tok      = "<|user|>"
        self._assistant_tok = "<|assistant|>"
        self._end_tok       = "<|end|>"

        self.user_id      = self._tok_id(self._user_tok)
        self.assistant_id = self._tok_id(self._assistant_tok)
        self.end_id       = self._tok_id(self._end_tok)

        self.vocab_size = self.sp.get_piece_size()

    def _tok_id(self, token: str) -> int:
        ids = self.sp.encode(token)
        return ids[0] if ids else self.unk_id

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        # Filter out special tokens before decoding
        filtered = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id,
                                                  self.user_id, self.assistant_id, self.end_id)]
        return self.sp.decode(filtered)

    def decode_raw(self, ids: list[int]) -> str:
        """Decode without filtering special tokens (useful for debugging)."""
        return self.sp.decode(ids)


# ─────────────────────────────────────────────────────────────
# Pre-training dataset
# ─────────────────────────────────────────────────────────────

class TokenizedDataset(Dataset):
    """
    Serves fixed-length overlapping windows from a flat token array.

    The token array is pre-computed once and stored in a .npy cache file.
    Subsequent runs load the cache directly (~10× faster for large corpora).

    Each item: (input_ids, targets)
      input_ids = tokens[i : i + seq_len]
      targets   = tokens[i+1 : i + seq_len + 1]   ← shifted by 1 (next-token)
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Tokenizer,
        seq_len: int,
        split: str = "train",        # "train" | "val"
        val_fraction: float = 0.05,
        stride: Optional[int] = None,  # step between windows; defaults to seq_len
    ):
        self.seq_len = seq_len
        self.stride = stride or seq_len  # non-overlapping by default

        # ── Load or build token cache ──────────────────────────────────────
        cache_path = Path(data_path).with_suffix(".tokens.npy")

        if cache_path.exists():
            print(f"[dataset] Loading token cache from {cache_path}")
            tokens = np.load(str(cache_path))
        else:
            print(f"[dataset] Tokenizing {data_path} …")
            with open(data_path, "r", encoding="utf-8") as f:
                text = f.read()
            ids = tokenizer.encode(text, add_bos=True)
            tokens = np.array(ids, dtype=np.uint16)
            np.save(str(cache_path), tokens)
            print(f"[dataset] Saved {len(tokens):,} tokens to {cache_path}")

        # ── Train / val split ─────────────────────────────────────────────
        n_val = max(seq_len + 1, int(len(tokens) * val_fraction))
        if split == "train":
            self.tokens = tokens[: len(tokens) - n_val]
        else:
            self.tokens = tokens[len(tokens) - n_val :]

        print(f"[dataset] {split}: {len(self.tokens):,} tokens "
              f"→ {self._n_windows():,} windows of length {seq_len}")

    def _n_windows(self) -> int:
        return max(0, (len(self.tokens) - self.seq_len - 1) // self.stride)

    def __len__(self) -> int:
        return self._n_windows()

    def __getitem__(self, idx: int):
        start = idx * self.stride
        x = self.tokens[start          : start + self.seq_len    ].astype(np.int64)
        y = self.tokens[start + 1      : start + self.seq_len + 1].astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


# ─────────────────────────────────────────────────────────────
# SFT dataset
# ─────────────────────────────────────────────────────────────

class SFTDataset(Dataset):
    """
    Reads JSONL file with {"prompt": ..., "response": ...} entries.

    Each sample is formatted as:
        <|user|> {prompt} <|assistant|> {response} <|end|>

    The loss_mask is 0 for all prompt tokens (including the user tag) and 1
    for the response tokens starting from <|assistant|> onward. This ensures
    the model only learns to predict assistant outputs, not to parrot prompts.
    """

    TEMPLATE = "{user_tok} {prompt} {asst_tok} {response} {end_tok}"

    def __init__(self, data_path: str, tokenizer: Tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len   = seq_len
        self.samples   = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self.samples.append((obj["prompt"], obj["response"]))

        print(f"[sft] Loaded {len(self.samples):,} examples from {data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        prompt, response = self.samples[idx]
        tok = self.tokenizer

        # Build token sequences for prompt part and response part separately
        # so we can accurately mark the boundary for loss masking
        prompt_ids = (
            [tok.user_id]
            + tok.encode(prompt)
            + [tok.assistant_id]
        )
        response_ids = tok.encode(response) + [tok.end_id]

        full_ids   = prompt_ids + response_ids
        loss_mask  = [0] * len(prompt_ids) + [1] * len(response_ids)

        # Truncate or pad to seq_len
        if len(full_ids) >= self.seq_len:
            full_ids  = full_ids[:self.seq_len]
            loss_mask = loss_mask[:self.seq_len]
        else:
            pad_len    = self.seq_len - len(full_ids)
            full_ids  += [tok.pad_id] * pad_len
            loss_mask += [0] * pad_len

        input_ids = torch.tensor(full_ids[:-1], dtype=torch.long)
        targets   = torch.tensor(full_ids[1:],  dtype=torch.long)
        mask      = torch.tensor(loss_mask[1:], dtype=torch.float)

        # Replace padding in targets with -1 (ignored by cross_entropy)
        targets[targets == tok.pad_id] = -1

        return input_ids, targets, mask


# ─────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────

def get_pretrain_dataloaders(
    data_path: str,
    tokenizer: Tokenizer,
    seq_len: int,
    batch_size: int,
    val_fraction: float = 0.05,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:

    train_ds = TokenizedDataset(data_path, tokenizer, seq_len, split="train",
                                val_fraction=val_fraction)
    val_ds   = TokenizedDataset(data_path, tokenizer, seq_len, split="val",
                                val_fraction=val_fraction)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_dl, val_dl


def get_sft_dataloaders(
    data_path: str,
    tokenizer: Tokenizer,
    seq_len: int,
    batch_size: int,
    val_fraction: float = 0.1,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:

    ds = SFTDataset(data_path, tokenizer, seq_len)

    # Simple random split
    n_val   = max(1, int(len(ds) * val_fraction))
    n_train = len(ds) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_dl, val_dl


# ─────────────────────────────────────────────────────────────
# Infinite data iterator (for step-based training)
# ─────────────────────────────────────────────────────────────

def infinite_loader(dl: DataLoader):
    """Cycle through a DataLoader forever, reshuffling each epoch."""
    while True:
        yield from dl
