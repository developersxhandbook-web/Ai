"""
tokenizer/train_tokenizer.py
──────────────────────────────────────────────────────────────────────────────
Trains a SentencePiece BPE tokenizer on your corpus.

Run:
    python tokenizer/train_tokenizer.py

Outputs:
    tokenizer/tokenizer.model   ← binary model (used at runtime)
    tokenizer/tokenizer.vocab   ← human-readable vocabulary

Why SentencePiece BPE?
  • Self-contained (no internet, no pre-trained tokenizer needed)
  • Handles any language / domain
  • BPE is the standard for GPT-style models
  • Built-in special-token support
  • Fast: ~1 min for a 50 MB corpus
"""

import os
import sys

# Add parent dir to path so we can import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sentencepiece as spm
from config import TokenizerConfig


def train_tokenizer(cfg: TokenizerConfig = None):
    cfg = cfg or TokenizerConfig()

    if not os.path.exists(cfg.input_file):
        raise FileNotFoundError(
            f"Corpus not found: {cfg.input_file}\n"
            "Place your plain-text training data at data/corpus.txt"
        )

    os.makedirs(os.path.dirname(cfg.model_prefix), exist_ok=True)

    # ── Special tokens for SFT chat format ────────────────────────────────
    # These are added to the vocabulary as reserved pieces. They will be
    # assigned contiguous IDs just above the standard special tokens (pad=0,
    # unk=1, bos=2, eos=3), so they'll be IDs 4, 5, 6.
    user_defined_symbols = ",".join([
        cfg.user_token,
        cfg.assistant_token,
        cfg.end_token,
    ])

    print(f"[tokenizer] Training BPE tokenizer on {cfg.input_file}")
    print(f"[tokenizer] Vocab size: {cfg.vocab_size}")
    print(f"[tokenizer] Output: {cfg.model_prefix}.model")

    spm.SentencePieceTrainer.train(
        # ── Input ──────────────────────────────────────────────────────────
        input=cfg.input_file,
        model_prefix=cfg.model_prefix,
        model_type=cfg.model_type,

        # ── Vocabulary ─────────────────────────────────────────────────────
        vocab_size=cfg.vocab_size,
        character_coverage=cfg.character_coverage,

        # ── Special tokens ─────────────────────────────────────────────────
        pad_id=cfg.pad_id,
        unk_id=cfg.unk_id,
        bos_id=cfg.bos_id,
        eos_id=cfg.eos_id,
        user_defined_symbols=user_defined_symbols,

        # ── Text normalisation ─────────────────────────────────────────────
        # Keep whitespace (important for code / structured text)
        add_dummy_prefix=True,        # leading space on first token (GPT convention)
        remove_extra_whitespaces=True,
        normalization_rule_name="identity",   # no Unicode NFKC normalisation

        # ── Training size limits ───────────────────────────────────────────
        # For large corpora, SentencePiece can subsample for speed
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,

        # ── Byte fallback ──────────────────────────────────────────────────
        # If a character can't be represented, fall back to raw bytes.
        # This makes the tokenizer fully lossless (no UNK for well-formed UTF-8).
        byte_fallback=True,

        # ── BPE-specific ───────────────────────────────────────────────────
        split_by_unicode_script=True,
        split_by_number=True,
        split_digits=True,

        # ── Logging ────────────────────────────────────────────────────────
        minloglevel=1,
    )

    model_path = cfg.model_prefix + ".model"
    vocab_path = cfg.model_prefix + ".vocab"
    print(f"[tokenizer] ✓ Saved {model_path}")
    print(f"[tokenizer] ✓ Saved {vocab_path}")

    # Quick sanity check
    sp = spm.SentencePieceProcessor()
    sp.Load(model_path)
    test = "Hello, world! The quick brown fox jumps over the lazy dog."
    encoded = sp.encode(test)
    decoded = sp.decode(encoded)
    print(f"\n[tokenizer] Sanity check:")
    print(f"  Input:   {test!r}")
    print(f"  Encoded: {encoded[:10]} … ({len(encoded)} tokens)")
    print(f"  Decoded: {decoded!r}")
    print(f"  Round-trip OK: {decoded.strip() == test.strip()}")
    print(f"\n[tokenizer] Vocab size: {sp.get_piece_size()}")
    print(f"  pad={sp.pad_id()} unk={sp.unk_id()} bos={sp.bos_id()} eos={sp.eos_id()}")

    # Show special token IDs
    for tok in [cfg.user_token, cfg.assistant_token, cfg.end_token]:
        ids = sp.encode(tok)
        print(f"  {tok!r} → {ids}")


if __name__ == "__main__":
    train_tokenizer()
