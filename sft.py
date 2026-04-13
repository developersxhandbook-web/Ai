"""
sft.py — Supervised Fine-Tuning for chat format
──────────────────────────────────────────────────────────────────────────────
Loads a pre-trained checkpoint and continues training on labelled chat data.

Key differences from pre-training:
  1. Lower learning rate (1e-4 vs 3e-4) — avoid "forgetting" pretraining
  2. Loss mask: only penalise tokens in the assistant's response
  3. Shorter training (1 k steps typical) — SFT data is small
  4. Uses SFTDataset which formats examples as:
       <|user|> prompt <|assistant|> response <|end|>

Data format (data/sft_data.jsonl) — one JSON object per line:
    {"prompt": "What is 2+2?", "response": "2 + 2 = 4."}
    {"prompt": "Tell me a joke.", "response": "Why did the chicken cross the road? To get to the other side!"}

Run:
    python sft.py
    python sft.py --base checkpoints/step_10000.pt
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler

from config import ModelConfig, SFTConfig, model_cfg, sft_cfg
from model.transformer import GPT
from utils.data_utils import Tokenizer, get_sft_dataloaders, infinite_loader


def get_lr(step: int, cfg: SFTConfig) -> float:
    """Same cosine schedule as pretraining but with SFT config values."""
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (0.1 + 0.9 * cosine)


def find_base_checkpoint(cfg: SFTConfig) -> str:
    """Find the latest checkpoint in checkpoint_dir if no explicit path given."""
    if cfg.base_checkpoint and os.path.exists(cfg.base_checkpoint):
        return cfg.base_checkpoint
    ckpts = sorted(Path(cfg.checkpoint_dir).glob("step_*.pt"))
    if not ckpts:
        raise FileNotFoundError(
            "No checkpoint found. Run train.py first, or specify --base path/to/ckpt.pt"
        )
    return str(ckpts[-1])


@torch.no_grad()
def evaluate_sft(model, val_iter, device, dtype_ctx, n_batches=10):
    model.eval()
    total, count = 0.0, 0
    for _ in range(n_batches):
        try:
            x, y, mask = next(val_iter)
        except StopIteration:
            break
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        with dtype_ctx:
            _, loss = model(x, y, loss_mask=mask)
        if loss is not None:
            total += loss.item()
            count += 1
    model.train()
    return total / max(count, 1)


def sft(base_ckpt: str | None = None, m_cfg: ModelConfig = None, s_cfg: SFTConfig = None):
    m_cfg = m_cfg or model_cfg
    s_cfg = s_cfg or sft_cfg

    torch.manual_seed(s_cfg.seed)
    device = s_cfg.device

    # ── dtype ─────────────────────────────────────────────────────────────
    if s_cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        s_cfg.dtype = "float16"
    pt_dtype = {"float32": torch.float32, "float16": torch.float16,
                "bfloat16": torch.bfloat16}[s_cfg.dtype]
    use_amp  = s_cfg.dtype in ("float16", "bfloat16")
    dtype_ctx = torch.autocast(device_type=device.split(":")[0], dtype=pt_dtype, enabled=use_amp)
    scaler = GradScaler(enabled=(s_cfg.dtype == "float16"))

    # ── Load base checkpoint ───────────────────────────────────────────────
    base_path = base_ckpt or find_base_checkpoint(s_cfg)
    print(f"[sft] Loading base model from {base_path}")
    ckpt = torch.load(base_path, map_location=device)

    # Reconstruct model config from checkpoint if available
    if "model_config" in ckpt:
        from dataclasses import fields
        saved_cfg = ckpt["model_config"]
        for f in fields(m_cfg):
            if f.name in saved_cfg:
                setattr(m_cfg, f.name, saved_cfg[f.name])

    model = GPT(m_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[sft] Model loaded — {model.num_params()/1e6:.1f} M params")

    # ── Optimiser ─────────────────────────────────────────────────────────
    decay_params   = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() <  2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params,   "weight_decay": s_cfg.weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=s_cfg.lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    # ── Data ──────────────────────────────────────────────────────────────
    if not os.path.exists(s_cfg.sft_data_path):
        raise FileNotFoundError(
            f"SFT data not found: {s_cfg.sft_data_path}\n"
            "Create data/sft_data.jsonl with {\"prompt\": ..., \"response\": ...} lines."
        )

    tokenizer = Tokenizer(s_cfg.tokenizer_model)
    train_dl, val_dl = get_sft_dataloaders(
        s_cfg.sft_data_path, tokenizer,
        seq_len=s_cfg.seq_len,
        batch_size=s_cfg.batch_size,
    )
    train_iter = infinite_loader(train_dl)
    val_iter   = infinite_loader(val_dl)

    print(f"[sft] Training for {s_cfg.max_steps} steps | "
          f"effective batch {s_cfg.batch_size * s_cfg.grad_accum_steps}\n")

    # ── SFT loop ──────────────────────────────────────────────────────────
    model.train()
    best_val_loss = float("inf")
    t0 = time.time()
    running_loss = 0.0

    for step in range(s_cfg.max_steps):
        lr = get_lr(step, s_cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(s_cfg.grad_accum_steps):
            x, y, mask = next(train_iter)
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            with dtype_ctx:
                _, loss = model(x, y, loss_mask=mask)
                loss = loss / s_cfg.grad_accum_steps

            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), s_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running_loss += accum_loss

        if step % s_cfg.log_every == 0 and step > 0:
            elapsed = time.time() - t0
            print(f"  sft step {step:5d} | loss {running_loss/s_cfg.log_every:.4f} | lr {lr:.2e}")
            running_loss = 0.0
            t0 = time.time()

        if step % s_cfg.save_every == 0 and step > 0:
            val_loss = evaluate_sft(model, val_iter, device, dtype_ctx)
            print(f"\n  [sft val] step {step} | val_loss {val_loss:.4f}\n")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                out_path = os.path.join(s_cfg.checkpoint_dir, s_cfg.output_name)
                os.makedirs(s_cfg.checkpoint_dir, exist_ok=True)
                torch.save({
                    "step": step,
                    "model_state": model.state_dict(),
                    "val_loss": val_loss,
                    "model_config": vars(m_cfg),
                }, out_path)
                print(f"  [sft] ✓ Saved best model → {out_path}")

    # Save final model
    out_path = os.path.join(s_cfg.checkpoint_dir, s_cfg.output_name)
    torch.save({
        "step": s_cfg.max_steps,
        "model_state": model.state_dict(),
        "val_loss": best_val_loss,
        "model_config": vars(m_cfg),
    }, out_path)
    print(f"\n[sft] ✓ Done. Final model saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyGPT supervised fine-tuning")
    parser.add_argument("--base", type=str, default=None,
                        help="Base pre-trained checkpoint (default: latest in checkpoints/)")
    args = parser.parse_args()
    sft(base_ckpt=args.base)
