"""
train.py — Pre-training loop
──────────────────────────────────────────────────────────────────────────────
Trains the GPT model on your corpus via next-token prediction.

Features:
  • Mixed precision (bfloat16 or float16) via torch.autocast
  • Gradient accumulation to simulate large effective batch sizes
  • Cosine learning rate schedule with linear warmup
  • Gradient norm clipping (prevents exploding gradients on small data)
  • Periodic validation loss + perplexity logging
  • Checkpoint saving / loading (resume from interruption)
  • Early stopping if val loss doesn't improve for patience steps

Run:
    python train.py
    python train.py --resume checkpoints/step_5000.pt
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler

from config import ModelConfig, TrainConfig, model_cfg, train_cfg
from model.transformer import GPT
from utils.data_utils import Tokenizer, get_pretrain_dataloaders, infinite_loader


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: TrainConfig) -> float:
    """
    Cosine LR schedule with linear warmup.
    - 0 → warmup_steps: linear ramp from 0 to lr
    - warmup_steps → max_steps: cosine decay from lr to lr/10
    """
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (0.1 + 0.9 * cosine)  # minimum LR = lr / 10


def save_checkpoint(
    step: int,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    val_loss: float,
    cfg_m: ModelConfig,
    cfg_t: TrainConfig,
    keep_last_n: int = 3,
):
    os.makedirs(cfg_t.checkpoint_dir, exist_ok=True)
    path = os.path.join(cfg_t.checkpoint_dir, f"step_{step:07d}.pt")
    torch.save({
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_loss": val_loss,
        "model_config": vars(cfg_m),
        "train_config": vars(cfg_t),
    }, path)
    print(f"  [ckpt] Saved {path}  (val_loss={val_loss:.4f})")

    # Prune old checkpoints
    ckpts = sorted(Path(cfg_t.checkpoint_dir).glob("step_*.pt"))
    for old in ckpts[:-keep_last_n]:
        old.unlink()
        print(f"  [ckpt] Removed {old}")


def load_checkpoint(path: str, model: GPT, optimizer=None, device="cuda"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    step = ckpt.get("step", 0)
    print(f"[resume] Loaded checkpoint {path} at step {step}")
    return step


def latest_checkpoint(ckpt_dir: str) -> str | None:
    ckpts = sorted(Path(ckpt_dir).glob("step_*.pt"))
    return str(ckpts[-1]) if ckpts else None


@torch.no_grad()
def evaluate(model: GPT, val_iter, device: str, dtype_ctx, n_batches: int = 20) -> float:
    """Run n_batches of validation and return mean loss."""
    model.eval()
    total_loss, count = 0.0, 0
    for _ in range(n_batches):
        try:
            x, y = next(val_iter)
        except StopIteration:
            break
        x, y = x.to(device), y.to(device)
        with dtype_ctx:
            _, loss = model(x, y)
        total_loss += loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


# ─────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────

def train(resume: str | None = None, m_cfg: ModelConfig = None, t_cfg: TrainConfig = None):
    m_cfg = m_cfg or model_cfg
    t_cfg = t_cfg or train_cfg

    torch.manual_seed(t_cfg.seed)
    device = t_cfg.device

    # ── dtype / autocast setup ────────────────────────────────────────────
    # bfloat16 is preferred on Ampere+ (3090, 4090, A100).
    # Fall back to float16 if bfloat16 is not supported.
    if t_cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        print("[train] bfloat16 not supported on this GPU, falling back to float16")
        t_cfg.dtype = "float16"

    pt_dtype = {"float32": torch.float32, "float16": torch.float16,
                "bfloat16": torch.bfloat16}[t_cfg.dtype]
    use_amp  = t_cfg.dtype in ("float16", "bfloat16")
    dtype_ctx = torch.autocast(device_type=device.split(":")[0], dtype=pt_dtype, enabled=use_amp)
    # GradScaler only needed for float16 (bfloat16 has a wide enough exponent range)
    scaler = GradScaler(enabled=(t_cfg.dtype == "float16"))

    # ── Model ─────────────────────────────────────────────────────────────
    print(f"\n[train] Building model …")
    model = GPT(m_cfg).to(device)
    n_params = model.num_params()
    print(f"[train] Parameters: {n_params / 1e6:.1f} M")
    print(f"[train] Model config: d={m_cfg.d_model}, L={m_cfg.n_layers}, "
          f"H={m_cfg.n_heads}, ctx={m_cfg.max_seq_len}")

    # ── Optimiser ─────────────────────────────────────────────────────────
    # Separate weight decay: apply only to weight matrices, not biases / LN params
    decay_params  = [p for n, p in model.named_parameters()
                     if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params,   "weight_decay": t_cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    print(f"[train] Decayed params: {sum(p.numel() for p in decay_params)/1e6:.1f} M")
    print(f"[train] No-decay params: {sum(p.numel() for p in nodecay_params)/1e6:.1f} M")

    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=t_cfg.lr,
        betas=(t_cfg.beta1, t_cfg.beta2),
        eps=t_cfg.eps,
        fused=(device == "cuda"),   # fused AdamW kernel (faster, PyTorch ≥ 2.0)
    )

    # ── (Optional) Resume ─────────────────────────────────────────────────
    start_step = 0
    if resume:
        start_step = load_checkpoint(resume, model, optimizer, device)
    elif os.path.isdir(t_cfg.checkpoint_dir):
        latest = latest_checkpoint(t_cfg.checkpoint_dir)
        if latest:
            print(f"[train] Auto-resuming from {latest}")
            start_step = load_checkpoint(latest, model, optimizer, device)

    # ── Data ──────────────────────────────────────────────────────────────
    tokenizer = Tokenizer(t_cfg.tokenizer_model)
    train_dl, val_dl = get_pretrain_dataloaders(
        t_cfg.data_path, tokenizer,
        seq_len=t_cfg.seq_len,
        batch_size=t_cfg.batch_size,
        val_fraction=t_cfg.val_fraction,
    )
    train_iter = infinite_loader(train_dl)
    val_iter   = infinite_loader(val_dl)

    effective_batch = t_cfg.batch_size * t_cfg.grad_accum_steps
    tokens_per_step = effective_batch * t_cfg.seq_len
    print(f"\n[train] Effective batch: {effective_batch} seqs = {tokens_per_step:,} tokens/step")
    print(f"[train] Max steps: {t_cfg.max_steps}  |  Total tokens: "
          f"{t_cfg.max_steps * tokens_per_step / 1e6:.1f} M")
    print(f"[train] Device: {device}  |  dtype: {t_cfg.dtype}\n")

    # ── Training loop ─────────────────────────────────────────────────────
    model.train()
    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit   = 5   # stop if val loss doesn't improve for 5 evals
    t0 = time.time()
    running_loss = 0.0

    for step in range(start_step, t_cfg.max_steps):
        # Update learning rate
        lr = get_lr(step, t_cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # ── Gradient accumulation inner loop ──────────────────────────────
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(t_cfg.grad_accum_steps):
            x, y = next(train_iter)
            x, y = x.to(device), y.to(device)

            with dtype_ctx:
                _, loss = model(x, y)
                loss = loss / t_cfg.grad_accum_steps  # normalize for accumulation

            scaler.scale(loss).backward()
            accum_loss += loss.item()

        # ── Optimizer step ────────────────────────────────────────────────
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        running_loss += accum_loss

        # ── Logging ───────────────────────────────────────────────────────
        if step % t_cfg.log_every == 0 and step > 0:
            elapsed    = time.time() - t0
            tokens_sec = t_cfg.log_every * tokens_per_step / elapsed
            avg_loss   = running_loss / t_cfg.log_every
            print(f"step {step:7d} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                  f"gnorm {grad_norm:.3f} | {tokens_sec/1e3:.1f}k tok/s")
            running_loss = 0.0
            t0 = time.time()

        # ── Validation ────────────────────────────────────────────────────
        if step % t_cfg.eval_every == 0 and step > 0:
            val_loss = evaluate(model, val_iter, device, dtype_ctx)
            val_ppl  = math.exp(min(val_loss, 20))
            print(f"\n{'─'*60}")
            print(f"  VAL  step {step:7d} | loss {val_loss:.4f} | ppl {val_ppl:.1f}")
            print(f"{'─'*60}\n")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience_limit:
                    print(f"[train] Early stopping at step {step} "
                          f"(val loss hasn't improved for {patience_limit} evals)")
                    save_checkpoint(step, model, optimizer, val_loss, m_cfg, t_cfg,
                                    t_cfg.keep_last_n)
                    return

        # ── Checkpoint ────────────────────────────────────────────────────
        if step % t_cfg.save_every == 0 and step > 0:
            val_loss = evaluate(model, val_iter, device, dtype_ctx, n_batches=5)
            save_checkpoint(step, model, optimizer, val_loss, m_cfg, t_cfg, t_cfg.keep_last_n)

    # Final checkpoint
    val_loss = evaluate(model, val_iter, device, dtype_ctx)
    save_checkpoint(t_cfg.max_steps, model, optimizer, val_loss, m_cfg, t_cfg, t_cfg.keep_last_n)
    print(f"\n[train] ✓ Training complete. Best val loss: {best_val_loss:.4f}")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyGPT pre-training")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override max_steps from config")
    args = parser.parse_args()

    if args.steps:
        train_cfg.max_steps = args.steps

    train(resume=args.resume)
