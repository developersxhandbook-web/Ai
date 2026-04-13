"""
config.py — All hyperparameters in one place.
Tweak here; nothing else needs to change.
"""
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────
@dataclass
class ModelConfig:
    # Vocabulary (must match tokenizer vocab_size in TokenizerConfig)
    vocab_size: int = 16_000

    # Transformer dimensions
    d_model: int = 512          # embedding / hidden size
    n_heads: int = 8            # attention heads  (d_model must be divisible)
    n_layers: int = 6           # transformer blocks
    d_ff_mult: int = 4          # MLP hidden = d_model * d_ff_mult (SwiGLU uses 2/3 of this internally)

    # Sequence length
    max_seq_len: int = 512      # context window during training

    # Regularisation
    dropout: float = 0.10       # applied in attention + MLP

    # Weight tying: share token embedding weights with final linear layer
    # Saves ~8 M params and generally improves small-model perplexity
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        # SwiGLU uses two projections; we keep total param count ≈ d_model * d_ff_mult
        # by setting inner dim to (d_ff_mult * d_model * 2) // 3
        return (self.d_ff_mult * self.d_model * 2) // 3


# ─────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────
@dataclass
class TokenizerConfig:
    vocab_size: int = 16_000
    model_prefix: str = "tokenizer/tokenizer"   # output path (no extension)
    input_file: str = "data/corpus.txt"
    model_type: str = "bpe"                     # BPE is best for LM tasks
    character_coverage: float = 0.9995          # covers most English characters
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    # Special tokens added for SFT chat format
    user_token: str = "<|user|>"
    assistant_token: str = "<|assistant|>"
    end_token: str = "<|end|>"


# ─────────────────────────────────────────────
# Pre-training
# ─────────────────────────────────────────────
@dataclass
class TrainConfig:
    # Data
    data_path: str = "data/corpus.txt"
    tokenizer_model: str = "tokenizer/tokenizer.model"
    val_fraction: float = 0.05          # fraction of tokens held out for validation

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 500               # save checkpoint every N optimizer steps
    eval_every: int = 100               # evaluate on val set every N steps
    log_every: int = 20                 # print training loss every N steps
    keep_last_n: int = 3                # keep only the last N checkpoints

    # Training loop
    max_steps: int = 10_000             # total optimizer steps
    warmup_steps: int = 400             # linear LR warmup
    grad_clip: float = 1.0              # gradient norm clipping

    # Batch / sequence
    batch_size: int = 16                # sequences per batch (before accumulation)
    grad_accum_steps: int = 4           # effective batch = batch_size × grad_accum_steps = 64
    seq_len: int = 512                  # must be ≤ ModelConfig.max_seq_len

    # Optimiser
    lr: float = 3e-4                    # peak learning rate
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8

    # Hardware
    device: str = "cuda"                # "cuda" | "cpu" | "mps"
    dtype: str = "bfloat16"             # "bfloat16" | "float16" | "float32"
    # bfloat16 preferred (Ampere+); fall back to float16 for older GPUs

    # Reproducibility
    seed: int = 42


# ─────────────────────────────────────────────
# Supervised Fine-Tuning
# ─────────────────────────────────────────────
@dataclass
class SFTConfig:
    sft_data_path: str = "data/sft_data.jsonl"
    base_checkpoint: Optional[str] = None   # if None, uses latest in checkpoint_dir
    checkpoint_dir: str = "checkpoints"
    tokenizer_model: str = "tokenizer/tokenizer.model"
    output_name: str = "sft_final.pt"

    max_steps: int = 1_000
    warmup_steps: int = 50
    batch_size: int = 4
    grad_accum_steps: int = 8           # effective batch = 32
    seq_len: int = 512

    lr: float = 1e-4                    # lower LR to avoid forgetting pretraining
    weight_decay: float = 0.05
    grad_clip: float = 1.0

    device: str = "cuda"
    dtype: str = "bfloat16"
    seed: int = 42
    log_every: int = 10
    save_every: int = 200


# ─────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────
@dataclass
class InferenceConfig:
    checkpoint: Optional[str] = None    # if None, auto-detect latest
    checkpoint_dir: str = "checkpoints"
    tokenizer_model: str = "tokenizer/tokenizer.model"
    device: str = "cuda"
    dtype: str = "bfloat16"

    # Generation defaults (all overridable at runtime)
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95                 # nucleus sampling
    repetition_penalty: float = 1.1


# ─────────────────────────────────────────────
# Convenience: instantiate all configs at once
# ─────────────────────────────────────────────
model_cfg = ModelConfig()
tok_cfg = TokenizerConfig()
train_cfg = TrainConfig()
sft_cfg = SFTConfig()
infer_cfg = InferenceConfig()
