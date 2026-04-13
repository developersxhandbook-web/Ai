"""
model/transformer.py
──────────────────────────────────────────────────────────────────────────────
Full GPT-style causal language model.

Building blocks (bottom-up):
  RoPE              – Rotary positional embeddings (no learned position params)
  CausalSelfAttention – Multi-head attention with causal mask
  SwiGLUMLP         – Feed-forward block with SwiGLU gating
  TransformerBlock  – LayerNorm → Attention + LayerNorm → MLP (pre-norm)
  GPT               – Embedding + N blocks + final LN + LM head

Design notes:
  • Pre-norm (LN before sublayer) for training stability
  • RoPE instead of learned absolute positions — generalises better
  • SwiGLU: gated activation, empirically better than GeLU at same size
  • Weight tying between token embedding and LM head (saves ~8 M params)
  • Causal mask built once and cached on the module (not recomputed each step)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ─────────────────────────────────────────────────────────────
# Rotary Positional Embeddings (RoPE)
# ─────────────────────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    """
    Pre-computes cos/sin tables for RoPE and applies them to Q and K.

    RoPE rotates pairs of dimensions in the query/key vectors by an angle
    that grows with position. This gives the dot-product an implicit
    relative-position encoding without any learned parameters.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: int = 10_000):
        super().__init__()
        # Frequencies: θ_i = 1 / 10000^(2i / head_dim)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute the full cos/sin table up to max_seq_len
        self._build_cache(max_seq_len, head_dim)

    def _build_cache(self, seq_len: int, head_dim: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)          # (seq_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)        # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])  # (1,1,S,D)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Rotate the last dimension: [x1, x2, ...] → [-x2, x1, ...]"""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        q, k: (batch, heads, seq_len, head_dim)
        Returns rotated q and k.
        """
        seq_len = q.shape[2]
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin
        return q_rot.to(q.dtype), k_rot.to(k.dtype)


# ─────────────────────────────────────────────────────────────
# Causal Self-Attention
# ─────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal (autoregressive) mask.

    Steps:
      1. Project input → Q, K, V   (all in one fused linear for efficiency)
      2. Reshape to (batch, heads, seq, head_dim)
      3. Apply RoPE to Q and K
      4. Scaled dot-product attention with causal mask
      5. Re-shape and project back to d_model
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model

        # Fused QKV projection (3× d_model output)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)

        # Causal mask: lower-triangular boolean, registered as a buffer
        # (moved to correct device automatically)
        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0))  # (1,1,S,S)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, d_model

        # 1. QKV projection
        qkv = self.qkv_proj(x)                         # (B, T, 3*C)
        q, k, v = qkv.split(self.d_model, dim=-1)      # each (B, T, C)

        # 2. Reshape to (B, heads, T, head_dim)
        def reshape(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        # 3. Apply RoPE
        q, k = self.rotary(q, k)

        # 4. Scaled dot-product attention
        #    Using torch's built-in flash-attention when available (PyTorch ≥ 2.0)
        #    Fall back to manual implementation otherwise.
        try:
            # PyTorch 2.0+ fused attention — faster and uses less memory
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                is_causal=True,
            )
        except TypeError:
            # Manual fallback for older PyTorch
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = (q @ k.transpose(-2, -1)) * scale                   # (B, H, T, T)
            attn = attn.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            attn = F.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            y = attn @ v

        # 5. Re-shape and project out
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        return self.resid_drop(self.out_proj(y))


# ─────────────────────────────────────────────────────────────
# SwiGLU Feed-Forward
# ─────────────────────────────────────────────────────────────

class SwiGLUMLP(nn.Module):
    """
    Feed-forward block with SwiGLU activation.

    SwiGLU: output = SiLU(gate) * value
    where gate and value come from two parallel linear projections.
    This gating mechanism empirically outperforms plain GeLU/ReLU at the
    same total parameter count.

    To keep total param count ≈ d_model × d_ff_mult × 2, we use:
        inner_dim = (d_ff_mult × d_model × 2) // 3
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        inner = cfg.d_ff  # (d_ff_mult * d_model * 2) // 3

        # gate and value projections (separate linear layers)
        self.gate_proj = nn.Linear(cfg.d_model, inner, bias=False)
        self.val_proj  = nn.Linear(cfg.d_model, inner, bias=False)
        self.out_proj  = nn.Linear(inner, cfg.d_model, bias=False)
        self.drop      = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.out_proj(F.silu(self.gate_proj(x)) * self.val_proj(x)))


# ─────────────────────────────────────────────────────────────
# Transformer Block (pre-norm)
# ─────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Single Transformer block using pre-normalization:
        y = x + Attention(LN(x))
        z = y + MLP(LN(y))

    Pre-norm (LN before the sublayer) is more stable than post-norm
    (used in the original Transformer) for deep networks and large LR.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.d_model)
        self.mlp  = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # attention sub-layer
        x = x + self.mlp(self.ln2(x))   # MLP sub-layer
        return x


# ─────────────────────────────────────────────────────────────
# Full GPT Model
# ─────────────────────────────────────────────────────────────

class GPT(nn.Module):
    """
    Causal language model (GPT-style).

    Forward pass returns logits of shape (B, T, vocab_size).
    Call .loss(logits, targets) for cross-entropy next-token loss.

    Parameter count breakdown for default config (d=512, L=6, H=8, V=16k):
        Token embedding:  V × d          =  16k × 512  ≈  8.2 M
        Transformer ×6:
          Attention:      4 × d²         =  4 × 262k  ≈  6.3 M (all 6 layers)
          MLP:            2 × d × d_ff   ≈  12.3 M    (all 6 layers)
          LN:             negligible
        Final LN:         negligible
        LM head:          tied → 0 extra
        ─────────────────────────────────────────────
        Total:                                        ≈  26.8 M params
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Note: no positional embedding table — RoPE handles positions inside each attention layer

        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: share the token embedding matrix with the output projection.
        # This is a well-known trick (Press & Wolf, 2017) that reduces parameters
        # and acts as a regulariser.
        if cfg.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        # Initialise weights
        self.apply(self._init_weights)
        # Scale residual projections by 1/√(2 × n_layers) following GPT-2
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("val_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,                   # (B, T)
        targets: Optional[torch.Tensor] = None,    # (B, T)  — shifted inside here
        loss_mask: Optional[torch.Tensor] = None,  # (B, T)  — 1 = compute loss, 0 = ignore
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns (logits, loss).
        loss is None if targets is not provided.
        loss_mask allows masking prompt tokens during SFT.
        """
        B, T = input_ids.shape
        assert T <= self.cfg.max_seq_len, f"Sequence length {T} > max {self.cfg.max_seq_len}"

        # Embed tokens (no positional embedding added here — RoPE is in attention)
        x = self.drop(self.token_emb(input_ids))   # (B, T, d_model)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.final_ln(x)
        logits = self.lm_head(x)                   # (B, T, vocab_size)

        # Compute loss if targets are given
        loss = None
        if targets is not None:
            # Flatten for cross-entropy
            flat_logits = logits.view(B * T, -1)   # (B*T, V)
            flat_targets = targets.view(B * T)     # (B*T,)

            loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-1, reduction="none")

            if loss_mask is not None:
                # Mask out prompt tokens (set to 0, not contribute to mean)
                flat_mask = loss_mask.view(B * T).float()
                loss = (loss * flat_mask).sum() / flat_mask.sum().clamp(min=1)
            else:
                loss = loss.mean()

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,       # (1, T) — prompt
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Auto-regressive generation.
        Returns the full sequence (prompt + generated tokens) as (1, T+new).
        """
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # Truncate context to max_seq_len if needed
            ctx = generated[:, -self.cfg.max_seq_len:]

            logits, _ = self(ctx)
            logits = logits[:, -1, :]  # (1, V) — only last position

            # Repetition penalty: down-weight tokens already in context
            if repetition_penalty != 1.0:
                for tok_id in set(generated[0].tolist()):
                    logits[0, tok_id] /= repetition_penalty

            # Temperature scaling
            if temperature != 1.0:
                logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # Remove tokens with cumulative probability above top_p
                sorted_idx_to_remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_idx_to_remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_id is not None and next_token.item() == eos_id:
                break

        return generated

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
