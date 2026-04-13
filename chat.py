"""
chat.py — Interactive CLI inference
──────────────────────────────────────────────────────────────────────────────
Loads a trained (or SFT'd) checkpoint and runs an interactive chat loop.

Usage:
    python chat.py
    python chat.py --checkpoint checkpoints/sft_final.pt
    python chat.py --checkpoint checkpoints/step_10000.pt --temp 0.7 --top_k 40

Special commands:
    /json <message>   — Ask for a JSON-structured response
    /raw  <message>   — Raw completion (no chat template, useful for pre-trained models)
    /params           — Show current generation parameters
    /set temp 0.9     — Change temperature on the fly
    /set top_k 30     — Change top_k
    /set top_p 0.9    — Change top_p
    /set max 512      — Change max_new_tokens
    /clear            — Clear conversation history
    /quit or Ctrl+C   — Exit

JSON Output Mode:
    Prefix your message with /json. This adds a system instruction telling
    the model to respond in JSON format. Works best after SFT.
    Example:
        You: /json list the planets as an array
        Assistant: {"planets": ["Mercury", "Venus", "Earth", "Mars", ...]}
"""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from config import ModelConfig, InferenceConfig, model_cfg, infer_cfg
from model.transformer import GPT
from utils.data_utils import Tokenizer


# ─────────────────────────────────────────────────────────────
# Checkpoint loading
# ─────────────────────────────────────────────────────────────

def find_checkpoint(cfg: InferenceConfig) -> str:
    """Auto-detect: prefer sft_final.pt, else latest step_*.pt"""
    if cfg.checkpoint:
        if not os.path.exists(cfg.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint}")
        return cfg.checkpoint

    ckpt_dir = Path(cfg.checkpoint_dir)

    # Prefer SFT model
    sft_path = ckpt_dir / "sft_final.pt"
    if sft_path.exists():
        return str(sft_path)

    # Fall back to latest pretrain checkpoint
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    if ckpts:
        return str(ckpts[-1])

    raise FileNotFoundError(
        f"No checkpoint found in {cfg.checkpoint_dir}.\n"
        "Run train.py first."
    )


def load_model(ckpt_path: str, device: str, dtype) -> tuple[GPT, ModelConfig]:
    print(f"[chat] Loading {ckpt_path} …")
    ckpt = torch.load(ckpt_path, map_location=device)

    # Rebuild ModelConfig from checkpoint
    m_cfg = ModelConfig()
    if "model_config" in ckpt:
        from dataclasses import fields
        saved = ckpt["model_config"]
        for f in fields(m_cfg):
            if f.name in saved:
                setattr(m_cfg, f.name, saved[f.name])

    model = GPT(m_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Cast to inference dtype
    if dtype == torch.bfloat16:
        model = model.to(torch.bfloat16)
    elif dtype == torch.float16:
        model = model.to(torch.float16)

    n_params = model.num_params()
    print(f"[chat] ✓ Model loaded  ({n_params/1e6:.1f} M params)")
    return model, m_cfg


# ─────────────────────────────────────────────────────────────
# Generation helpers
# ─────────────────────────────────────────────────────────────

@dataclass
class GenParams:
    max_new_tokens: int = 256
    temperature: float   = 0.8
    top_k: int           = 50
    top_p: float         = 0.95
    repetition_penalty: float = 1.1


def generate_response(
    model: GPT,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    params: GenParams,
    device: str,
    dtype,
) -> str:
    """Run generation and return decoded text."""
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        with torch.autocast(device_type=device.split(":")[0], dtype=dtype,
                             enabled=(dtype != torch.float32)):
            output = model.generate(
                input_tensor,
                max_new_tokens=params.max_new_tokens,
                temperature=params.temperature,
                top_k=params.top_k,
                top_p=params.top_p,
                repetition_penalty=params.repetition_penalty,
                eos_id=tokenizer.end_id,
            )

    # Only decode the newly generated tokens (after the prompt)
    new_tokens = output[0, len(prompt_ids):].tolist()

    # Stop at end token or EOS
    for stop_id in (tokenizer.end_id, tokenizer.eos_id):
        if stop_id in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(stop_id)]

    return tokenizer.decode(new_tokens).strip()


# ─────────────────────────────────────────────────────────────
# Chat history & prompt building
# ─────────────────────────────────────────────────────────────

def build_chat_prompt(
    history: list[dict],
    tokenizer: Tokenizer,
    max_tokens: int = 400,
    system_prefix: Optional[str] = None,
) -> list[int]:
    """
    Build a token sequence from conversation history.
    Format:
        [system_prefix tokens]
        <|user|> turn1 <|assistant|> response1 <|end|>
        <|user|> turn2 <|assistant|>           ← model continues here
    """
    ids = []

    if system_prefix:
        ids += tokenizer.encode(system_prefix + "\n")

    for turn in history:
        role = turn["role"]
        content = turn["content"]
        if role == "user":
            ids += [tokenizer.user_id] + tokenizer.encode(content)
        elif role == "assistant":
            ids += [tokenizer.assistant_id] + tokenizer.encode(content) + [tokenizer.end_id]

    # Open the assistant turn for the model to complete
    ids += [tokenizer.assistant_id]

    # Truncate from the left if too long (keep recent context)
    if len(ids) > max_tokens:
        ids = ids[-max_tokens:]

    return ids


def build_raw_prompt(text: str, tokenizer: Tokenizer) -> list[int]:
    """Simple raw completion — just tokenize the text."""
    return tokenizer.encode(text, add_bos=True)


# ─────────────────────────────────────────────────────────────
# Command parsing
# ─────────────────────────────────────────────────────────────

def handle_command(cmd: str, params: GenParams) -> tuple[bool, str]:
    """
    Returns (handled, message_to_show).
    If handled=True, the main loop should continue without generating.
    """
    parts = cmd.strip().split()
    if not parts:
        return True, ""

    directive = parts[0].lower()

    if directive in ("/quit", "/exit", "/q"):
        print("Goodbye!")
        sys.exit(0)

    if directive == "/clear":
        return True, "[Conversation history cleared]"

    if directive == "/params":
        return True, (
            f"  temperature:        {params.temperature}\n"
            f"  top_k:              {params.top_k}\n"
            f"  top_p:              {params.top_p}\n"
            f"  max_new_tokens:     {params.max_new_tokens}\n"
            f"  repetition_penalty: {params.repetition_penalty}"
        )

    if directive == "/set" and len(parts) >= 3:
        key, val = parts[1].lower(), parts[2]
        try:
            if key == "temp":
                params.temperature = float(val)
            elif key == "top_k":
                params.top_k = int(val)
            elif key == "top_p":
                params.top_p = float(val)
            elif key == "max":
                params.max_new_tokens = int(val)
            elif key == "rep":
                params.repetition_penalty = float(val)
            else:
                return True, f"Unknown param: {key}. Try: temp, top_k, top_p, max, rep"
            return True, f"  Set {key} = {val}"
        except ValueError:
            return True, f"Invalid value: {val}"

    return False, ""  # Not a command we recognise as a standalone directive


# ─────────────────────────────────────────────────────────────
# Main chat loop
# ─────────────────────────────────────────────────────────────

def chat(args):
    i_cfg = infer_cfg
    if args.checkpoint:
        i_cfg.checkpoint = args.checkpoint

    device = i_cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[chat] CUDA not available, falling back to CPU")
        device = "cpu"

    # Resolve dtype
    if i_cfg.dtype == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif i_cfg.dtype == "float16" and torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Load
    ckpt_path = find_checkpoint(i_cfg)
    model, m_cfg = load_model(ckpt_path, device, dtype)
    tokenizer = Tokenizer(i_cfg.tokenizer_model)

    params = GenParams(
        max_new_tokens=args.max_tokens or i_cfg.max_new_tokens,
        temperature=args.temp or i_cfg.temperature,
        top_k=args.top_k or i_cfg.top_k,
        top_p=i_cfg.top_p,
        repetition_penalty=i_cfg.repetition_penalty,
    )

    # Detect if this is an SFT model (has chat tokens)
    is_sft = "sft" in ckpt_path.lower() or os.path.basename(ckpt_path) == "sft_final.pt"
    mode = "chat" if is_sft else "raw"

    print("\n" + "─" * 60)
    print(f"  TinyGPT Chat  |  mode: {mode}  |  {m_cfg.d_model}d {m_cfg.n_layers}L")
    print(f"  Checkpoint: {os.path.basename(ckpt_path)}")
    print("─" * 60)
    print("  /json <msg>   — Request JSON output")
    print("  /raw  <msg>   — Raw completion (bypass chat template)")
    print("  /set temp 0.8 — Adjust generation params")
    print("  /params       — Show current params")
    print("  /clear        — New conversation")
    print("  /quit         — Exit")
    print("─" * 60 + "\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Special commands that don't produce generation ──────────────
        if user_input.startswith("/") and not user_input.lower().startswith(("/json", "/raw")):
            if user_input.lower() == "/clear":
                history.clear()
                print("  [Conversation history cleared]\n")
                continue
            handled, msg = handle_command(user_input, params)
            if handled:
                if msg:
                    print(msg)
                print()
                continue

        # ── JSON mode ───────────────────────────────────────────────────
        json_mode = False
        system_prefix = None
        actual_message = user_input

        if user_input.lower().startswith("/json "):
            json_mode = True
            actual_message = user_input[6:].strip()
            system_prefix = (
                "You are a helpful assistant. Always respond with valid JSON only. "
                "No preamble, no explanation outside the JSON object."
            )

        # ── Raw completion mode ─────────────────────────────────────────
        raw_mode = False
        if user_input.lower().startswith("/raw "):
            raw_mode = True
            actual_message = user_input[5:].strip()

        # ── Build prompt ────────────────────────────────────────────────
        history.append({"role": "user", "content": actual_message})

        if raw_mode or not is_sft:
            prompt_ids = build_raw_prompt(actual_message, tokenizer)
        else:
            prompt_ids = build_chat_prompt(
                history, tokenizer,
                max_tokens=m_cfg.max_seq_len - params.max_new_tokens - 10,
                system_prefix=system_prefix,
            )

        # ── Generate ────────────────────────────────────────────────────
        print("Assistant: ", end="", flush=True)
        response = generate_response(model, tokenizer, prompt_ids, params, device, dtype)

        if json_mode:
            # Try to pretty-print JSON
            import json
            try:
                parsed = json.loads(response)
                import json as _json
                response = _json.dumps(parsed, indent=2)
            except (json.JSONDecodeError, ValueError):
                pass  # print as-is if not valid JSON

        print(response)
        print()

        history.append({"role": "assistant", "content": response})

        # Keep history from growing unbounded
        if len(history) > 20:
            history = history[-20:]


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyGPT Chat")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Path to checkpoint (default: auto-detect)")
    parser.add_argument("--temp", type=float, default=None,
                        help="Sampling temperature (default: 0.8)")
    parser.add_argument("--top_k", type=int, default=None,
                        help="Top-k filtering (default: 50)")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="Max new tokens to generate (default: 256)")
    args = parser.parse_args()
    chat(args)
