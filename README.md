# TinyGPT — Build a ~25M-Parameter Language Model from Scratch

A weekend-sized, fully self-contained GPT implementation in PyTorch.
Trains on any plain `.txt` corpus, runs on a single consumer GPU (~12 GB VRAM).

---

## Architecture at a Glance

```
Vocab (16 k) → Token Embedding + Positional Embedding
    ↓
6 × Transformer Block:
    LayerNorm → Causal Self-Attention (8 heads) → Residual
    LayerNorm → MLP (SwiGLU, 4× width) → Residual
    ↓
LayerNorm → Linear (→ vocab logits)
```

**~25 M parameters** | **d_model = 512** | **6 layers** | **8 heads**

---

## Folder Structure

```
tinygpt/
├── README.md
├── requirements.txt
├── config.py               ← all hyperparameters in one place
│
├── data/
│   └── corpus.txt          ← YOUR training text goes here
│
├── tokenizer/
│   └── train_tokenizer.py  ← trains SentencePiece BPE model
│
├── model/
│   ├── __init__.py
│   └── transformer.py      ← full GPT architecture
│
├── utils/
│   ├── __init__.py
│   └── data_utils.py       ← dataset, batching, train/val split
│
├── train.py                ← pre-training loop
├── sft.py                  ← supervised fine-tuning (chat format)
├── chat.py                 ← interactive CLI inference
└── checkpoints/            ← saved model weights land here
```

---

## Step-by-Step Execution

### Step 0 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 1 — Add your corpus
Place any plain-text `.txt` file at `data/corpus.txt`.
Aim for **at least 5–50 MB** of clean English text.
Good free sources: Project Gutenberg, WikiText, TinyStories.

### Step 2 — Train the tokenizer
```bash
python tokenizer/train_tokenizer.py
```
Outputs `tokenizer/tokenizer.model` + `tokenizer/tokenizer.vocab`.

### Step 3 — Pre-train the model
```bash
python train.py
```
Checkpoints are saved to `checkpoints/` every N steps.
Expected throughput on a 3090/4090: ~80–120 k tokens/sec.

### Step 4 — Supervised fine-tuning (optional but recommended for chat)
Prepare `data/sft_data.jsonl` (see format below), then:
```bash
python sft.py
```

### Step 5 — Chat
```bash
python chat.py
# or load a specific checkpoint:
python chat.py --checkpoint checkpoints/step_10000.pt
```

---

## SFT Data Format (`data/sft_data.jsonl`)
One JSON object per line:
```json
{"prompt": "What is the capital of France?", "response": "The capital of France is Paris."}
{"prompt": "Write a haiku about rain.", "response": "Drops on the window\nEach one a tiny river\nWashing the world clean"}
```
The trainer wraps these as:
```
<|user|> {prompt} <|assistant|> {response} <|end|>
```
Loss is masked so only the response tokens are trained.

---

## JSON Output Mode
In chat, prefix your message with `/json` to request a JSON-structured reply:
```
You: /json list 3 planets
Assistant: {"planets": ["Mercury", "Venus", "Earth"]}
```
This works by injecting a JSON instruction into the system prompt — no architecture changes needed.

---

## Key Design Decisions

| Choice | Rationale |
|---|---|
| SentencePiece BPE (16 k vocab) | Fast, self-contained, no external corpus needed |
| Pre-norm (LayerNorm before attention) | More stable training than post-norm |
| SwiGLU activation | Better than ReLU/GELU at same param count |
| Rotary positional embeddings (RoPE) | Generalises better to lengths unseen in training |
| Mixed precision (bf16/fp16) | Halves VRAM, speeds up training |
| Gradient accumulation | Simulates large batch on limited VRAM |
| Weight tying (embed ↔ unembed) | Saves ~8 M params, improves generalisation |
| Dropout + weight decay | Primary overfitting mitigation for small data |

---

## Overfitting on Small Datasets — Mitigation Checklist
- ✅ Dropout (0.1 in attention + MLP)
- ✅ Weight decay (0.1 via AdamW)
- ✅ Cosine LR schedule with warmup
- ✅ Early stopping on validation loss
- ✅ Data augmentation: random document ordering each epoch
- ✅ Reduce `n_layers` or `d_model` in `config.py` if val loss diverges

---

## Parameter Count Guide

| d_model | n_layers | n_heads | Approx params |
|---|---|---|---|
| 256 | 4 | 4 | ~5 M |
| 512 | 6 | 8 | ~25 M ← default |
| 768 | 8 | 12 | ~85 M |

Adjust `config.py` to trade expressiveness vs. overfitting risk.
