# AegisLM (v0.1.0)

An independently developed, decoder-only Transformer language model built from scratch in PyTorch from randomly initialized weights.

## Model Architecture (`AegisLM-Tiny`)

- **Type**: Decoder-only Transformer (Pre-LayerNorm, Causal Multi-Head Self-Attention)
- **Layers**: 5
- **Hidden Dimension (`d_model`)**: 384
- **Attention Heads (`n_heads`)**: 6 (`d_head = 64`)
- **Feed-Forward Dimension (`d_ff`)**: 1536 (GELU activation)
- **Vocabulary Size**: 4096 (Custom SentencePiece BPE with byte fallback)
- **Context Length**: 512 tokens
- **Embeddings**: Learned positional embeddings + tied input/output token embeddings
- **Dropout**: 0.1
- **Exact Parameter Count**: `10,642,560` (~10.64M)

## Repository Layout

```text
AegisLM/
├── configs/
│   ├── aegislm_tiny.yaml        # Tiny model architecture config (10.64M)
│   ├── pretrain_tiny.yaml       # Tiny pretraining hyperparameters
│   ├── sft_tiny.yaml            # Tiny instruction fine-tuning hyperparameters
│   ├── aegislm_agent.yaml       # Scaled agentic model config (vocab 32768, ctx 2048)
│   ├── pretrain_agent.yaml      # Scaled agentic pretraining hyperparameters
│   └── sft_agent.yaml           # Scaled agentic SFT hyperparameters
├── aegislm/
│   ├── model/                   # Config, embeddings, attention, FFN, norm, block, Transformer
│   ├── tokenizer/               # Custom SentencePiece BPE trainer & wrapper
│   ├── data/                    # Cleaning, deduplication, splitting, sharding, memmap Dataset
│   ├── training/                # Pretrainer, SFTTrainer, AdamW, cosine warmup, Safetensors ckpts, eval
│   ├── inference/               # Standalone autoregressive generator (temp, top-k, top-p, rep penalty)
│   └── utils/                   # Reproducibility (RNG state) & hardware/VRAM detection
├── scripts/                     # CLI entrypoints for data, tokenizer, pretrain, eval, SFT, generation
├── tests/                       # Pytest suite (32 unit & integration tests)
├── PROJECT_STRUCTURE.md         # Detailed reference of every folder and file
├── AEGISLM_BOOK.md              # Beginner-friendly chapter-by-chapter guide
├── pyproject.toml
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-build-isolation --no-deps
.venv/bin/pytest -v
```

## End-to-End Pipeline

### 1. Download a Large Public Corpus (Hugging Face)
```bash
# Educational & reasoning web text (FineWeb-Edu), Wikipedia, Math, or Python code:
.venv/bin/python scripts/download_sample_corpus.py --dataset fineweb_edu --max-docs 100000
# Other presets: wikipedia_en, open_web_math, codeparrot_python (or --hf-dataset <any_hf_id>)
```

### 2. Train Custom SentencePiece BPE Tokenizer (4096 vocab)
```bash
.venv/bin/python scripts/train_tokenizer.py \
  --input data/raw/tinystories_valid.txt \
  --output-prefix tokenizer/aegislm_bpe_4096 \
  --vocab-size 4096
```

### 3. Prepare Tokenized Binary Shards (`uint16`)
```bash
.venv/bin/python scripts/prepare_data.py \
  --input data/raw/tinystories_valid.txt \
  --tokenizer tokenizer/aegislm_bpe_4096.model \
  --output-dir data/tokenized/pretrain \
  --dataset-name tinystories_valid
```

### 4. Pretrain From Scratch
```bash
.venv/bin/python scripts/pretrain.py \
  --model-config configs/aegislm_tiny.yaml \
  --train-config configs/pretrain_tiny.yaml
```
Resume from an interrupted run:
```bash
.venv/bin/python scripts/pretrain.py --resume checkpoints/pretrain/latest
```

### 5. Evaluate Checkpoint
```bash
.venv/bin/python scripts/evaluate.py --checkpoint checkpoints/pretrain/best --split test
```

### 6. Instruction & Agentic Fine-Tuning (SFT)
Prepare chat or tool-use trajectories from local JSONL or HuggingFace datasets:
```bash
PYTHONPATH=. .venv/bin/python scripts/prepare_agent_sft.py \
  --hf-dataset NousResearch/hermes-function-calling-v1 \
  --max-samples 5000 \
  --output-dir data/processed/agent_sft \
  --format aegislm
```
Or provide a JSONL file where each line has `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`:
```bash
.venv/bin/python scripts/finetune_sft.py --config configs/sft_tiny.yaml
```

### 7. Standalone Text Generation
```bash
.venv/bin/python scripts/generate.py \
  --checkpoint checkpoints/pretrain/best \
  --prompt "Once upon a time" \
  --max-new-tokens 128 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.9 \
  --stream
```

### 8. Export Model for Another System (Safetensors or GGUF)

#### Option A: Portable PyTorch / Safetensors Bundle
Copy the 4 self-contained files from any checkpoint directory (`model.safetensors`, `config.yaml`, `tokenizer.model`, `tokenizer.vocab`) to the target machine and run `scripts/generate.py` or `AegisGenerator.from_checkpoint(...)`.

#### Option B: Export to GGUF (GPT-2 compatible for `llama.cpp`)
```bash
.venv/bin/python scripts/export_gguf.py \
  --checkpoint checkpoints/pretrain/best \
  --output checkpoints/aegislm-tiny-f16.gguf \
  --dtype f16
```
Then run with `llama.cpp`:
```bash
./llama-cli -m checkpoints/aegislm-tiny-f16.gguf -p "Once upon a time" -n 64
```
