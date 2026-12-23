# AegisLM Project Structure & File Reference

This document explains the purpose of every folder and file in the **AegisLM** repository.

---

## Folder Overview

| Folder | Purpose | Tracked in Git? |
| :--- | :--- | :--- |
| `aegislm/` | Core Python library implementing the model, tokenizer, data pipeline, training, SFT, and inference. | Yes |
| `configs/` | YAML configuration files separating hyperparameters from code. | Yes |
| `scripts/` | Executable CLI entrypoints for each stage of the pipeline. | Yes |
| `tests/` | `pytest` unit and integration tests covering every component. | Yes |
| `tokenizer/` | Custom trained SentencePiece BPE tokenizer files (`.model` and `.vocab`). | Yes |
| `data/` | Raw downloaded text (`raw/`), intermediate files (`processed/`), and tokenized `uint16` shards (`tokenized/`). | No (`.gitignore`) |
| `checkpoints/` | Saved model weights (`model.safetensors`), configs, tokenizer copies, and optimizer/RNG states (`trainer_state.pt`). | No (`.gitignore`) |
| `logs/` | TensorBoard event logs (`events.out.tfevents.*`) for loss, LR, grad norm, throughput, and VRAM metrics. | No (`.gitignore`) |
| `.venv/` | Isolated Python virtual environment with PyTorch, CUDA, SentencePiece, Safetensors, etc. | No (`.gitignore`) |

---

## Root Files

| File | Purpose |
| :--- | :--- |
| `README.md` | Quickstart guide, architecture summary, and end-to-end CLI commands. |
| `AEGISLM_BOOK.md` | Beginner-friendly, chapter-by-chapter explanation of the entire codebase. |
| `PROJECT_STRUCTURE.md` | This complete reference of all folders and files in the project. |
| `pyproject.toml` | Python package metadata (`aegislm` v0.1.0), build system, and `pytest` configuration. |
| `requirements.txt` | Pinned minimum dependency versions (`torch`, `sentencepiece`, `numpy`, `PyYAML`, `safetensors`, `tensorboard`, `pytest`, `tqdm`). |
| `.gitignore` | Excludes `.venv/`, `checkpoints/`, `logs/`, `data/raw/`, `data/processed/`, `data/tokenized/`, and caches from Git. |
| `version.text` | Initial repository version marker (`v0.1`). |

---

## Configuration Files (`configs/`)

| File | Purpose |
| :--- | :--- |
| `configs/aegislm_tiny.yaml` | Architecture hyperparameters for **AegisLM-Tiny** (5 layers, `d_model=384`, 6 heads, `d_ff=1536`, vocab 4096, context 512, ~10.64M params). |
| `configs/pretrain_tiny.yaml` | Pretraining hyperparameters (AdamW `lr=3e-4`, `weight_decay=0.1`, `batch_size=2`, `grad_accum_steps=16`, 10,000 steps, AMP). |
| `configs/sft_tiny.yaml` | Supervised instruction fine-tuning hyperparameters (`lr=5e-5`, 500 steps, source pretrain checkpoint, output SFT checkpoint dir). |
| `configs/aegislm_agent.yaml` | Scaled architecture for reasoning, coding, and tool calling (12 layers, `d_model=768`, 12 heads, `d_ff=3072`, vocab 32768, context 2048). |
| `configs/pretrain_agent.yaml` | Pretraining hyperparameters for `AegisLM-Agent` (`seq_len=2048`, `grad_accum_steps=32`, 50,000 steps). |
| `configs/sft_agent.yaml` | Agentic SFT hyperparameters for `AegisLM-Agent` (`seq_len=2048`, 2,000 steps, `lr=3e-5`). |

---

## Core Library (`aegislm/`)

### `aegislm/model/` — Neural Network Architecture
| File | Purpose |
| :--- | :--- |
| `aegislm/model/__init__.py` | Exports `AegisLMConfig` and `AegisLMModel`. |
| `aegislm/model/config.py` | `AegisLMConfig` dataclass with validation (`d_model % n_heads == 0`, positive dims) and YAML load/save. |
| `aegislm/model/embeddings.py` | `TokenEmbedding`, `PositionalEmbedding` (learned absolute positions), and combined `AegisEmbeddings` with dropout. |
| `aegislm/model/attention.py` | `CausalSelfAttention` implementing manual `Q/K/V` projections, multi-head splitting, and `softmax(QK^T / sqrt(d_k) + M)V` with causal & padding masks. |
| `aegislm/model/ffn.py` | `FeedForward` position-wise 2-layer MLP with `GELU` activation and dropout. |
| `aegislm/model/norm.py` | `LayerNorm` module wrapping `nn.LayerNorm`. |
| `aegislm/model/block.py` | `TransformerBlock` combining Pre-LayerNorm, `CausalSelfAttention`, `FeedForward`, and residual connections. |
| `aegislm/model/transformer.py` | Complete `AegisLMModel` stacking embeddings, N decoder blocks, final LayerNorm, tied LM head, weight initialization, and Cross-Entropy loss. |

### `aegislm/tokenizer/` — Custom Tokenizer
| File | Purpose |
| :--- | :--- |
| `aegislm/tokenizer/__init__.py` | Exports `AegisTokenizer`. |
| `aegislm/tokenizer/bpe.py` | `AegisTokenizer` (SentencePiece BPE trainer & encode/decode wrapper with `<pad>=0`, `<unk>=1`, `<s>=2`, `</s>=3`, byte fallback, and `preprocess_text`). |

### `aegislm/data/` — Dataset Pipeline
| File | Purpose |
| :--- | :--- |
| `aegislm/data/__init__.py` | Exports cleaning helpers, `DatasetPipeline`, `ProvenanceRecord`, and `ShardedTokenDataset`. |
| `aegislm/data/cleaning.py` | `clean_text`, `is_high_quality`, `is_english_text`, and `DocumentDeduplicator` (SHA-256 exact deduplication). |
| `aegislm/data/pipeline.py` | `DatasetPipeline` streaming `.txt`/`.jsonl` documents, filtering, hash-splitting (`train`/`val`/`test` with zero leakage), and writing `uint16` shards + `manifest.json` + `provenance.json`. |
| `aegislm/data/dataset.py` | `ShardedTokenDataset` using `np.memmap` to serve `(input_ids, targets)` windows from binary shards with minimal RAM. |
| `aegislm/data/agent_sft.py` | `AgentSFTPipeline` normalizing, validating, deduplicating, and splitting multi-turn tool-use trajectories into `aegislm` or `openai` SFT JSONL. |

### `aegislm/training/` — Pretraining, Checkpointing, Evaluation & SFT
| File | Purpose |
| :--- | :--- |
| `aegislm/training/__init__.py` | Exports `TrainingConfig`, `Pretrainer`, `create_optimizer`, `build_cosine_warmup_scheduler`, `save_checkpoint`, and `load_checkpoint`. |
| `aegislm/training/config.py` | `TrainingConfig` dataclass with validation and YAML load/save. |
| `aegislm/training/scheduler.py` | `build_cosine_warmup_scheduler` implementing linear warmup followed by cosine decay. |
| `aegislm/training/checkpoint.py` | `save_checkpoint` & `load_checkpoint` storing weights in Safetensors (`model.safetensors`), config, tokenizer, optimizer/scheduler state, and RNG state. |
| `aegislm/training/evaluator.py` | `evaluate_checkpoint` computing loss, perplexity, tokens/sec, and GPU memory on `val`/`test` splits. |
| `aegislm/training/trainer.py` | `Pretrainer` & `create_optimizer` managing AdamW, AMP (`bfloat16`/`float16`), gradient accumulation, clipping, TensorBoard logging, validation, and resume. |
| `aegislm/training/sft.py` | `SFTConfig`, `SFTDataset`, `SFTTrainer`, `validate_sft_record`, and `format_and_mask_conversation` (assistant-response-only loss masking + EOS handling). |

### `aegislm/inference/` — Standalone Text Generation
| File | Purpose |
| :--- | :--- |
| `aegislm/inference/__init__.py` | Exports `AegisGenerator` and `GenerationConfig`. |
| `aegislm/inference/generator.py` | `AegisGenerator` performing autoregressive generation with repetition penalty, temperature, Top-K, Top-P, EOS termination, and streaming output. |

### `aegislm/utils/` — Hardware & Reproducibility
| File | Purpose |
| :--- | :--- |
| `aegislm/utils/__init__.py` | Package marker for utility modules. |
| `aegislm/utils/hardware.py` | `detect_hardware`, `recommend_batch_size`, and `get_memory_stats` for GPU/CPU detection, AMP support, and VRAM reporting. |
| `aegislm/utils/reproducibility.py` | `set_seed`, `get_rng_state`, and `set_rng_state` for deterministic runs and exact checkpoint resumption. |

---

## CLI Scripts (`scripts/`)

| File | Purpose |
| :--- | :--- |
| `scripts/download_sample_corpus.py` | Downloads permitted public text datasets (e.g., `tinystories_valid`, `tinystories_train`) into `data/raw/`. |
| `scripts/train_tokenizer.py` | Trains the custom 4096-vocab SentencePiece BPE tokenizer on raw corpus files. |
| `scripts/prepare_data.py` | Runs `DatasetPipeline` to clean, deduplicate, split, and tokenize raw text into `data/tokenized/`. |
| `scripts/prepare_agent_sft.py` | Runs `AgentSFTPipeline` on local JSON/JSONL or HuggingFace datasets to build `sft_train.jsonl` and `sft_val.jsonl`. |
| `scripts/pretrain.py` | Launches or resumes causal LM pretraining from `configs/pretrain_tiny.yaml`. |
| `scripts/evaluate.py` | Evaluates a saved checkpoint on `train`, `val`, or `test` shards and prints perplexity & throughput. |
| `scripts/finetune_sft.py` | Runs supervised instruction fine-tuning on conversational JSONL data. |
| `scripts/generate.py` | Standalone CLI for text generation (supports `--stream`, temperature, Top-K, Top-P, repetition penalty). |
| `scripts/export_gguf.py` | Exports an AegisLM Safetensors checkpoint + SentencePiece tokenizer to GGUF (`gpt2` arch) for `llama.cpp`. |

---

## Test Suite (`tests/`)

| File | Purpose |
| :--- | :--- |
| `tests/test_env.py` | Verifies required packages (`torch`, `sentencepiece`, `safetensors`, etc.), autograd, and CUDA availability. |
| `tests/test_components.py` | Tests config validation, YAML round-trips, embedding shapes, causal attention masking, FFN, LayerNorm, and TransformerBlock. |
| `tests/test_model.py` | Verifies exact `10,642,560` parameter count, tied embeddings, forward shapes/loss, end-to-end causal masking, gradient flow, and CUDA pass. |
| `tests/test_tokenizer.py` | Tests BPE tokenizer training, deterministic encode/decode round-trips, special tokens, and save/reload. |
| `tests/test_data.py` | Tests text cleaning, quality/language filters, deduplication, leakage-free splitting, sharding, and `ShardedTokenDataset`. |
| `tests/test_agent_data.py` | Tests agentic SFT trajectory normalization, tool-call formatting, deduplication, splitting, and CLI execution. |
| `tests/test_training.py` | Tests cosine warmup scheduler, Safetensors checkpoint reproducibility, pretraining smoke run + resume, and hardware detection. |
| `tests/test_sft.py` | Tests SFT JSONL validation, assistant-only loss masking, EOS inclusion, and `SFTTrainer` smoke run. |
| `tests/test_inference.py` | Tests `AegisGenerator` loading, autoregressive generation, streaming output, and EOS termination. |
| `tests/test_export_gguf.py` | Tests GGUF export and verifies tensor names/metadata with `gguf.GGUFReader`. |

---

## Generated Artifacts (`tokenizer/`, `data/`, `checkpoints/`, `logs/`)

| Path | Purpose |
| :--- | :--- |
| `tokenizer/aegislm_bpe_4096.model` & `.vocab` | Trained 4096-token SentencePiece BPE model and vocabulary trained on `tinystories_valid.txt`. |
| `data/raw/tinystories_valid.txt` | Downloaded TinyStories V2 validation corpus (~22.5 MB). |
| `data/tokenized/pretrain/manifest.json` | Shard index mapping `train` (5,467,135 tokens), `val` (122,415 tokens), and `test` (121,212 tokens). |
| `data/tokenized/pretrain/provenance.json` | Dataset source URL, license, and filtering counts. |
| `data/tokenized/pretrain/*.bin` | `uint16` binary token shards (`train_0000.bin`, `train_0001.bin`, `val_0000.bin`, `test_0000.bin`). |
| `checkpoints/pretrain/best/` & `latest/` | Best validation and latest pretraining checkpoints (`model.safetensors`, `config.yaml`, `tokenizer.*`, `trainer_state.pt`). |
| `logs/pretrain/events.out.tfevents.*` | TensorBoard logs from GPU pretraining runs. |
