# The AegisLM Book: How This Language Model Works (From Scratch)

Welcome! This book explains **every part of the AegisLM codebase** in plain English, so anyone can read it from start to finish and understand how a language model is built, trained, fine-tuned, and run.

---

## Big Picture: How Everything Fits Together

Think of building a language model like teaching a student to read and write from scratch:

```mermaid
flowchart LR
    A["1. Raw Text<br/>(books, stories)"] --> B["2. Tokenizer<br/>(text -> numbers)"]
    B --> C["3. Data Pipeline<br/>(clean, split, save shards)"]
    C --> D["4. Pretraining<br/>(guess the next word)"]
    D --> E["5. SFT Fine-Tuning<br/>(follow instructions & chat)"]
    E --> F["6. Inference / Export<br/>(generate text or GGUF)"]
```

Every folder in `AegisLM` maps to one of these steps:
- `configs/` — Settings (how big the model is, how fast it learns).
- `aegislm/` — The core engine (the math, tokenizer, data, training, generation).
- `scripts/` — Ready-to-run commands for each stage (run step by step).
- `tests/` — Automated checks that verify every piece works.

---

## Chapter 1: The Blueprint (`configs/`)

Before building anything, we write down the rules and sizes in YAML files:

- **[aegislm_tiny.yaml](file:///home/nic/AegisLM/configs/aegislm_tiny.yaml)** — Defines the size of **AegisLM-Tiny** (`10,642,560` parameters):
  - `vocab_size: 4096`: The model knows 4,096 word pieces (tokens).
  - `max_seq_len: 512`: It can read up to 512 tokens at once (its short-term memory).
  - `n_layers: 5`: 5 stacked thinking layers (Transformer blocks).
  - `d_model: 384`: Each token is represented as a list of 384 numbers.
  - `n_heads: 6`: 6 attention "spotlights" per layer (`384 / 6 = 64` numbers per head).
  - `d_ff: 1536`: Size of the feed-forward "thinking" network inside each layer.
  - `tie_embeddings: true`: Input word table and output word table share the same weights to save memory.
- **[pretrain_tiny.yaml](file:///home/nic/AegisLM/configs/pretrain_tiny.yaml)** — Settings for pretraining (learning rate `0.0003`, `batch_size: 2`, `grad_accum_steps: 16`, `max_steps: 10000`, mixed precision `use_amp: true`).
- **[sft_tiny.yaml](file:///home/nic/AegisLM/configs/sft_tiny.yaml)** — Settings for chat/instruction fine-tuning (smaller learning rate `5e-5`, `max_steps: 500`).
- **[aegislm_agent.yaml](file:///home/nic/AegisLM/configs/aegislm_agent.yaml)**, **[pretrain_agent.yaml](file:///home/nic/AegisLM/configs/pretrain_agent.yaml)**, and **[sft_agent.yaml](file:///home/nic/AegisLM/configs/sft_agent.yaml)** — Scaled-up settings (`vocab_size: 32768`, `max_seq_len: 2048`, 12 layers, `d_model: 768`) for reasoning, coding, and tool-calling models.

---

## Chapter 2: Turning Words into Numbers (`aegislm/tokenizer/`)

Computers cannot do math on English letters directly—they need numbers.

- **[bpe.py](file:///home/nic/AegisLM/aegislm/tokenizer/bpe.py)** (`AegisTokenizer`):
  - Uses **SentencePiece BPE (Byte Pair Encoding)**: it starts with single characters and repeatedly merges the most common pairs (like `t` + `h` → `th`, `th` + `e` → `the`) until it has **4,096** tokens.
  - Reserves 4 special IDs: `<pad>=0` (filler), `<unk>=1` (unknown), `<s>=2` (start of text), `</s>=3` (end of text).
  - Enables **byte fallback**, meaning even rare emojis or symbols are broken into UTF-8 bytes so it never crashes.
  - `preprocess_text()` cleans Unicode and weird control characters before tokenizing.
- Run with: **[train_tokenizer.py](file:///home/nic/AegisLM/scripts/train_tokenizer.py)**.

---

## Chapter 3: Inside the Brain (`aegislm/model/`)

`AegisLMModel` is a **decoder-only Transformer** (the same family as GPT). Here is what happens when you feed it a sentence:

1. **Configuration — [config.py](file:///home/nic/AegisLM/aegislm/model/config.py)**
   - `AegisLMConfig` loads the YAML blueprint and checks that numbers make sense (for example, `d_model` must be divisible by `n_heads`).

2. **Embeddings — [embeddings.py](file:///home/nic/AegisLM/aegislm/model/embeddings.py)**
   - `TokenEmbedding`: Looks up each token ID in a table of 384 numbers.
   - `PositionalEmbedding`: Adds a "seat number" vector (position `0, 1, 2, ...`) so the model knows word order.
   - `AegisEmbeddings`: Adds token + position together and applies dropout.

3. **Causal Self-Attention — [attention.py](file:///home/nic/AegisLM/aegislm/model/attention.py)**
   - `CausalSelfAttention` lets each word look back at earlier words to understand context (e.g., in *"The cat sat because **it** was tired"*, *"it"* looks back at *"cat"*).
   - Every token creates three vectors: **Q** (Query: what I'm looking for), **K** (Key: what I have), and **V** (Value: what I pass along).
   - **Causal Mask**: A lower-triangular mask blocks future tokens (`-inf` before softmax) so the model cannot cheat by peeking ahead during training.

4. **Feed-Forward Network & Normalization — [ffn.py](file:///home/nic/AegisLM/aegislm/model/ffn.py) & [norm.py](file:///home/nic/AegisLM/aegislm/model/norm.py)**
   - `FeedForward`: Expands each token's 384 numbers to 1,536, applies `GELU` activation, and projects back to 384—this is where each token processes what it just learned from attention.
   - `LayerNorm`: Keeps numbers balanced and stable so training does not explode.

5. **Transformer Block — [block.py](file:///home/nic/AegisLM/aegislm/model/block.py)**
   - `TransformerBlock` combines `LayerNorm` → `CausalSelfAttention` → Residual Add, then `LayerNorm` → `FeedForward` → Residual Add.
   - **Residual connections** (`x = x + sublayer(x)`) act like a highway so gradients flow smoothly through all 5 layers.

6. **The Full Model — [transformer.py](file:///home/nic/AegisLM/aegislm/model/transformer.py)**
   - `AegisLMModel` stacks: `AegisEmbeddings` → 5× `TransformerBlock` → final `LayerNorm` (`ln_f`) → `lm_head` (predicts probabilities for all 4,096 next tokens).
   - When `targets` are given, it computes **Cross-Entropy loss** (how surprised the model was by the actual next token).

---

## Chapter 4: Preparing Training Data (`aegislm/data/`)

Before training, raw text must be cleaned, deduplicated, and organized.

### A. Pretraining Data Pipeline (`aegislm/data/`)
- **[cleaning.py](file:///home/nic/AegisLM/aegislm/data/cleaning.py)**:
  - `clean_text()`: Normalizes text.
  - `is_high_quality()` & `is_english_text()`: Filters out junk, tiny snippets, and non-English text.
  - `DocumentDeduplicator`: Uses SHA-256 hashes to throw away exact duplicate documents.
- **[pipeline.py](file:///home/nic/AegisLM/aegislm/data/pipeline.py)** (`DatasetPipeline` & `ProvenanceRecord`):
  - Streams `.txt`/`.jsonl` files, cleans and deduplicates them, splits deterministically into `train` / `val` / `test` (so no document leaks between splits), tokenizes everything into fast `uint16` binary shard files (`.bin`), and writes `manifest.json` and `provenance.json`.
- **[dataset.py](file:///home/nic/AegisLM/aegislm/data/dataset.py)** (`ShardedTokenDataset`):
  - Uses `numpy.memmap` to read binary shards straight from disk without loading gigabytes into RAM.
- Run with: **[download_sample_corpus.py](file:///home/nic/AegisLM/scripts/download_sample_corpus.py)** → **[prepare_data.py](file:///home/nic/AegisLM/scripts/prepare_data.py)**.

### B. Agentic / Tool-Use SFT Data Pipeline
- **[agent_sft.py](file:///home/nic/AegisLM/aegislm/data/agent_sft.py)** & **[prepare_agent_sft.py](file:///home/nic/AegisLM/scripts/prepare_agent_sft.py)**:
  - Cleans, validates, deduplicates, and splits multi-turn tool-calling trajectories from local `.jsonl`/`.json` or HuggingFace datasets into either `aegislm` format or `openai` tool-calling format.

---

## Chapter 5: Teaching the Model (`aegislm/training/`)

Training happens in two phases:

### Phase 1: Pretraining (Next-Word Prediction)
- **[config.py](file:///home/nic/AegisLM/aegislm/training/config.py)**: Holds `TrainingConfig` (batch size, learning rate, steps, etc.).
- **[scheduler.py](file:///home/nic/AegisLM/aegislm/training/scheduler.py)**: `build_cosine_warmup_scheduler` gently ramps up the learning rate at the start (warmup) and smoothly lowers it (cosine decay) so training settles nicely.
- **[trainer.py](file:///home/nic/AegisLM/aegislm/training/trainer.py)**: `Pretrainer` runs the main training loop:
  - Reads batches from `ShardedTokenDataset`.
  - Runs forward + backward pass with **AdamW** and **AMP** (mixed precision for speed).
  - Uses **gradient accumulation** (simulates a larger batch on small GPUs) and **gradient clipping** (prevents sudden spikes).
  - Logs metrics to **TensorBoard** and saves checkpoints.
- **[checkpoint.py](file:///home/nic/AegisLM/aegislm/training/checkpoint.py)**: `save_checkpoint` & `load_checkpoint` save weights safely in `model.safetensors`, plus `config.yaml`, tokenizer files, and `trainer_state.pt` (optimizer + RNG state) for exact resume.
- **[evaluator.py](file:///home/nic/AegisLM/aegislm/training/evaluator.py)**: `evaluate_checkpoint` measures validation/test **loss**, **perplexity** (lower = less surprised), and **tokens/sec**.
- Run with: **[pretrain.py](file:///home/nic/AegisLM/scripts/pretrain.py)** and **[evaluate.py](file:///home/nic/AegisLM/scripts/evaluate.py)**.

### Phase 2: Supervised Fine-Tuning / SFT (`sft.py`)
- **[sft.py](file:///home/nic/AegisLM/aegislm/training/sft.py)**:
  - Teaches a pretrained model how to answer questions in `<|user|>` / `<|assistant|>` format.
  - **Loss Masking**: Prompt/user tokens are marked `-100` (`ignore_index`) so the model is *only* graded on the assistant's reply and its final `</s>` (EOS) stop token.
- Run with: **[finetune_sft.py](file:///home/nic/AegisLM/scripts/finetune_sft.py)**.

---

## Chapter 6: Talking to the Model & Exporting (`aegislm/inference/` & `scripts/export_gguf.py`)

- **[generator.py](file:///home/nic/AegisLM/aegislm/inference/generator.py)** (`AegisGenerator` & `GenerationConfig`):
  - Loads a checkpoint (`from_checkpoint`) and generates text **one token at a time** in a loop:
    1. Encode prompt → token IDs.
    2. Run model to get next-token scores (`logits`).
    3. Apply **repetition penalty** (discourages repeating the same words).
    4. Filter choices with **Temperature**, **Top-K**, and **Top-P (Nucleus)** sampling.
    5. Print/stream the new text and stop when `</s>` (EOS) is reached.
- Run with: **[generate.py](file:///home/nic/AegisLM/scripts/generate.py)**.
- **[export_gguf.py](file:///home/nic/AegisLM/scripts/export_gguf.py)**:
  - Converts AegisLM weights and SentencePiece tokenizer into a standard **GGUF** file (`gpt2`-compatible architecture) so you can run it outside Python in `llama.cpp`.

---

## Chapter 7: Helpers & Safety Nets (`aegislm/utils/` & `tests/`)

- **[hardware.py](file:///home/nic/AegisLM/aegislm/utils/hardware.py)**: Detects CPU vs. CUDA GPU, checks `bfloat16`/`float16` support, and reports VRAM usage.
- **[reproducibility.py](file:///home/nic/AegisLM/aegislm/utils/reproducibility.py)**: Fixes random seeds (`set_seed`) and saves/restores RNG state so training runs are repeatable.
- **`tests/`**: Automated tests (`pytest`) for every chapter:
  - [test_env.py](file:///home/nic/AegisLM/tests/test_env.py) (packages & CUDA)
  - [test_components.py](file:///home/nic/AegisLM/tests/test_components.py) & [test_model.py](file:///home/nic/AegisLM/tests/test_model.py) (architecture & exact parameter count)
  - [test_tokenizer.py](file:///home/nic/AegisLM/tests/test_tokenizer.py) (BPE encode/decode)
  - [test_data.py](file:///home/nic/AegisLM/tests/test_data.py) & [test_agent_data.py](file:///home/nic/AegisLM/tests/test_agent_data.py) (data pipelines)
  - [test_training.py](file:///home/nic/AegisLM/tests/test_training.py) & [test_sft.py](file:///home/nic/AegisLM/tests/test_sft.py) (pretraining & SFT)
  - [test_inference.py](file:///home/nic/AegisLM/tests/test_inference.py) & [test_export_gguf.py](file:///home/nic/AegisLM/tests/test_export_gguf.py) (generation & GGUF export)
