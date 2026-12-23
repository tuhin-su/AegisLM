# AegisLM Start-to-End Pipeline Graph

```mermaid
flowchart TD
    S1["Step 1: scripts/download_sample_corpus.py (Stream Hugging Face datasets)"] --> D1["data/raw/*.txt"]

    D1 --> S2["Step 2: scripts/train_tokenizer.py (Train 32K SentencePiece BPE)"]
    S2 --> D2["tokenizer/aegislm_bpe_32768.model & .vocab"]

    D1 --> S3["Step 3: scripts/prepare_data.py (Clean, deduplicate, split & tokenize)"]
    D2 --> S3
    S3 --> D3["data/tokenized/pretrain_agent/*.bin + manifest.json"]

    D3 --> S4["Step 4: scripts/pretrain.py (Pretrain AegisLM-Agent)"]
    C1["configs/aegislm_agent.yaml & pretrain_agent.yaml"] --> S4
    S4 --> D4["checkpoints/pretrain_agent/best & latest"]
    S4 --> L1["logs/pretrain_agent/ (TensorBoard)"]

    D4 --> S5["Step 5: scripts/evaluate.py (Measure loss & perplexity)"]
    D3 --> S5

    HF["Hugging Face / Local JSONL (Tool-calling & thinking data)"] --> S6["Step 6: scripts/prepare_agent_sft.py (Validate, deduplicate & split)"]
    S6 --> D6["data/processed/agent_sft/sft_train.jsonl & sft_val.jsonl"]

    D4 --> S7["Step 7: scripts/finetune_sft.py (SFT with sft_agent.yaml)"]
    D6 --> S7
    D2 --> S7
    S7 --> D7["checkpoints/sft_agent/best & latest"]
    S7 --> L2["logs/sft_agent/ (TensorBoard)"]

    D7 --> S8["Step 8: scripts/generate.py (Stream or generate text)"]
    D7 --> S9["Step 9: scripts/export_gguf.py (Optional export for llama.cpp)"]
    S9 --> D9["checkpoints/aegislm-agent-f16.gguf"]
```
