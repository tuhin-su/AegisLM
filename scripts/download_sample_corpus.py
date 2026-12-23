"""Step 1: Download public Hugging Face datasets into data/raw/.

Just run:
    .venv/bin/python scripts/download_sample_corpus.py

To turn a dataset ON or OFF, just comment (#) or uncomment its block below.
If a file is already downloaded in data/raw/, it will be skipped automatically.
"""

from pathlib import Path
import urllib.request

from datasets import load_dataset

# Where downloaded .txt files are saved (temporary HF cache is in ~/.cache/huggingface/)
OUT_DIR = Path("data/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# EDIT THIS LIST: Comment out (#) datasets you don't want, uncomment to add more
# =============================================================================
DATASET_SOURCES = [
    # --- CATEGORY: reasoning ---
    {
        "name": "fineweb_edu",
        "category": "reasoning",
        "hf_id": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "filename": "fineweb_edu.txt",
        "max_docs": 100_000,
    },
    {
        "name": "wikipedia_en",
        "category": "reasoning",
        "hf_id": "wikimedia/wikipedia",
        "subset": "20231101.en",
        "split": "train",
        "text_field": "text",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "filename": "wikipedia_en.txt",
        "max_docs": 100_000,
    },

    # --- CATEGORY: math ---
    {
        "name": "open_web_math",
        "category": "math",
        "hf_id": "open-web-math/open-web-math",
        "subset": None,
        "split": "train",
        "text_field": "text",
        "url": "https://huggingface.co/datasets/open-web-math/open-web-math",
        "filename": "open_web_math.txt",
        "max_docs": 50_000,
    },

    # --- CATEGORY: coding ---
    {
        "name": "codeparrot_python",
        "category": "coding",
        "hf_id": "codeparrot/codeparrot-clean",
        "subset": None,
        "split": "train",
        "text_field": "content",
        "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
        "filename": "codeparrot_python.txt",
        "max_docs": 50_000,
    },

    # --- CATEGORY: frontier_pretrain (Commented out — uncomment to enable) ---
    # {
    #     "name": "fineweb",
    #     "category": "frontier_pretrain",
    #     "hf_id": "HuggingFaceFW/fineweb",
    #     "subset": "sample-10BT",
    #     "split": "train",
    #     "text_field": "text",
    #     "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
    #     "filename": "fineweb.txt",
    #     "max_docs": 100_000,
    # },
    # {
    #     "name": "dolma",
    #     "category": "frontier_pretrain",
    #     "hf_id": "allenai/dolma",
    #     "subset": "v1_6-sample",
    #     "split": "train",
    #     "text_field": "text",
    #     "url": "https://huggingface.co/datasets/allenai/dolma",
    #     "filename": "dolma.txt",
    #     "max_docs": 100_000,
    # },
    # {
    #     "name": "finemath",
    #     "category": "frontier_pretrain",
    #     "hf_id": "HuggingFaceTB/finemath",
    #     "subset": "finemath-4plus",
    #     "split": "train",
    #     "text_field": "text",
    #     "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
    #     "filename": "finemath.txt",
    #     "max_docs": 50_000,
    # },

    # --- CATEGORY: stories (Commented out — uncomment to enable) ---
    # {
    #     "name": "tinystories_valid",
    #     "category": "stories",
    #     "direct_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    #     "url": "https://huggingface.co/datasets/roneneldan/TinyStories",
    #     "filename": "tinystories_valid.txt",
    # },
]

# Download every active dataset in the list
downloaded_files = []

for item in DATASET_SOURCES:
    out_path = OUT_DIR / item["filename"]
    print(f"\n[{item['category']}] {item['name']} ({item['url']})")

    # Skip if already downloaded
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"  Already downloaded, skipping: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        downloaded_files.append(out_path)
        continue

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    # Direct file URL
    if "direct_url" in item:
        print(f"  Downloading -> {out_path} ...")
        urllib.request.urlretrieve(item["direct_url"], tmp_path)
        tmp_path.replace(out_path)
        print(f"  Saved ({out_path.stat().st_size / 1e6:.2f} MB)")
        downloaded_files.append(out_path)
        continue

    # Hugging Face streaming download
    max_docs = item.get("max_docs", 100_000)
    print(f"  Streaming {item['hf_id']} (max_docs={max_docs}) -> {out_path} ...")
    ds = load_dataset(item["hf_id"], item["subset"], split=item["split"], streaming=True)

    written = 0
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in ds:
            text = str(row.get(item["text_field"], "")).strip()
            if not text:
                continue
            f.write(text + "\n\n")
            written += 1
            if written % 10_000 == 0:
                print(f"    Downloaded {written} docs ...")
            if written >= max_docs:
                break

    tmp_path.replace(out_path)
    print(f"  Saved {written} docs ({out_path.stat().st_size / 1e6:.2f} MB)")
    downloaded_files.append(out_path)

joined_inputs = " ".join(str(p) for p in downloaded_files)
print(f"\nNext step: .venv/bin/python scripts/train_tokenizer.py --input {joined_inputs} --vocab-size 32768 --output-prefix tokenizer/aegislm_bpe_32768")
