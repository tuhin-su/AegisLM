"""CLI Step 1: Download a permitted public text dataset into ``data/raw/``."""

import argparse
from pathlib import Path
import urllib.request


DATASETS = {
    "tinystories_valid": {
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        "filename": "tinystories_valid.txt",
        "license": "CDLA-Sharing-1.0 / MIT",
    },
    "tinystories_train": {
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "filename": "tinystories_train.txt",
        "license": "CDLA-Sharing-1.0 / MIT",
    },
}


def main() -> None:
    """Parse CLI arguments and download the selected raw text corpus if missing."""
    parser = argparse.ArgumentParser(description="Download public text dataset for AegisLM.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default="tinystories_valid",
        help="Dataset preset to download.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    info = DATASETS[args.dataset]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / info["filename"]

    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"Already exists: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return

    print(f"Downloading {info['url']} -> {out_path} ...")
    urllib.request.urlretrieve(info["url"], out_path)
    print(f"Downloaded {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
