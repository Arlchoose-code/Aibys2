from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete tiny Aibys2 from-scratch training pipeline.")
    parser.add_argument("--config", default="configs/train_tiny.yaml")
    parser.add_argument("--byte-tokenizer", action="store_true", help="Use dependency-free byte tokenizer metadata.")
    args = parser.parse_args()

    run([sys.executable, "scripts/prepare_sample_data.py"])
    tokenizer_cmd = [
        sys.executable,
        "tokenizer/train_tokenizer.py",
        "--input",
        "data/processed/train.txt",
        "--output",
        "tokenizer/aibys2.json",
        "--vocab-size",
        "8000",
    ]
    if args.byte_tokenizer:
        tokenizer_cmd.append("--byte-fallback")
    run(tokenizer_cmd)
    run([
        sys.executable,
        "scripts/tokenize_data.py",
        "--tokenizer",
        "tokenizer/aibys2.json",
        "--input",
        "data/processed/train.txt",
        "--output",
        "data/tokenized/train.bin",
    ])
    run([
        sys.executable,
        "scripts/tokenize_data.py",
        "--tokenizer",
        "tokenizer/aibys2.json",
        "--input",
        "data/processed/valid.txt",
        "--output",
        "data/tokenized/valid.bin",
    ])
    run([sys.executable, "scripts/train.py", "--config", args.config])


if __name__ == "__main__":
    main()
