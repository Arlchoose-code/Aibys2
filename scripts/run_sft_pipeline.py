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
    parser = argparse.ArgumentParser(description="Run a tiny SFT pipeline from sample chat/tool data.")
    parser.add_argument("--base-checkpoint", default="checkpoints/tiny/step_20.pt")
    parser.add_argument("--config", default="configs/train_sft_tiny.yaml")
    args = parser.parse_args()

    run([sys.executable, "scripts/prepare_sample_sft.py"])
    run([sys.executable, "scripts/build_sft_dataset.py", "--input", "data/sft/chat.jsonl", "--output", "data/processed/sft.txt"])
    run([
        sys.executable,
        "scripts/split_text_file.py",
        "--input",
        "data/processed/sft.txt",
        "--train-output",
        "data/processed/sft_train.txt",
        "--valid-output",
        "data/processed/sft_valid.txt",
        "--valid-ratio",
        "0.5",
    ])
    run([sys.executable, "scripts/tokenize_data.py", "--tokenizer", "tokenizer/aibys2.json", "--input", "data/processed/sft_train.txt", "--output", "data/tokenized/sft_train.bin"])
    run([sys.executable, "scripts/tokenize_data.py", "--tokenizer", "tokenizer/aibys2.json", "--input", "data/processed/sft_valid.txt", "--output", "data/tokenized/sft_valid.bin"])
    run([sys.executable, "scripts/train.py", "--config", args.config, "--resume", args.base_checkpoint])


if __name__ == "__main__":
    main()
