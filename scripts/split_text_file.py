from __future__ import annotations

import argparse
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a text file into train/valid files.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--valid-output", required=True)
    parser.add_argument("--valid-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    if "<|bos|>" in text:
        rows = [("<|bos|>" + chunk).strip() for chunk in text.split("<|bos|>") if chunk.strip()]
    else:
        rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) < 2:
        rows = rows * 2
    random.Random(args.seed).shuffle(rows)
    valid_size = max(1, int(len(rows) * args.valid_ratio))
    valid = rows[:valid_size]
    train = rows[valid_size:] or valid
    train_output = Path(args.train_output)
    valid_output = Path(args.valid_output)
    train_output.parent.mkdir(parents=True, exist_ok=True)
    valid_output.parent.mkdir(parents=True, exist_ok=True)
    train_output.write_text("\n".join(train) + "\n", encoding="utf-8")
    valid_output.write_text("\n".join(valid) + "\n", encoding="utf-8")
    print(f"wrote {len(train)} train rows to {train_output}")
    print(f"wrote {len(valid)} valid rows to {valid_output}")


if __name__ == "__main__":
    main()
