from __future__ import annotations

import argparse
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train.txt and valid.txt from data/raw text files.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--valid-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=20)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for path in raw_dir.rglob("*.txt"):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            cleaned = " ".join(line.strip().split())
            if len(cleaned) < args.min_chars or cleaned in seen:
                continue
            seen.add(cleaned)
            rows.append(cleaned)
    if not rows:
        raise SystemExit(f"no usable text found under {raw_dir}")
    random.Random(args.seed).shuffle(rows)
    valid_size = max(1, int(len(rows) * args.valid_ratio))
    valid = rows[:valid_size]
    train = rows[valid_size:]
    (output_dir / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (output_dir / "valid.txt").write_text("\n".join(valid) + "\n", encoding="utf-8")
    print(f"wrote {len(train)} train rows and {len(valid)} valid rows to {output_dir}")


if __name__ == "__main__":
    main()
