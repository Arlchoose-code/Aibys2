from __future__ import annotations

import argparse
import array
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import Aibys2Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize text into uint16 binary token IDs.")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer JSON. Omit for fallback tokenizer.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = Aibys2Tokenizer(args.tokenizer)
    ids = array.array("H")
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.extend(tokenizer.encode(line.strip()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(ids.tobytes())
    print(f"wrote {len(ids)} tokens to {output}")


if __name__ == "__main__":
    main()
