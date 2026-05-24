from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer.chat_template import render_chat


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert chat JSONL into Aibys2 SFT text format.")
    parser.add_argument("--input", default="data/sft/chat.jsonl")
    parser.add_argument("--output", default="data/processed/sft.txt")
    args = parser.parse_args()

    rows = []
    input_path = Path(args.input)
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append(render_chat(item["messages"], item.get("tools")))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} SFT rows to {output}")


if __name__ == "__main__":
    main()
