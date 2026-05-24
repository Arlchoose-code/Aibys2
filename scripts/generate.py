from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import Aibys2Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Load an Aibys2 checkpoint and generate text.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="tokenizer/aibys2.json")
    parser.add_argument("--prompt", default="Aibys2 is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint_path = ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    tokenizer_path = ROOT / args.tokenizer if not Path(args.tokenizer).is_absolute() else Path(args.tokenizer)
    from inference.runtime import Aibys2Runtime

    runtime = Aibys2Runtime(checkpoint_path, tokenizer_path, device=args.device)
    text = runtime.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    sys.stdout.buffer.write(text.encode("utf-8", errors="replace") + b"\n")


if __name__ == "__main__":
    main()
