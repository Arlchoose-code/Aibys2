from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer for Aibys2.")
    parser.add_argument("--input", required=True, help="Path to a UTF-8 text corpus.")
    parser.add_argument("--output", default="tokenizer/aibys2.json", help="Output tokenizer JSON path.")
    parser.add_argument("--vocab-size", type=int, default=64000)
    parser.add_argument("--byte-fallback", action="store_true", help="Write a dependency-free byte tokenizer metadata file.")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.byte_fallback:
        _write_byte_fallback(output)
        return

    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "tokenizers is not installed. Install requirements or rerun with --byte-fallback "
            "for the dependency-free byte tokenizer."
        ) from exc

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, special_tokens=[
        "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|user|>", "<|end_user|>",
        "<|assistant|>", "<|end_assistant|>", "<|system|>", "<|end_system|>",
        "<|image|>", "<|tool_definitions|>", "<|end_tool_definitions|>",
        "<|tool_call|>", "<|end_tool_call|>", "<|tool_result|>", "<|end_tool_result|>",
    ])
    tokenizer.train([args.input], trainer)
    tokenizer.save(str(output))
    print(f"saved tokenizer to {output}")


def _write_byte_fallback(output: Path) -> None:
    output.write_text(json.dumps({"type": "aibys2-byte-fallback"}, indent=2), encoding="utf-8")
    print(f"saved byte fallback tokenizer metadata to {output}")


if __name__ == "__main__":
    main()
