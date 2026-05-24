SPECIAL_TOKENS = {
    "<|pad|>": 0,
    "<|unk|>": 1,
    "<|bos|>": 2,
    "<|eos|>": 3,
    "<|user|>": 4,
    "<|end_user|>": 5,
    "<|assistant|>": 6,
    "<|end_assistant|>": 7,
    "<|system|>": 8,
    "<|end_system|>": 9,
    "<|image|>": 10,
    "<|tool_definitions|>": 11,
    "<|end_tool_definitions|>": 12,
    "<|tool_call|>": 13,
    "<|end_tool_call|>": 14,
    "<|tool_result|>": 15,
    "<|end_tool_result|>": 16,
}


class Aibys2Tokenizer:
    def __init__(self, tokenizer_file: str | None = None) -> None:
        self.tokenizer_file = tokenizer_file
        self.backend = None
        if tokenizer_file:
            import json
            from pathlib import Path

            metadata = json.loads(Path(tokenizer_file).read_text(encoding="utf-8"))
            if metadata.get("type") == "aibys2-byte-fallback":
                return
            from tokenizers import Tokenizer

            self.backend = Tokenizer.from_file(tokenizer_file)

    def encode(self, text: str) -> list[int]:
        if self.backend is None:
            return [SPECIAL_TOKENS["<|bos|>"]] + [ord(ch) % 255 for ch in text] + [SPECIAL_TOKENS["<|eos|>"]]
        return self.backend.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        if self.backend is None:
            return "".join(chr(token_id) for token_id in ids if token_id > 16)
        return self.backend.decode(ids)
