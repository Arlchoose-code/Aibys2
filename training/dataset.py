from __future__ import annotations

from pathlib import Path


class TextLineDataset:
    def __init__(self, path: str | Path, tokenizer) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.lines = [line.strip() for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, index: int) -> list[int]:
        return self.tokenizer.encode(self.lines[index])
