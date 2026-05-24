from __future__ import annotations

from pathlib import Path


TRAIN_LINES = [
    "Aibys2 is an English-first foundation model project for the Indonesian AI ecosystem.",
    "The model should understand code, documents, tools, images, and bilingual workflows.",
    "Indonesia-focused data teaches local context, not a narrow language-only objective.",
    "Tool calling requires valid JSON with a function name and structured arguments.",
    "Vision support starts with image tokens that are projected into the language model space.",
    "Dokumen hukum, medis, riset, invoice, dan OCR adalah domain penting untuk ekosistem Aibys.",
    "Model dasar belajar dari banyak teks Inggris, lalu diperkuat dengan data Indonesia berkualitas.",
    "Training besar butuh dataset bersih, tokenizer stabil, checkpointing, dan evaluasi berkala.",
]

VALID_LINES = [
    "Aibys2 should be useful for Indonesian builders while keeping a strong English base.",
    "Tokenizer quality affects model training quality.",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    raw_en = root / "data" / "raw" / "english"
    raw_id = root / "data" / "raw" / "indonesia"
    tokenized = root / "data" / "tokenized"
    for path in (processed, raw_en, raw_id, tokenized, root / "data" / "vision", root / "data" / "tool"):
        path.mkdir(parents=True, exist_ok=True)
    (raw_en / "sample.txt").write_text("\n".join(TRAIN_LINES[:5]) + "\n", encoding="utf-8")
    (raw_id / "sample.txt").write_text("\n".join(TRAIN_LINES[5:]) + "\n", encoding="utf-8")
    (processed / "train.txt").write_text("\n".join(TRAIN_LINES) + "\n", encoding="utf-8")
    (processed / "valid.txt").write_text("\n".join(VALID_LINES) + "\n", encoding="utf-8")
    print(f"wrote sample data to {processed}")


if __name__ == "__main__":
    main()
