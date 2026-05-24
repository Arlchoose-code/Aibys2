from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate/build a simple image-caption manifest for future vision training.")
    parser.add_argument("--captions", default="data/vision/captions.jsonl")
    parser.add_argument("--image-root", default="data/vision/images")
    parser.add_argument("--output", default="data/vision/manifest.jsonl")
    args = parser.parse_args()

    image_root = Path(args.image_root)
    rows = []
    for line in Path(args.captions).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        image_path = image_root / item["image"]
        if not image_path.exists():
            raise SystemExit(f"missing image: {image_path}")
        rows.append({"image": str(image_path), "text": item["text"]})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} vision rows to {output}")


if __name__ == "__main__":
    main()
