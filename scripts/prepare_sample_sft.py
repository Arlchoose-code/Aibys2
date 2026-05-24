from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    output = Path("data/sft/chat.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "messages": [
                {"role": "system", "content": "You are Aibys2, a helpful model for Indonesian builders."},
                {"role": "user", "content": "Explain what Aibys2 is."},
                {
                    "role": "assistant",
                    "content": "Aibys2 is an English-first foundation model project built for the Indonesian AI ecosystem.",
                },
            ]
        },
        {
            "tools": [
                {
                    "name": "calculate_total",
                    "description": "Calculate invoice total.",
                    "parameters": {
                        "type": "object",
                        "properties": {"items": {"type": "array"}},
                        "required": ["items"],
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "Total this invoice with a tool."},
                {
                    "role": "assistant",
                    "content": '<|tool_call|>\n{"name":"calculate_total","arguments":{"items":[{"price":10000,"qty":2}]}}\n<|end_tool_call|>',
                },
            ],
        },
    ]
    output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote sample SFT data to {output}")


if __name__ == "__main__":
    main()
