import json
import re
from typing import Any

TOOL_CALL_RE = re.compile(r"<\|tool_call\|>\s*(.*?)\s*<\|end_tool_call\|>", re.DOTALL)


def extract_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        payload = json.loads(match.group(1))
        if "name" not in payload or "arguments" not in payload:
            raise ValueError("tool call must include name and arguments")
        calls.append(payload)
    return calls
