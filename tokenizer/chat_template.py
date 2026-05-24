import json
from typing import Any


def render_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    parts: list[str] = ["<|bos|>"]
    if tools:
        parts.extend(["<|tool_definitions|>", json.dumps(tools, ensure_ascii=False), "<|end_tool_definitions|>"])
    for message in messages:
        role = message["role"]
        content = message.get("content", "")
        if role == "system":
            parts.extend(["<|system|>", content, "<|end_system|>"])
        elif role == "user":
            parts.extend(["<|user|>", _render_content(content), "<|end_user|>"])
        elif role == "assistant":
            parts.extend(["<|assistant|>", _render_content(content), "<|end_assistant|>"])
        elif role == "tool":
            parts.extend(["<|tool_result|>", json.dumps(content, ensure_ascii=False), "<|end_tool_result|>"])
        else:
            raise ValueError(f"unsupported role: {role}")
    return "\n".join(parts)


def _render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        rendered = []
        for item in content:
            if item.get("type") == "image":
                rendered.append("<|image|>")
            elif item.get("type") == "text":
                rendered.append(item.get("text", ""))
        return "\n".join(rendered)
    return json.dumps(content, ensure_ascii=False)
