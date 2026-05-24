import json
from typing import Any

from .schema import ToolDefinition


def execute_tool_calls(calls: list[dict[str, Any]], tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    registry = {tool.name: tool for tool in tools}
    results = []
    for call in calls:
        tool = registry.get(call["name"])
        if tool is None or tool.function is None:
            results.append({"name": call["name"], "error": "tool not available"})
            continue
        try:
            results.append({"name": call["name"], "result": tool.function(**call.get("arguments", {}))})
        except Exception as exc:
            results.append({"name": call["name"], "error": str(exc)})
    return results


def render_tool_results(results: list[dict[str, Any]]) -> str:
    return "\n".join(f"<|tool_result|>\n{json.dumps(result, ensure_ascii=False)}\n<|end_tool_result|>" for result in results)
