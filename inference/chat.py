from __future__ import annotations

from tokenizer.chat_template import render_chat
from tools.executor import execute_tool_calls, render_tool_results
from tools.parser import extract_tool_calls


def build_prompt(messages, tools=None) -> str:
    return render_chat(messages, [tool.to_openai_tool()["function"] for tool in tools] if tools else None)


def run_tool_loop(model_text: str, tools) -> str:
    calls = extract_tool_calls(model_text)
    if not calls:
        return model_text
    return model_text + "\n" + render_tool_results(execute_tool_calls(calls, tools))
