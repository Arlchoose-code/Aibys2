from tools.parser import extract_tool_calls


def test_extract_tool_calls():
    text = '<|tool_call|>{"name":"search","arguments":{"query":"aibys2"}}<|end_tool_call|>'
    assert extract_tool_calls(text)[0]["arguments"]["query"] == "aibys2"
