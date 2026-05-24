from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from tokenizer.chat_template import render_chat

app = FastAPI(title="Aibys2 API")
_runtime = None


class ChatRequest(BaseModel):
    model: str = "aibys2"
    messages: list[dict]
    tools: list[dict] | None = None
    max_tokens: int = 64
    temperature: float = 0.8
    top_p: float = 0.95


@app.get("/v1/models")
def list_models() -> dict:
    return {"data": [{"id": "aibys2", "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest) -> dict:
    runtime = _get_runtime()
    prompt = render_chat(request.messages, request.tools)
    if runtime is None:
        content = "Aibys2 API adapter is running, but no checkpoint is loaded. Set AIBYS2_CHECKPOINT and AIBYS2_TOKENIZER."
    else:
        content = runtime.generate(
            prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
    return {
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
    }


@app.post("/v1/images/analyze")
def analyze_image() -> dict:
    return {"message": "Image endpoint is wired. Load vision weights to enable analysis."}


def _get_runtime():
    global _runtime
    if _runtime is not None:
        return _runtime
    checkpoint = os.getenv("AIBYS2_CHECKPOINT")
    tokenizer = os.getenv("AIBYS2_TOKENIZER", "tokenizer/aibys2.json")
    if not checkpoint:
        return None
    from inference.runtime import Aibys2Runtime

    root = Path(__file__).resolve().parents[1]
    checkpoint_path = Path(checkpoint)
    tokenizer_path = Path(tokenizer)
    _runtime = Aibys2Runtime(
        checkpoint_path if checkpoint_path.is_absolute() else root / checkpoint_path,
        tokenizer_path if tokenizer_path.is_absolute() else root / tokenizer_path,
    )
    return _runtime
