from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.config import Aibys2Config
from tokenizer.chat_template import render_chat
from tools.parser import extract_tool_calls


def main() -> None:
    config = Aibys2Config.from_yaml(ROOT / "configs" / "tiny.yaml")
    prompt = render_chat([{"role": "user", "content": "Hello from Aibys2"}])
    calls = extract_tool_calls('<|tool_call|>{"name":"echo","arguments":{"text":"ok"}}<|end_tool_call|>')
    print(f"config ok: hidden_dim={config.hidden_dim}, layers={config.num_layers}")
    print(f"chat template ok: {prompt.splitlines()[0]}")
    print(f"tool parser ok: {calls[0]['name']}")
    try:
        import torch
        from model.model import Aibys2Model

        model = Aibys2Model(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        outputs = model(input_ids, labels=input_ids, use_mtp=True)
        print(f"model forward ok: logits={tuple(outputs['logits'].shape)} loss={float(outputs['loss']):.4f}")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            print("model forward skipped: torch is not installed")
        else:
            raise


if __name__ == "__main__":
    main()
