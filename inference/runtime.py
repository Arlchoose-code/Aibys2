from __future__ import annotations

from pathlib import Path

from tokenizer import Aibys2Tokenizer


class Aibys2Runtime:
    def __init__(self, checkpoint: str | Path, tokenizer_path: str | Path, device: str = "auto") -> None:
        try:
            import torch

            from model.config import Aibys2Config
            from model.model import Aibys2Model
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                raise RuntimeError("torch is required to load Aibys2 checkpoints") from exc
            raise

        self.torch = torch
        self.device = self._resolve_device(device)
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = checkpoint_data["config"]
        if isinstance(config, dict):
            config = Aibys2Config(**config)
        self.model = Aibys2Model(config)
        self.model.load_state_dict(checkpoint_data["model"])
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = Aibys2Tokenizer(str(tokenizer_path))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
    ) -> str:
        from inference.generate import generate

        input_ids = self.torch.tensor([self.tokenizer.encode(prompt)], dtype=self.torch.long, device=self.device)
        output_ids = generate(
            self.model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )[0].detach().cpu().tolist()
        return self.tokenizer.decode(output_ids)

    def _resolve_device(self, name: str):
        if name == "auto":
            return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
        return self.torch.device(name)
