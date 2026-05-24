from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class Aibys2Config:
    vocab_size: int = 64000
    hidden_dim: int = 1024
    num_layers: int = 16
    num_heads: int = 16
    num_kv_heads: int = 4
    mla_latent_dim: int = 256
    ffn_dim: int = 4096
    max_seq_len: int = 8192
    local_window: int = 1024
    global_every: int = 6
    num_routed_experts: int = 8
    num_active_experts: int = 2
    num_shared_experts: int = 1
    moe_every: int = 2
    mtp_depth: int = 2
    vision_image_size: int = 448
    vision_patch_size: int = 28
    vision_max_tokens: int = 256
    dropout: float = 0.0
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.num_active_experts > self.num_routed_experts:
            raise ValueError("num_active_experts cannot exceed num_routed_experts")

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Aibys2Config":
        data = _load_simple_yaml(Path(path))
        allowed = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in allowed})


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must contain a mapping")
        return loaded
    except ModuleNotFoundError:
        data: dict[str, Any] = {}
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = _parse_scalar(value.strip())
        return data


def _parse_scalar(value: str) -> Any:
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value.strip("\"'")
