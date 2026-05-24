from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .block import TransformerBlock
from .config import Aibys2Config
from .mtp import MTPHead
from .rmsnorm import RMSNorm
from .vision import VisionEncoder


class Aibys2Model(nn.Module):
    def __init__(self, config: Aibys2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.vision = VisionEncoder(config)
        self.blocks = nn.ModuleList([TransformerBlock(config, i) for i in range(config.num_layers)])
        self.norm = RMSNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.mtp = MTPHead(config, self.lm_head)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_mtp: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        x = self.embed_tokens(input_ids)
        label_offset = 0
        if pixel_values is not None:
            vision_tokens = self.vision(pixel_values)
            label_offset = vision_tokens.size(1)
            x = torch.cat([vision_tokens, x], dim=1)
        for block in self.blocks:
            x = block(x)
        hidden = self.norm(x)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            text_logits = logits[:, label_offset:, :]
            loss = F.cross_entropy(text_logits[:, :-1].reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1))
        return {
            "logits": logits,
            "loss": loss,
            "mtp_logits": self.mtp(hidden) if use_mtp else None,
        }
