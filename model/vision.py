import torch
from torch import nn

from .config import Aibys2Config


class VisionEncoder(nn.Module):
    def __init__(self, config: Aibys2Config) -> None:
        super().__init__()
        self.patch = nn.Conv2d(
            3,
            config.hidden_dim,
            kernel_size=config.vision_patch_size,
            stride=config.vision_patch_size,
            bias=False,
        )
        self.projector = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.GELU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )
        self.max_tokens = config.vision_max_tokens

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(pixel_values).flatten(2).transpose(1, 2)
        tokens = tokens[:, : self.max_tokens, :]
        return self.projector(tokens)
