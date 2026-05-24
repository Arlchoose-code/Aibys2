import torch
from torch import nn

from .config import Aibys2Config


class MTPHead(nn.Module):
    def __init__(self, config: Aibys2Config, lm_head: nn.Linear) -> None:
        super().__init__()
        self.depth = config.mtp_depth
        self.proj = nn.ModuleList([nn.Linear(config.hidden_dim, config.hidden_dim) for _ in range(self.depth)])
        self.lm_head = lm_head

    def forward(self, hidden_states: torch.Tensor) -> list[torch.Tensor]:
        return [self.lm_head(torch.tanh(proj(hidden_states))) for proj in self.proj]
