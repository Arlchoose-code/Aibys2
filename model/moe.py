import torch
from torch import nn
import torch.nn.functional as F

from .config import Aibys2Config
from .ffn import SwiGLU


class DeepSeekMoE(nn.Module):
    def __init__(self, config: Aibys2Config) -> None:
        super().__init__()
        self.num_active = config.num_active_experts
        self.routed = nn.ModuleList(
            [SwiGLU(config.hidden_dim, config.ffn_dim, config.dropout) for _ in range(config.num_routed_experts)]
        )
        self.shared = nn.ModuleList(
            [SwiGLU(config.hidden_dim, config.ffn_dim, config.dropout) for _ in range(config.num_shared_experts)]
        )
        self.router = nn.Linear(config.hidden_dim, config.num_routed_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(config.num_routed_experts), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x) + self.router_bias
        weights, indices = torch.topk(logits, k=self.num_active, dim=-1)
        weights = F.softmax(weights, dim=-1)
        out = torch.zeros_like(x)
        for slot in range(self.num_active):
            slot_idx = indices[..., slot]
            slot_weight = weights[..., slot].unsqueeze(-1)
            expert_out = torch.zeros_like(x)
            for expert_id, expert in enumerate(self.routed):
                mask = slot_idx == expert_id
                if mask.any():
                    expert_out[mask] = expert(x[mask])
            out = out + slot_weight * expert_out
        for expert in self.shared:
            out = out + expert(x)
        return out
