import math

import torch
from torch import nn
import torch.nn.functional as F

from .config import Aibys2Config
from .rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: Aibys2Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.is_global = (layer_idx + 1) % config.global_every == 0
        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.kv_down = nn.Linear(config.hidden_dim, config.mla_latent_dim, bias=False)
        self.k_up = nn.Linear(config.mla_latent_dim, config.hidden_dim, bias=False)
        self.v_up = nn.Linear(config.mla_latent_dim, config.hidden_dim, bias=False)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        self.rope.to(x.device)
        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        latent = self.kv_down(x)
        k = self.k_up(latent).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(latent).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.rope.apply(q)
        k = self.rope.apply(k)
        mask = self._attention_mask(seq_len, x.device)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(self.dropout(y))

    def _attention_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        row = torch.arange(seq_len, device=device).view(seq_len, 1)
        col = torch.arange(seq_len, device=device).view(1, seq_len)
        allowed = col <= row
        if not self.is_global:
            allowed = allowed & ((row - col) < self.config.local_window)
        mask = torch.zeros((seq_len, seq_len), device=device)
        mask = mask.masked_fill(~allowed, -math.inf)
        return mask
