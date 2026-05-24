from torch import nn

from .attention import MultiHeadLatentAttention
from .config import Aibys2Config
from .ffn import SwiGLU
from .moe import DeepSeekMoE
from .rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: Aibys2Config, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_dim)
        self.attn = MultiHeadLatentAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_dim)
        use_moe = config.num_routed_experts > 0 and (layer_idx + 1) % config.moe_every == 0
        self.ffn = DeepSeekMoE(config) if use_moe else SwiGLU(config.hidden_dim, config.ffn_dim, config.dropout)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x
