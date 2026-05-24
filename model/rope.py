import torch


class RotaryEmbedding:
    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)
        self.cos = freqs.cos()
        self.sin = freqs.sin()

    def to(self, device: torch.device) -> "RotaryEmbedding":
        self.cos = self.cos.to(device)
        self.sin = self.sin.to(device)
        return self

    def apply(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        seq_len = x.size(-2)
        cos = self.cos[start_pos : start_pos + seq_len].view(1, 1, seq_len, -1)
        sin = self.sin[start_pos : start_pos + seq_len].view(1, 1, seq_len, -1)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
