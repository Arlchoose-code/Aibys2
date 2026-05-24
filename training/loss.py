import torch
import torch.nn.functional as F


def mtp_loss(mtp_logits: list[torch.Tensor], labels: torch.Tensor, vocab_size: int, weight: float = 0.2) -> torch.Tensor:
    total = labels.new_tensor(0.0, dtype=torch.float)
    used = 0
    for depth, logits in enumerate(mtp_logits, start=1):
        if logits.size(1) <= depth:
            continue
        total = total + F.cross_entropy(logits[:, :-depth].reshape(-1, vocab_size), labels[:, depth:].reshape(-1))
        used += 1
    return total * (weight / max(used, 1))
