from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    model.eval()
    eos_token_id = model.config.eos_token_id if eos_token_id is None else eos_token_id
    for _ in range(max_new_tokens):
        outputs = model(input_ids)
        logits = outputs["logits"][:, -1, :]
        if repetition_penalty != 1.0:
            for row in range(input_ids.size(0)):
                logits[row, input_ids[row].unique()] /= repetition_penalty
        logits = logits / max(temperature, 1e-6)
        if top_k > 0:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
        if 0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            remove = cumulative > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
        next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        if (next_token == eos_token_id).all():
            break
    return input_ids
