from __future__ import annotations

import torch

from .loss import mtp_loss


def train_one_step(model, batch, optimizer) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(batch["input_ids"], labels=batch["labels"], use_mtp=True)
    loss = outputs["loss"]
    if outputs["mtp_logits"] is not None:
        loss = loss + mtp_loss(outputs["mtp_logits"], batch["labels"], model.config.vocab_size)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu())
