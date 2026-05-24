import torch


def pad_collate(batch: list[list[int]], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    max_len = max(len(item) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    for row, item in enumerate(batch):
        input_ids[row, : len(item)] = torch.tensor(item, dtype=torch.long)
    return {"input_ids": input_ids, "labels": input_ids.clone()}
