import importlib.util

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed")


def test_tiny_forward():
    import torch
    from model.config import Aibys2Config
    from model.model import Aibys2Model

    config = Aibys2Config.from_yaml("configs/tiny.yaml")
    model = Aibys2Model(config)
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    outputs = model(input_ids, labels=input_ids, use_mtp=True)
    assert outputs["logits"].shape == (1, 8, config.vocab_size)
    assert outputs["loss"] is not None
