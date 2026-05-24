from model.config import Aibys2Config


def test_load_tiny_config():
    config = Aibys2Config.from_yaml("configs/tiny.yaml")
    assert config.hidden_dim == 64
    assert config.num_layers == 2
