from .config import Aibys2Config

try:
    from .model import Aibys2Model
except ModuleNotFoundError:
    Aibys2Model = None

__all__ = ["Aibys2Config", "Aibys2Model"]
