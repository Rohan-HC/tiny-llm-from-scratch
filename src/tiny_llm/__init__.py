"""tiny-llm: a small GPT-style language model built from scratch."""

from .config import Config, ModelConfig, TrainConfig, load_config
from .model import GPT
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__version__ = "1.0.0"

__all__ = [
    "BPETokenizer",
    "GPT",
    "ModelConfig",
    "TrainConfig",
    "Config",
    "load_config",
    "resolve_device",
    "set_seed",
    "__version__",
]
