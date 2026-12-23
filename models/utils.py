"""Helpers shared by all models: configuration, seeding, device choice and pooling."""
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Read the YAML configuration; relative paths start at the repository root."""
    path = Path(path)
    with open(path if path.is_absolute() else ROOT / path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    """Fix every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors, ignoring padding.

    Args:
        hidden: token vectors, shape (batch, tokens, dim).
        mask: 1 for real tokens and 0 for padding, shape (batch, tokens).
    """
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)


def model_size(model: torch.nn.Module) -> dict[str, float]:
    """Return the number of parameters (millions) and their size in memory (MB)."""
    params = list(model.parameters())
    return {
        "parameters_m": sum(p.numel() for p in params) / 1e6,
        "size_mb": sum(p.numel() * p.element_size() for p in params) / 1e6,
    }
