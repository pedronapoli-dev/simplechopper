"""Carregamento das configs em config/ (nenhum valor mágico no código)."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


@cache
def load_config(nome: str) -> dict[str, Any]:
    """Lê config/<nome>.yaml. O resultado é cacheado: não modificar o dict retornado."""
    with (CONFIG_DIR / f"{nome}.yaml").open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config/{nome}.yaml precisa ser um mapeamento")
    return data


def resolve_device(device: str) -> str:
    """'auto' → 'mps' no Apple Silicon (se disponível), senão 'cpu'."""
    if device != "auto":
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"
