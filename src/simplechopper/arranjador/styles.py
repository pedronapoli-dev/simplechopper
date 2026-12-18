"""Styles (seções × papéis × curva de tensão) — M4.

Carrega templates de config/styles/*.yaml. Style por artista = mapa de referência convertido.
"""

from __future__ import annotations

from pathlib import Path

STYLES_DIR = Path("config/styles")

# TODO(M4): modelo pydantic Style/Secao + load_style(nome)
