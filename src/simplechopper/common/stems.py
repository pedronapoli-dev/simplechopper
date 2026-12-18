"""Separação de stems — M1.

Interface `Separator` com implementação padrão Demucs (v4, modelo htdemucs).
Cache em .cache/<sha256-do-arquivo>/ para nunca recalcular a mesma fonte.
Alternativa mais rápida no Apple Silicon: demucs-mlx (trocar a implementação, não a interface).

Referência: https://github.com/adefossez/demucs (API Python `demucs.api.Separator`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

STEMS = ("vocals", "drums", "bass", "other")
CACHE_DIR = Path(".cache")


class Separator(Protocol):
    def separate(self, path: Path) -> dict[str, Path]:
        """Retorna {nome_do_stem: caminho_wav}."""
        ...


def file_hash(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 do conteúdo do arquivo (chave de cache)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# TODO(M1): class DemucsSeparator(Separator) com cache em CACHE_DIR / file_hash(path)
