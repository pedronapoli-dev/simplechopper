"""Cache em disco por conteúdo: .cache/<sha256-do-arquivo>/.

Rodar de novo com a mesma fonte não recalcula stems nem análises (CLAUDE.md, seção 4).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

CACHE_DIR = Path(".cache")


def file_hash(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 do conteúdo do arquivo (chave de cache)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def cache_dir_for(path: Path, cache_dir: Path = CACHE_DIR) -> Path:
    """Pasta de cache do arquivo `path` (não cria)."""
    return Path(cache_dir) / file_hash(path)
