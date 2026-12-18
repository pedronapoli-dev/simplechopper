"""Separação de stems — M1.

Interface `Separator` com implementação padrão Demucs (v4, modelo htdemucs).
Cache em .cache/<sha256-do-arquivo>/stems/<modelo>/ para nunca recalcular a mesma fonte.
Alternativa mais rápida no Apple Silicon: demucs-mlx (trocar a implementação, não a interface).

Referência: https://github.com/adefossez/demucs (API Python `demucs.api.Separator`,
método `separate_tensor`).
"""

from __future__ import annotations

import shutil
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from simplechopper.common import audio_io
from simplechopper.common.cache import CACHE_DIR, cache_dir_for, file_hash
from simplechopper.common.config import load_config, resolve_device

STEMS = ("vocals", "drums", "bass", "other")

__all__ = ["STEMS", "CACHE_DIR", "Separator", "CachedSeparator", "DemucsSeparator", "file_hash"]


class Separator(Protocol):
    def separate(self, path: Path) -> dict[str, Path]:
        """Retorna {nome_do_stem: caminho_wav}."""
        ...


class CachedSeparator:
    """Base com cache em disco. Subclasses implementam `_run` (áudio → stems em memória)."""

    nome: str = "base"

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    def _run(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def cache_path(self, path: Path) -> Path:
        return cache_dir_for(path, self.cache_dir) / "stems" / self.nome

    def separate(self, path: Path) -> dict[str, Path]:
        destino = self.cache_path(path)
        esperados = {s: destino / f"{s}.wav" for s in STEMS}
        if all(p.exists() for p in esperados.values()):
            return esperados

        stems = self._run(audio_io.load(path), audio_io.SAMPLE_RATE)
        faltando = set(STEMS) - stems.keys()
        if faltando:
            raise RuntimeError(f"separador não devolveu os stems {sorted(faltando)}")

        # Escreve numa pasta temporária e renomeia: uma execução interrompida não deixa
        # um cache pela metade.
        tmp = destino.with_name(destino.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        for s in STEMS:
            audio_io.save(tmp / f"{s}.wav", stems[s])
        shutil.rmtree(destino, ignore_errors=True)
        tmp.rename(destino)
        return esperados


class DemucsSeparator(CachedSeparator):
    """Demucs v4 (`demucs.api.Separator`). O modelo só é carregado na primeira separação."""

    def __init__(self, cache_dir: Path = CACHE_DIR, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cache_dir)
        self.cfg = cfg or load_config("analise")["stems"]
        self.nome = str(self.cfg["modelo"])

    @cached_property
    def _separator(self) -> Any:
        from demucs.api import Separator as DemucsApi

        return DemucsApi(
            model=self.nome,
            device=resolve_device(self.cfg["device"]),
            shifts=int(self.cfg["shifts"]),
        )

    def _run(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        import torch

        sep = self._separator
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        _, stems = sep.separate_tensor(wav, sr)
        saida: dict[str, np.ndarray] = {}
        for nome, tensor in stems.items():
            a = tensor.detach().cpu().numpy().astype(np.float32)
            if sep.samplerate != sr:
                import librosa

                a = librosa.resample(a, orig_sr=sep.samplerate, target_sr=sr)
            saida[nome] = a
        return saida
