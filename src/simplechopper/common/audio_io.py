"""Leitura e escrita de áudio.

Convenção interna: arrays float32 com formato (canais, amostras), sempre estéreo, 44,1 kHz.
Saída sempre em WAV 24-bit. Nunca sobrescreve arquivos existentes por padrão.

Referência: librosa.load (decodifica WAV/MP3 via soundfile, com fallback para ffmpeg)
e soundfile.write.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 44_100


def load(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Carrega um arquivo de áudio como float32 estéreo (2, n) na taxa `sr`."""
    audio, _ = librosa.load(str(path), sr=sr, mono=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    elif audio.shape[0] > 2:
        audio = audio[:2]
    elif audio.shape[0] == 1:
        audio = np.concatenate([audio, audio])
    return audio


def save(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE, overwrite: bool = False) -> Path:
    """Grava `audio` (canais, n) como WAV 24-bit. Recusa sobrescrever, salvo `overwrite=True`."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} já existe; não sobrescrevo arquivos.")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2:
        data = data.T  # soundfile espera (n, canais)
    sf.write(str(path), data, sr, subtype="PCM_24")
    return path


def duration_seconds(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Duração em segundos de um array (canais, n) ou (n,)."""
    return float(audio.shape[-1]) / sr
