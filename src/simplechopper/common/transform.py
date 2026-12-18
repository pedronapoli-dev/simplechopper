"""Transformações de áudio: esticar, transpor e cortar em grade de compassos.

- time-stretch e pitch-shift via pyrubberband (binário Rubber Band; `brew install rubberband`)
  https://pyrubberband.readthedocs.io — `pyrubberband.time_stretch` / `pitch_shift`.
- corte em grade: frases sempre com número inteiro de compassos, começando no downbeat
  (regra do the-good-bits: https://github.com/itsdarklikehell/the-good-bits)

Áudio no formato interno (canais, n); o pyrubberband espera (n, canais).
"""

from __future__ import annotations

import librosa
import numpy as np
import pyrubberband as pyrb


def _rb(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    return a.T if a.ndim == 2 else a


def _back(y: np.ndarray, ndim: int) -> np.ndarray:
    out = np.asarray(y, dtype=np.float32)
    return out.T if ndim == 2 else out


def stretch_ratio(bpm_origem: float, bpm_alvo: float) -> float:
    """Fator de duração: duração_final = duração_original × fator."""
    if bpm_origem <= 0 or bpm_alvo <= 0:
        raise ValueError("BPM precisa ser positivo")
    return bpm_origem / bpm_alvo


def stretch_to_bpm(audio: np.ndarray, sr: int, bpm_origem: float, bpm_alvo: float) -> np.ndarray:
    """Estica `audio` de `bpm_origem` para `bpm_alvo` sem mudar a altura.

    A saída tem exatamente round(n × bpm_origem / bpm_alvo) amostras, para que loops
    continuem com duração exata em compassos.
    """
    n_alvo = int(round(audio.shape[-1] * stretch_ratio(bpm_origem, bpm_alvo)))
    if bpm_origem == bpm_alvo:
        return np.asarray(audio, dtype=np.float32).copy()
    y = pyrb.time_stretch(_rb(audio), sr, rate=bpm_alvo / bpm_origem)
    out = _back(y, np.ndim(audio))
    return np.asarray(librosa.util.fix_length(out, size=n_alvo, axis=-1), dtype=np.float32)


def transpose(audio: np.ndarray, sr: int, semitons: float) -> np.ndarray:
    """Transpõe `audio` em `semitons` sem mudar a duração."""
    if semitons == 0:
        return np.asarray(audio, dtype=np.float32).copy()
    y = pyrb.pitch_shift(_rb(audio), sr, n_steps=semitons)
    out = _back(y, np.ndim(audio))
    return np.asarray(librosa.util.fix_length(out, size=audio.shape[-1], axis=-1), np.float32)


def bar_bounds(
    downbeats: list[float] | np.ndarray, inicio_compasso: int, n_compassos: int
) -> tuple[float, float]:
    """(início, fim) em segundos de `n_compassos` a partir do downbeat `inicio_compasso`.

    O fim do último compasso (que não tem downbeat seguinte) é estimado pela mediana
    da duração dos compassos.
    """
    d = np.asarray(downbeats, dtype=np.float64)
    if n_compassos < 1 or inicio_compasso < 0 or inicio_compasso >= len(d):
        raise ValueError("compassos fora do intervalo dos downbeats")
    fim_idx = inicio_compasso + n_compassos
    if fim_idx < len(d):
        return float(d[inicio_compasso]), float(d[fim_idx])
    if len(d) < 2 or fim_idx > len(d):
        raise ValueError("compassos fora do intervalo dos downbeats")
    compasso = float(np.median(np.diff(d)))
    return float(d[inicio_compasso]), float(d[-1] + compasso)


def slice_bars(
    audio: np.ndarray,
    sr: int,
    downbeats: list[float] | np.ndarray,
    inicio_compasso: int,
    n_compassos: int,
) -> np.ndarray:
    """Corta `n_compassos` inteiros começando no downbeat `inicio_compasso`.

    Se o último compasso passar do fim do áudio, completa com silêncio.
    """
    inicio, fim = bar_bounds(downbeats, inicio_compasso, n_compassos)
    a, b = int(round(inicio * sr)), int(round(fim * sr))
    trecho = np.asarray(audio[..., a:b], dtype=np.float32)
    return np.asarray(librosa.util.fix_length(trecho, size=b - a, axis=-1), np.float32)


def stretch_to_length(audio: np.ndarray, sr: int, n_amostras: int) -> np.ndarray:
    """Estica `audio` para exatamente `n_amostras` sem mudar a altura (Rubber Band).

    Usado nos chops: cada trecho da fonte vira um número inteiro de passos na grade da âncora,
    absorvendo também pequenas variações de andamento da fonte.
    """
    if n_amostras <= 0:
        raise ValueError("n_amostras precisa ser positivo")
    n = audio.shape[-1]
    if n == 0:
        return np.zeros((*audio.shape[:-1], n_amostras), dtype=np.float32)
    if abs(n - n_amostras) > 1:
        y = pyrb.time_stretch(_rb(audio), sr, rate=n / n_amostras)
        audio = _back(y, np.ndim(audio))
    return np.asarray(librosa.util.fix_length(audio, size=n_amostras, axis=-1), np.float32)


def fade(audio: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """Fade linear de `ms` milissegundos nas duas pontas (evita clique nos cortes)."""
    out = np.asarray(audio, dtype=np.float32).copy()
    n = min(int(sr * ms / 1000), out.shape[-1] // 2)
    if n > 0:
        rampa = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[..., :n] *= rampa
        out[..., -n:] *= rampa[::-1]
    return out
