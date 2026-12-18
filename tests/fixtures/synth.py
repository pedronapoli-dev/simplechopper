"""Áudio sintético com propriedades conhecidas (BPM, tom, downbeats).

Nenhum áudio protegido entra no repositório: todas as fixtures são geradas por código.
"""

from __future__ import annotations

import numpy as np

SR = 44_100


def midi_to_hz(nota: int) -> float:
    return float(440.0 * 2 ** ((nota - 69) / 12))


def click_track(
    bpm: float, compassos: int, sr: int = SR, tempos_por_compasso: int = 4
) -> np.ndarray:
    """Clicks em BPM exato; downbeat mais agudo e mais forte. Retorna (2, n)."""
    seg_por_tempo = 60.0 / bpm
    n_tempos = compassos * tempos_por_compasso
    n = int(round(n_tempos * seg_por_tempo * sr))
    out = np.zeros(n, dtype=np.float32)
    dur = int(0.02 * sr)
    t = np.arange(dur) / sr
    env = np.exp(-t * 200).astype(np.float32)
    for i in range(n_tempos):
        inicio = int(round(i * seg_por_tempo * sr))
        downbeat = i % tempos_por_compasso == 0
        freq, amp = (1500.0, 0.9) if downbeat else (1000.0, 0.5)
        fim = min(inicio + dur, n)
        out[inicio:fim] += amp * env[: fim - inicio] * np.sin(2 * np.pi * freq * t[: fim - inicio])
    return np.stack([out, out])


def chord(notas_midi: list[int], segundos: float, sr: int = SR, amp: float = 0.2) -> np.ndarray:
    """Acorde de senoides com fade in/out curto. Retorna (2, n)."""
    n = int(round(segundos * sr))
    t = np.arange(n) / sr
    sinal = sum(np.sin(2 * np.pi * midi_to_hz(m) * t) for m in notas_midi)
    sinal = amp * np.asarray(sinal) / max(len(notas_midi), 1)
    fade = min(int(0.01 * sr), n // 2)
    if fade:
        rampa = np.linspace(0, 1, fade)
        sinal[:fade] *= rampa
        sinal[-fade:] *= rampa[::-1]
    mono = sinal.astype(np.float32)
    return np.stack([mono, mono])


# Acordes de referência
F_MENOR = [53, 56, 60]  # F3 Ab3 C4
C_MAIOR = [48, 52, 55]  # C3 E3 G3
