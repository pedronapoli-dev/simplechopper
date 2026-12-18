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
Bb_MENOR = [58, 61, 65]  # Bb3 Db4 F4
C_MENOR = [48, 51, 55]  # C3 Eb3 G3
Ab_MAIOR = [56, 60, 63]  # Ab3 C4 Eb4
F_MAIOR = [53, 57, 60]  # F3 A3 C4
G_MAIOR = [55, 59, 62]  # G3 B3 D4

PROG_F_MENOR = [F_MENOR, Bb_MENOR, C_MENOR, Ab_MAIOR]  # i iv v VI
PROG_C_MAIOR = [C_MAIOR, F_MAIOR, G_MAIOR, C_MAIOR]  # I IV V I


def _decaimento(n: int, freq: float, decay: float, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    return np.exp(-t * decay) * np.sin(2 * np.pi * freq * t)


def progression(acordes: list[list[int]], bpm: float, compassos: int, sr: int = SR) -> np.ndarray:
    """Um acorde por compasso (4/4), em ciclo. Retorna (2, n)."""
    seg_compasso = 4 * 60.0 / bpm
    n = int(round(compassos * seg_compasso * sr))
    out = np.zeros(n, dtype=np.float32)
    for c in range(compassos):
        inicio = int(round(c * seg_compasso * sr))
        fim = int(round((c + 1) * seg_compasso * sr))
        out[inicio:fim] += chord(acordes[c % len(acordes)], (fim - inicio) / sr, sr)[0]
    return np.stack([out, out])


def drum_loop(
    bpm: float, compassos: int, acordes: list[list[int]] | None = None, sr: int = SR, seed: int = 0
) -> np.ndarray:
    """Loop 4/4 com downbeat marcado: kick no 1 e no "e" do 3, caixa no 2 e no 4,
    chimbal em colcheias e (opcional) um acorde novo a cada compasso. Retorna (2, n).

    O downbeat fica marcado pelo kick e pela troca de acorde, como num loop real;
    clicks puros não bastam para um detector de downbeat.
    """
    rng = np.random.default_rng(seed)
    seg_tempo = 60.0 / bpm
    n = int(round(compassos * 4 * seg_tempo * sr))
    out = np.zeros(n, dtype=np.float64)
    for i in range(compassos * 8):  # colcheias
        inicio = int(round(i * seg_tempo / 2 * sr))
        m = min(int(0.3 * sr), n - inicio)
        tempo, contratempo = (i // 2) % 4, i % 2 == 1
        env = np.exp(-np.arange(m) / sr * 30)
        if (tempo == 0 and not contratempo) or (tempo == 2 and contratempo):
            amp = 0.9 if tempo == 0 else 0.6
            out[inicio : inicio + m] += amp * (
                _decaimento(m, 55, 25, sr) + 0.5 * _decaimento(m, 110, 40, sr)
            )
        if tempo in (1, 3) and not contratempo:
            out[inicio : inicio + m] += 0.5 * rng.standard_normal(m) * env
            out[inicio : inicio + m] += 0.3 * _decaimento(m, 200, 30, sr)
        h = min(int(0.05 * sr), n - inicio)
        ruido = np.diff(np.r_[0.0, rng.standard_normal(h)])
        out[inicio : inicio + h] += 0.1 * ruido * np.exp(-np.arange(h) / sr * 80)
    if acordes:
        out += 1.5 * progression(acordes, bpm, compassos, sr)[0, :n]
    mono = out.astype(np.float32)
    return np.stack([mono, mono])


def melody(
    notas_midi: list[int],
    bpm: float,
    compassos: int,
    sr: int = SR,
    notas_por_tempo: int = 1,
    amp: float = 0.3,
) -> np.ndarray:
    """Linha melódica: uma nota (senoide + 2º harmônico, decaimento) por subdivisão, em ciclo.
    Retorna (2, n)."""
    seg_nota = 60.0 / bpm / notas_por_tempo
    total = compassos * 4 * notas_por_tempo
    n = int(round(compassos * 4 * 60.0 / bpm * sr))
    out = np.zeros(n, dtype=np.float64)
    for k in range(total):
        inicio = int(round(k * seg_nota * sr))
        m = min(int(round(seg_nota * sr)), n - inicio)
        f = midi_to_hz(notas_midi[k % len(notas_midi)])
        out[inicio : inicio + m] += amp * (
            _decaimento(m, f, 6, sr) + 0.3 * _decaimento(m, 2 * f, 9, sr)
        )
    mono = out.astype(np.float32)
    return np.stack([mono, mono])
