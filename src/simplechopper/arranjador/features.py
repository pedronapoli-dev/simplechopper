"""Peso de energia por parte — M4.

Análise automática, sem ouvir (docs/contexto-arranjador.md, "Análise automática"):
- MIDI: densidade de notas, registro médio, velocity, ataques por compasso (pretty_midi).
- Áudio: RMS, centroide espectral e densidade de onsets por tempo (librosa, via
  common/analysis.py).
Resultado: peso de energia (0–1) = média de intensidade (velocity ou RMS em dB) e densidade
de ataques, e registro (grave/médio/agudo). Limites em config/arranjador.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simplechopper.common import analysis, audio_io
from simplechopper.common.config import load_config
from simplechopper.common.manifest import Part, PartType
from simplechopper.common.midi import Nota


@dataclass(frozen=True)
class PartFeatures:
    nome: str
    energia: float  # 0–1
    registro: str  # grave | medio | agudo | desconhecido
    intensidade: float  # 0–1
    densidade: float  # ataques por tempo
    ataques_por_compasso: float
    estimado: bool = False  # True quando não havia arquivo (padrão por papel)


def _registro(valor: float, limites: dict[str, float]) -> str:
    if valor < float(limites["limite_grave"]):
        return "grave"
    return "medio" if valor < float(limites["limite_agudo"]) else "agudo"


def _energia(intensidade: float, densidade: float, cfg: dict[str, Any]) -> float:
    dens = float(np.clip(densidade / float(cfg["ataques_por_tempo_max"]), 0.0, 1.0))
    return float(np.clip((intensidade + dens) / 2, 0.0, 1.0))


def midi_features(
    nome: str, notas: list[Nota], loop_tempos: float, cfg: dict[str, Any] | None = None
) -> PartFeatures:
    c = cfg or load_config("arranjador")
    if not notas:
        return PartFeatures(nome, 0.0, "desconhecido", 0.0, 0.0, 0.0)
    ataques = len({round(n.inicio * 16) for n in notas})  # acordes contam como 1 ataque
    densidade = ataques / loop_tempos
    intensidade = float(np.mean([n.velocity for n in notas])) / 127
    pitch = float(np.mean([n.pitch for n in notas]))
    return PartFeatures(
        nome,
        _energia(intensidade, densidade, c["energia"]),
        _registro(pitch, c["registro"]["midi_nota"]),
        intensidade,
        densidade,
        densidade * 4,
    )


def audio_features(
    nome: str, audio: np.ndarray, sr: int, bpm: float, cfg: dict[str, Any] | None = None
) -> PartFeatures:
    c = cfg or load_config("arranjador")
    e = c["energia"]
    tempos = audio_io.duration_seconds(audio, sr) * bpm / 60
    beats = np.arange(max(int(tempos), 1)) * 60 / bpm
    mono = analysis.to_mono(audio)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    if rms <= 0:
        return PartFeatures(nome, 0.0, "desconhecido", 0.0, 0.0, 0.0)
    # RMS do sinal inteiro: a mediana por tempo some em partes percussivas (o som decai
    # entre os golpes e a maioria dos quadros fica quase em silêncio)
    db = 20 * np.log10(rms)
    intensidade = float(np.clip((db - e["rms_db_min"]) / (e["rms_db_max"] - e["rms_db_min"]), 0, 1))
    densidade = len(analysis.onsets(audio, sr)) / max(tempos, 1e-9)
    cent = float(np.median(analysis.centroide_por_tempo(audio, sr, beats)))
    return PartFeatures(
        nome,
        _energia(intensidade, densidade, e),
        _registro(cent, c["registro"]["audio_hz"]),
        intensidade,
        densidade,
        densidade * 4,
    )


def part_features(
    parte: Part, base: Path, bpm: float, loop_compassos: int, cfg: dict[str, Any] | None = None
) -> PartFeatures:
    """Features de uma parte do manifesto; arquivo relativo à pasta do manifesto (`base`).
    Sem arquivo (manifesto escrito à mão): energia padrão do papel."""
    c = cfg or load_config("arranjador")
    if parte.arquivo is None or not (base / parte.arquivo).exists():
        padrao = float(c["energia"]["padrao_por_papel"].get(parte.papel.value, 0.5))
        return PartFeatures(parte.nome, padrao, "desconhecido", padrao, 0.0, 0.0, estimado=True)
    caminho = base / parte.arquivo
    if parte.tipo is PartType.MIDI:
        from simplechopper.common.midi import read_part

        notas, _ = read_part(caminho)
        return midi_features(parte.nome, notas, loop_compassos * 4, c)
    return audio_features(parte.nome, audio_io.load(caminho), audio_io.SAMPLE_RATE, bpm, c)
