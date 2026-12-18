"""Análise de áudio — M1.

Responsabilidades:
- BPM, beats e downbeats: Beat This! (CPJKU, ISMIR 2024) — https://github.com/CPJKU/beat_this
- Tom: Essentia KeyExtractor (AGPL; isolado aqui para poder trocar) — https://essentia.upf.edu
- Croma, onsets, centroide espectral, RMS: librosa.

Regras: funções puras (entra array, sai valor); limites vindos de config/; citar a referência
no docstring de cada função implementada. Ver CLAUDE.md, seções 2, 7 e 8.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Analysis:
    bpm: float
    beats: list[float] = field(default_factory=list)  # segundos
    downbeats: list[float] = field(default_factory=list)  # segundos
    tom: str | None = None  # ex.: "Fm"
    tom_confianca: float | None = None


# TODO(M1): detect_beats(audio, sr) -> (bpm, beats, downbeats)   [Beat This!]
# TODO(M1): detect_key(audio, sr) -> (tom, confianca)            [Essentia KeyExtractor]
# TODO(M1): chroma_por_tempo(audio, sr, beats) -> np.ndarray     [librosa.feature.chroma_cqt]
# TODO(M1): centroide_por_tempo / onsets / rms                   [librosa]
