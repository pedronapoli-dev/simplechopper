"""MIDI — M3/M4.

- Escrever mapa de pads que dispara os chops num Drum Rack/Simpler (Chopper).
- Ler loops MIDI das partes e escrever o arranjo multitrack (Arranjador, M4).

Referência: pretty_midi — https://craffel.github.io/pretty-midi/
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi

# Drum Rack do Ableton começa os pads em C1 (nota 36).
PAD_NOTA_BASE = 36
VELOCITY = 100


def write_pad_map(
    disparos: Iterable[tuple[int, int, int]],
    bpm: float,
    passos_por_tempo: int,
    caminho: Path,
    nome: str = "pads",
) -> Path:
    """Escreve um .mid com uma nota por disparo `(pad, passo_inicial, n_passos)`.

    O pad 0 toca a nota 36 (C1), o pad 1 a 37 e assim por diante, como no Drum Rack.
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    inst = pretty_midi.Instrument(program=0, name=nome)
    passo_s = 60.0 / bpm / passos_por_tempo
    for pad, inicio, n in disparos:
        inst.notes.append(
            pretty_midi.Note(
                velocity=VELOCITY,
                pitch=PAD_NOTA_BASE + pad,
                start=inicio * passo_s,
                end=(inicio + n) * passo_s,
            )
        )
    pm.instruments.append(inst)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(caminho))
    return caminho


@dataclass(frozen=True)
class Nota:
    """Nota em TEMPOS (beats), independente do andamento."""

    inicio: float
    duracao: float
    pitch: int
    velocity: int


def read_part(caminho: Path) -> tuple[list[Nota], float]:
    """Lê todas as notas de um .mid (todas as trilhas) em tempos. Retorna (notas, bpm do arquivo).

    A conversão segundos → tempos usa o primeiro andamento do arquivo (pretty_midi
    `get_tempo_changes`); loops de parte têm andamento fixo.
    """
    pm = pretty_midi.PrettyMIDI(str(caminho))
    _, tempos = pm.get_tempo_changes()
    bpm = float(tempos[0]) if len(tempos) else 120.0
    k = bpm / 60.0
    notas = [
        Nota(n.start * k, (n.end - n.start) * k, int(n.pitch), int(n.velocity))
        for inst in pm.instruments
        for n in inst.notes
    ]
    return sorted(notas, key=lambda n: (n.inicio, n.pitch)), bpm


def write_tracks(
    trilhas: dict[str, list[Nota]],
    bpm: float,
    caminho: Path,
    marcadores: list[tuple[float, str]] | None = None,
) -> Path:
    """MIDI multitrack: uma trilha por parte (notas em tempos) + marcadores de texto
    (`(tempo, rótulo)`) para as seções."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    s = 60.0 / bpm
    for nome, notas in trilhas.items():
        inst = pretty_midi.Instrument(program=0, name=nome)
        for n in notas:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=int(np.clip(n.velocity, 1, 127)),
                    pitch=int(np.clip(n.pitch, 0, 127)),
                    start=n.inicio * s,
                    end=(n.inicio + n.duracao) * s,
                )
            )
        pm.instruments.append(inst)
    for tempo, rotulo in marcadores or []:
        pm.text_events.append(pretty_midi.Text(rotulo, tempo * s))
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(caminho))
    return caminho
