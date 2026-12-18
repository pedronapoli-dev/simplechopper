"""MIDI — M3/M4.

- Escrever mapa de pads que dispara os chops num Drum Rack/Simpler (Chopper).
- Ler loops MIDI das partes e escrever o arranjo multitrack (Arranjador, M4).

Referência: pretty_midi — https://craffel.github.io/pretty-midi/
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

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
