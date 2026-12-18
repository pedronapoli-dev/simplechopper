"""MIDI — M3/M4.

- Ler loops MIDI das partes (Arranjador).
- Escrever mapa de pads que dispara os chops num Drum Rack/Simpler (Chopper).
- Escrever o arranjo multitrack com marcadores de seção (Arranjador).

Referência: pretty_midi — https://craffel.github.io/pretty-midi/
"""

from __future__ import annotations

# Drum Rack do Ableton começa os pads em C1 (nota 36).
PAD_NOTA_BASE = 36

# TODO(M3): write_pad_map(chops, bpm, padrao_16_passos, caminho)
# TODO(M4): read_part(caminho) / write_arrangement(plano, caminho)
