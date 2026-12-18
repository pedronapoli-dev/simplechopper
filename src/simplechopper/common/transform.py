"""Transformações de áudio — M1/M3.

- time-stretch e pitch-shift via pyrubberband (binário Rubber Band; `brew install rubberband`)
- corte em grade: frases sempre com número inteiro de compassos, começando no downbeat
  (regra do the-good-bits: https://github.com/itsdarklikehell/the-good-bits)
"""

from __future__ import annotations

# TODO: stretch_to_bpm(audio, sr, bpm_origem, bpm_alvo) -> np.ndarray
# TODO: transpose(audio, sr, semitons) -> np.ndarray
# TODO: slice_bars(audio, sr, downbeats, inicio_compasso, n_compassos) -> np.ndarray
