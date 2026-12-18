"""M1 — Transformações: stretch, transposição e corte em compassos."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from simplechopper.common import analysis, transform
from tests.fixtures import synth

SR = synth.SR
rubberband = pytest.mark.skipif(
    shutil.which("rubberband") is None, reason="brew install rubberband"
)


@rubberband
def test_stretch_duracao_exata() -> None:
    audio = synth.click_track(90, 2)
    out = transform.stretch_to_bpm(audio, SR, 90, 82)
    assert out.shape == (2, int(round(audio.shape[1] * 90 / 82)))
    assert out.dtype == np.float32


@rubberband
def test_stretch_preserva_ataques() -> None:
    audio = np.concatenate([np.zeros((2, SR // 10), np.float32), synth.click_track(90, 2)], 1)
    out = transform.stretch_to_bpm(audio, SR, 90, 120)
    ataques = analysis.onsets(out, SR)
    esperados = (0.1 + np.arange(8) * 60 / 90) * 90 / 120
    assert len(ataques) == 8
    assert np.max(np.abs(ataques - esperados)) < 0.03


@rubberband
def test_transpose_muda_croma_e_nao_a_duracao() -> None:
    audio = synth.chord(synth.C_MAIOR, 2.0)
    out = transform.transpose(audio, SR, 2)  # C → D
    assert out.shape == audio.shape
    croma = analysis.chroma_por_tempo(out, SR, [0.0]).ravel()
    assert set(np.argsort(croma)[-3:].tolist()) == {2, 6, 9}  # D F# A


def test_slice_bars_comeca_no_downbeat_e_tem_compassos_inteiros() -> None:
    bpm = 100
    audio = synth.click_track(bpm, 4)
    compasso = 4 * 60 / bpm
    downbeats = np.arange(4) * compasso
    trecho = transform.slice_bars(audio, SR, downbeats, 1, 2)
    assert trecho.shape[1] == int(round(3 * compasso * SR)) - int(round(compasso * SR))
    assert np.argmax(np.abs(trecho[0, :2000])) < 50  # click do downbeat logo no início
    # último compasso: fim estimado pela duração mediana dos compassos
    final = transform.slice_bars(audio, SR, downbeats, 3, 1)
    assert abs(final.shape[1] - compasso * SR) <= 1
    with pytest.raises(ValueError):
        transform.slice_bars(audio, SR, downbeats, 3, 2)
