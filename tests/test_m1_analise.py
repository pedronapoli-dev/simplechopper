"""M1 — Análise: BPM, downbeats, tom, features por tempo e stems com cache."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from simplechopper.common import analysis, audio_io
from simplechopper.common.stems import STEMS, CachedSeparator
from tests.fixtures import synth

SR = synth.SR
ml = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("beat_this", "essentia", "demucs")),
    reason="exige o extra 'ml' (uv sync --extra ml)",
)

# Tom relativo de cada tom das fixtures: aceito, mas como aviso (CLAUDE.md, seção 7).
RELATIVO = {"Fm": "Ab", "C": "Am"}


# --- Sem modelos (rápidos) ---------------------------------------------------------------------


def test_bpm_from_beats_dilui_quantizacao() -> None:
    bpm = 95.0
    verdadeiro = np.arange(32) * 60 / bpm
    quantizado = np.round(verdadeiro / 0.02) * 0.02  # Beat This! roda a 50 fps
    assert abs(analysis.bpm_from_beats(quantizado) - bpm) < 0.2
    with pytest.raises(ValueError):
        analysis.bpm_from_beats(np.array([0.0]))


def test_regularize_downbeats_corrige_bordas() -> None:
    beats = np.arange(32) * 0.5
    verdadeiros = beats[::4]
    detectados = np.r_[verdadeiros[:3], verdadeiros[4:], beats[-1]]  # 4º perdido, último extra
    detectados[3] += 0.02
    assert np.allclose(analysis.regularize_downbeats(beats, detectados), verdadeiros)
    # compasso ternário com anacruse de 1 tempo
    beats3 = np.arange(25) * 0.5
    assert np.allclose(analysis.regularize_downbeats(beats3, beats3[1::3]), beats3[1::3])


def test_chroma_por_tempo_acha_notas_do_acorde() -> None:
    bpm = 120
    audio = synth.progression([synth.F_MENOR], bpm, 2)
    beats = np.arange(8) * 60 / bpm
    croma = analysis.chroma_por_tempo(audio, SR, beats)
    assert croma.shape == (12, 8)
    top3 = set(np.argsort(croma.mean(axis=1))[-3:].tolist())
    assert top3 == {5, 8, 0}  # F, Ab, C


def test_centroide_sobe_com_registro() -> None:
    beats = np.arange(4) * 0.5
    grave = analysis.centroide_por_tempo(synth.chord([36, 40, 43], 2.0), SR, beats)
    agudo = analysis.centroide_por_tempo(synth.chord([84, 88, 91], 2.0), SR, beats)
    assert grave.shape == (4,)
    assert np.all(agudo > grave)


def test_rms_por_tempo_acompanha_volume() -> None:
    forte = synth.chord(synth.C_MAIOR, 1.0, amp=0.4)
    fraco = synth.chord(synth.C_MAIOR, 1.0, amp=0.1)
    audio = np.concatenate([forte, fraco], axis=1)
    rms = analysis.rms_por_tempo(audio, SR, [0.0, 1.0])
    assert rms[0] > 2 * rms[1]


def test_onsets_no_click_track() -> None:
    bpm = 100
    silencio = 0.1
    clicks = synth.click_track(bpm, 2)
    audio = np.concatenate([np.zeros((2, int(silencio * SR)), np.float32), clicks], axis=1)
    ataques = analysis.onsets(audio, SR)
    esperados = silencio + np.arange(8) * 60 / bpm
    assert len(ataques) == len(esperados)
    assert np.max(np.abs(ataques - esperados)) < 0.03


class FakeSeparator(CachedSeparator):
    """Separador falso para testar o cache sem PyTorch."""

    nome = "fake"

    def __init__(self, cache_dir: Path) -> None:
        super().__init__(cache_dir)
        self.chamadas = 0

    def _run(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        self.chamadas += 1
        return {s: audio * (i + 1) / 10 for i, s in enumerate(STEMS)}


def test_stems_cache(tmp_path: Path) -> None:
    fonte = audio_io.save(tmp_path / "fonte.wav", synth.chord(synth.F_MENOR, 1.0))
    sep = FakeSeparator(tmp_path / "cache")
    stems = sep.separate(fonte)
    assert set(stems) == set(STEMS)
    assert all(p.exists() for p in stems.values())
    assert sep.separate(fonte) == stems
    assert sep.chamadas == 1  # segunda chamada veio do cache
    assert not any(p.name.endswith(".tmp") for p in sep.cache_path(fonte).parent.iterdir())


# --- Com modelos (Beat This!, Essentia, Demucs) ------------------------------------------------


@ml
@pytest.mark.ml
@pytest.mark.parametrize("bpm", [70, 82, 95, 120, 140])
def test_bpm_e_downbeats(bpm: float) -> None:
    compassos = 8
    audio = synth.drum_loop(bpm, compassos, synth.PROG_F_MENOR)
    detectado, beats, downbeats = analysis.detect_beats(audio, SR)
    assert abs(detectado - bpm) <= 1
    assert len(beats) == compassos * 4
    esperados = np.arange(compassos) * 4 * 60 / bpm
    assert len(downbeats) == compassos
    assert np.max(np.abs(np.asarray(downbeats) - esperados)) < 0.05


@ml
@pytest.mark.ml
@pytest.mark.parametrize("prog,tom", [(synth.PROG_F_MENOR, "Fm"), (synth.PROG_C_MAIOR, "C")])
def test_tom(prog: list[list[int]], tom: str) -> None:
    audio = synth.progression(prog, 90, 4)
    detectado, confianca, baixa = analysis.detect_key(audio, SR)
    if detectado == RELATIVO[tom]:
        pytest.xfail(f"tom relativo ({detectado}) em vez de {tom}")
    assert detectado == tom
    assert 0 <= confianca <= 1
    assert not baixa


@ml
@pytest.mark.ml
def test_analyze_file_usa_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fonte = audio_io.save(tmp_path / "loop.wav", synth.drum_loop(82, 8, synth.PROG_F_MENOR))
    a = analysis.analyze_file(fonte, cache_dir=tmp_path / "cache")
    assert abs(a.bpm - 82) <= 1 and a.tom == "Fm"
    assert len(a.downbeats) == 8

    def falha(*_: object, **__: object) -> None:
        raise AssertionError("recalculou em vez de usar o cache")

    monkeypatch.setattr(analysis, "analyze", falha)
    assert analysis.analyze_file(fonte, cache_dir=tmp_path / "cache") == a


@ml
@pytest.mark.ml
def test_demucs_separa_e_cacheia(tmp_path: Path) -> None:
    from simplechopper.common.stems import DemucsSeparator

    audio = synth.drum_loop(100, 2, synth.PROG_C_MAIOR)
    fonte = audio_io.save(tmp_path / "loop.wav", audio)
    sep = DemucsSeparator(cache_dir=tmp_path / "cache")
    stems = sep.separate(fonte)
    assert set(stems) == set(STEMS)
    for p in stems.values():
        s = audio_io.load(p)
        assert s.shape == audio.shape
    mtimes = {k: p.stat().st_mtime_ns for k, p in stems.items()}
    assert DemucsSeparator(cache_dir=tmp_path / "cache").separate(fonte) == stems
    assert {k: p.stat().st_mtime_ns for k, p in stems.items()} == mtimes
