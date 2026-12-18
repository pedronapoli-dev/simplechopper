"""M3 — Chopper ponta a ponta: âncora, candidatos, moldes, render e CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from typer.testing import CliRunner

from simplechopper.chopper import molds, pipeline
from simplechopper.chopper import thermometer as th
from simplechopper.chopper.anchor import choose_anchor
from simplechopper.chopper.candidates import build_grid
from simplechopper.chopper.render import loop_samples
from simplechopper.cli import app
from simplechopper.common import audio_io
from simplechopper.common.analysis import Analysis
from simplechopper.common.manifest import Manifest
from tests.fixtures import synth

SR = synth.SR
ml = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("beat_this", "essentia", "demucs")),
    reason="exige o extra 'ml' (uv sync --extra ml)",
)

# melodia em Fm (notas do acorde e da escala), registro agudo
MELODIA_FM = [77, 80, 84, 80, 79, 77, 75, 77]


def _analise(bpm: float, compassos: int, tom: str | None, dur: float) -> Analysis:
    beats = (np.arange(compassos * 4) * 60 / bpm).tolist()
    return Analysis(
        bpm=bpm, beats=beats, downbeats=beats[::4], tom=tom, tom_confianca=0.9, duracao=dur
    )


@pytest.fixture
def fontes(tmp_path: Path) -> dict[str, object]:
    """Âncora (Rhodes + bateria, Fm, 82 BPM), voz sintética (Fm, 90 BPM) e um one-shot curto."""
    rhodes = synth.drum_loop(82, 8, synth.PROG_F_MENOR)
    voz = synth.melody(MELODIA_FM, 90, 8, notas_por_tempo=2)
    hit = synth.chord([60], 0.3)
    caminhos = {
        "rhodes": audio_io.save(tmp_path / "src" / "rhodes.wav", rhodes),
        "voz": audio_io.save(tmp_path / "src" / "voz.wav", voz),
        "hit": audio_io.save(tmp_path / "src" / "hit.wav", hit),
    }
    analises = {
        caminhos["rhodes"]: _analise(82, 8, "Fm", audio_io.duration_seconds(rhodes)),
        caminhos["voz"]: _analise(90, 8, "Fm", audio_io.duration_seconds(voz)),
    }

    def analyzer(p: Path) -> Analysis:
        if p not in analises:
            raise ValueError("curta demais")
        return analises[p]

    return {"caminhos": caminhos, "analyzer": analyzer, "saida": tmp_path / "runs"}


def _run(fx: dict[str, object], seed: int = 0, **kw: object) -> pipeline.RunResult:
    c = fx["caminhos"]
    assert isinstance(c, dict)
    return pipeline.run(
        [c["rhodes"], c["voz"], c["hit"]],
        saida=fx["saida"],  # type: ignore[arg-type]
        ancora=c["rhodes"],
        compassos=2,
        seed=seed,
        analyzer=fx["analyzer"],  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )


# --- Unidades ----------------------------------------------------------------------------------


def test_choose_anchor() -> None:
    a = _analise(90, 4, "C", 10.0)
    b = Analysis(**{**a.to_dict(), "tom_confianca": 0.95})
    sem_tom = Analysis(**{**a.to_dict(), "tom": None})
    assert choose_anchor([a, b]) == 1
    assert choose_anchor([a, b], explicita=0) == 0
    assert choose_anchor([sem_tom, a]) == 1
    with pytest.raises(ValueError):
        choose_anchor([a], explicita=3)


def test_grid_half_double_time() -> None:
    a = _analise(45, 4, "C", 4 * 4 * 60 / 45)
    g2 = build_grid(a, 90, 0, 2.0)  # cada tempo da fonte vale 2 da âncora
    assert len(g2.tempos) == 2 * len(a.beats) - 1
    assert np.allclose(np.diff(g2.tempos), 60 / 90)
    assert np.allclose(g2.tempos[g2.downbeats], np.arange(len(g2.downbeats)) * 4 * 60 / 90)
    b = _analise(180, 8, "C", 8 * 4 * 60 / 180)
    g05 = build_grid(b, 90, 0, 0.5)
    assert np.allclose(np.diff(g05.tempos), 60 / 90)
    assert np.allclose(np.diff(g05.tempos[g05.downbeats]), 4 * 60 / 90)


def test_override_bpm_regera_grade() -> None:
    a = _analise(80, 4, "C", 12.0)
    b = pipeline.apply_override(a, pipeline.Override(tom="Am", bpm=120))
    assert b.tom == "Am" and b.bpm == 120
    assert np.allclose(np.diff(b.beats), 0.5)
    assert np.allclose(np.diff(b.downbeats), 2.0)


# --- Pipeline ----------------------------------------------------------------------------------


def test_pipeline_gera_4_variantes_completas(fontes: dict[str, object]) -> None:
    r = _run(fontes)
    assert r.ancora == "rhodes" and r.tom == "Fm" and r.bpm == 82
    assert [v.molde for v in r.variantes] == list(molds.MOLDES)
    assert any("hit" in a for a in r.avisos)  # fonte curta tratada, não derruba o run
    assert (r.pasta / "resumo.md").exists()
    n_loop = loop_samples(2, 82, SR)
    for v in r.variantes:
        p = v.pasta
        loop = audio_io.load(p / "loop.wav")
        assert loop.shape == (2, n_loop)
        assert np.max(np.abs(loop)) > 0.01
        m = Manifest.load(p / "manifest.yaml")
        assert m.bpm == 82 and m.tom == "Fm" and m.loop_compassos == 2
        assert 1 <= len(m.partes) <= molds.MAX_CAMADAS
        assert m.partes[0].papel.value == "fio_condutor"
        for parte in m.partes:
            assert parte.arquivo is not None
            assert audio_io.load(p / parte.arquivo).shape == (2, n_loop)
        arranjo = json.loads((p / "arranjo.json").read_text(encoding="utf-8"))
        midi = pretty_midi.PrettyMIDI(str(p / "pads.mid"))
        notas = midi.instruments[0].notes
        assert len(notas) == len(arranjo["eventos"])
        assert {n.pitch - 36 for n in notas} <= set(range(len(arranjo["chops"])))
        assert len(list((p / "chops").glob("*.wav"))) == len(arranjo["chops"])
        termo = json.loads((p / "termometro.json").read_text(encoding="utf-8"))
        assert 0 <= termo["nota"] <= 100


def test_bpm_da_ancora_arredondado(fontes: dict[str, object]) -> None:
    c = fontes["caminhos"]
    assert isinstance(c, dict)
    real = fontes["analyzer"]

    def quase_82(p: Path) -> Analysis:
        a = real(p)  # type: ignore[operator]
        return Analysis(**{**a.to_dict(), "bpm": 82.03}) if p == c["rhodes"] else a

    r = _run({**fontes, "analyzer": quase_82})
    assert r.bpm == 82.0
    assert Manifest.load(r.variantes[0].pasta / "manifest.yaml").bpm == 82.0


def test_pipeline_deterministico(fontes: dict[str, object], tmp_path: Path) -> None:
    a = _run(fontes, seed=7)
    b = _run({**fontes, "saida": tmp_path / "outra"}, seed=7)
    for va, vb in zip(a.variantes, b.variantes, strict=True):
        assert (va.pasta / "arranjo.json").read_text() == (vb.pasta / "arranjo.json").read_text()


def test_moldes_regras(fontes: dict[str, object]) -> None:
    r = _run(fontes)
    for v in r.variantes:
        arr = json.loads((v.pasta / "arranjo.json").read_text(encoding="utf-8"))
        total = arr["compassos"] * arr["passos_por_compasso"]
        assert all(e["inicio"] + e["passos"] <= total for e in arr["eventos"])
        # todo chop de frase começa num downbeat da fonte
        for c in arr["chops"]:
            if c["tipo"] == "frase":
                bpm = 82 if c["fonte"] == "rhodes" else 90
                compasso = 4 * 60 / bpm
                assert abs(c["inicio_s"] / compasso - round(c["inicio_s"] / compasso)) < 1e-6
        molde = arr["molde"]
        tipos = [arr["chops"][e["chop"]]["tipo"] for e in arr["eventos"]]
        if molde == "resequenciado":
            anc = [
                e["chop"] for e in arr["eventos"] if arr["chops"][e["chop"]]["fonte"] == "rhodes"
            ]
            assert anc[0] == anc[1] == anc[3] != anc[2]  # A-A-B-A
        if molde == "pergunta_resposta":
            fim = [e for e in arr["eventos"] if e["inicio"] >= total - 8]
            assert fim and all(arr["chops"][e["chop"]]["fonte"] != "rhodes" for e in fim)
        if molde == "corte_final":
            ultimo = [e for e in arr["eventos"] if e["inicio"] + e["passos"] > total - 4]
            assert all(e["passos"] == 1 and e["inicio"] >= total - 4 for e in ultimo)
        assert "frase" in tipos or "fatia" in tipos


def test_escolher_copia_termometro(fontes: dict[str, object]) -> None:
    r = _run(fontes)
    res = CliRunner().invoke(app, ["escolher", str(r.pasta), "3"])
    assert res.exit_code == 0
    linha = json.loads((r.pasta.parent / "choices.jsonl").read_text(encoding="utf-8").strip())
    assert linha["termometro"]["nota"] == round(r.variantes[2].termometro.nota, 1)
    # todas as variantes entram no registro: a escolha só calibra comparada às outras
    assert [v["variante"] for v in linha["variantes"]] == [1, 2, 3, 4]
    assert [v["molde"] for v in linha["variantes"]] == [v.molde for v in r.variantes]
    assert [v["nota"] for v in linha["variantes"]] == [
        round(v.termometro.nota, 1) for v in r.variantes
    ]
    assert set(linha["variantes"][0]["por_medida"]) == set(th.MEDIDAS)


def test_chop_so_aceita_1_2_ou_4_compassos(fontes: dict[str, object], tmp_path: Path) -> None:
    c = fontes["caminhos"]
    assert isinstance(c, dict)
    saida = tmp_path / "runs_3"
    res = CliRunner().invoke(
        app, ["chop", str(c["rhodes"]), "--compassos", "3", "--saida", str(saida)]
    )
    assert res.exit_code != 0 and "compassos" in res.output
    with pytest.raises(ValueError, match="compassos"):
        pipeline.run([c["rhodes"]], saida=saida, compassos=3, separator=None)
    assert not saida.exists()  # nada é escrito antes da validação


def test_chop_rejeita_override_invalido(fontes: dict[str, object]) -> None:
    c = fontes["caminhos"]
    assert isinstance(c, dict)
    res = CliRunner().invoke(app, ["chop", str(c["rhodes"]), "--fonte-tom", "rhodes=H"])
    assert res.exit_code != 0


# --- Ponta a ponta com modelos -----------------------------------------------------------------


@ml
@pytest.mark.ml
def test_cli_chop_ponta_a_ponta(fontes: dict[str, object], tmp_path: Path) -> None:
    c = fontes["caminhos"]
    assert isinstance(c, dict)
    saida = tmp_path / "runs_cli"
    res = CliRunner().invoke(
        app,
        [
            "chop",
            str(c["rhodes"]),
            str(c["voz"]),
            "--ancora",
            str(c["rhodes"]),
            "--compassos",
            "2",
            "--saida",
            str(saida),
        ],
    )
    assert res.exit_code == 0, res.output
    (run,) = list(saida.iterdir())
    assert sorted(p.name for p in run.glob("variante_*")) == [f"variante_{i}" for i in range(1, 5)]
    for v in run.glob("variante_*"):
        Manifest.load(v / "manifest.yaml")
        assert (v / "loop.wav").exists() and (v / "pads.mid").exists()
