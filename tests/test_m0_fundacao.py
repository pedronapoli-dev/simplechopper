"""Testes de fumaça do M0: CLI, audio_io, manifesto e fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from simplechopper.cli import app
from simplechopper.common import audio_io
from simplechopper.common.manifest import Manifest, PartType, Role
from tests.fixtures import synth

runner = CliRunner()


def test_cli_help() -> None:
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0
    for cmd in ("doctor", "analisar", "chop", "arranjar", "escolher"):
        assert cmd in r.output


def test_doctor_roda() -> None:
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code in (0, 1)
    assert "Binários de sistema" in r.output


def test_click_track_duracao_exata() -> None:
    audio = synth.click_track(bpm=82, compassos=2)
    esperado = 2 * 4 * 60 / 82
    assert audio.shape[0] == 2
    assert abs(audio_io.duration_seconds(audio) - esperado) < 1e-3


def test_audio_roundtrip(tmp_path: Path) -> None:
    original = synth.chord(synth.F_MENOR, 1.0)
    caminho = audio_io.save(tmp_path / "acorde.wav", original)
    lido = audio_io.load(caminho)
    assert lido.shape == original.shape
    assert np.max(np.abs(lido - original)) < 1e-3


def test_save_recusa_sobrescrever(tmp_path: Path) -> None:
    audio = synth.chord(synth.C_MAIOR, 0.5)
    caminho = audio_io.save(tmp_path / "x.wav", audio)
    with pytest.raises(FileExistsError):
        audio_io.save(caminho, audio)


def _manifesto_exemplo() -> dict:
    return {
        "bpm": 82,
        "tom": "Fm",
        "loop_compassos": 4,
        "partes": [
            {"nome": "sample_rhodes", "tipo": "audio", "papel": "fio_condutor"},
            {"nome": "kick", "tipo": "midi", "papel": "fundacao"},
        ],
    }


def test_manifest_roundtrip(tmp_path: Path) -> None:
    m = Manifest.model_validate(_manifesto_exemplo())
    assert m.partes[0].tipo is PartType.AUDIO
    assert m.partes[1].papel is Role.FUNDACAO
    caminho = m.dump(tmp_path / "manifest.yaml")
    assert Manifest.load(caminho) == m


@pytest.mark.parametrize(
    "campo,valor",
    [("tom", "H#"), ("bpm", 0), ("loop_compassos", 0), ("partes", [])],
)
def test_manifest_invalido(campo: str, valor: object) -> None:
    dados = _manifesto_exemplo()
    dados[campo] = valor
    with pytest.raises(ValidationError):
        Manifest.model_validate(dados)


def test_manifest_nomes_repetidos() -> None:
    dados = _manifesto_exemplo()
    dados["partes"].append({"nome": "kick", "tipo": "audio", "papel": "ritmo"})
    with pytest.raises(ValidationError):
        Manifest.model_validate(dados)


def test_arranjar_valida_manifesto(tmp_path: Path) -> None:
    caminho = Manifest.model_validate(_manifesto_exemplo()).dump(tmp_path / "m.yaml")
    r = runner.invoke(app, ["arranjar", str(caminho), "--saida", str(tmp_path / "runs")])
    assert "Manifesto válido" in r.output
    assert r.exit_code == 0, r.output  # manifesto à mão, sem arquivos, também funciona


def test_escolher_grava_log(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "20261218-0100"
    run.mkdir(parents=True)
    r = runner.invoke(app, ["escolher", str(run), "2", "--nota", "groove bom"])
    assert r.exit_code == 0
    linha = json.loads((run.parent / "choices.jsonl").read_text(encoding="utf-8").strip())
    assert linha["variante"] == 2 and linha["run"] == run.name
