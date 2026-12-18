"""M4 — Arranjador: styles, features, operadores, planner, render e CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from simplechopper.arranjador import operators as ops
from simplechopper.arranjador.features import audio_features, midi_features, part_features
from simplechopper.arranjador.planner import plan, validate
from simplechopper.arranjador.render import render
from simplechopper.arranjador.styles import Style, load_style
from simplechopper.cli import app
from simplechopper.common import analysis, audio_io
from simplechopper.common.config import load_config
from simplechopper.common.manifest import Manifest, Role
from simplechopper.common.midi import Nota, write_tracks
from tests.fixtures import synth
from tests.test_m3_chopper import _run, fontes  # noqa: F401  (fixture reaproveitada)

SR = synth.SR
BPM = 82
CFG = load_config("arranjador")
CO = CFG["operadores"]


def _kick() -> list[Nota]:
    return [Nota(t, 0.25, 36, 110) for t in np.arange(0, 16, 1.0)] + [
        Nota(t, 0.25, 36, 90) for t in np.arange(0.75, 16, 2.0)
    ]


def _baixo() -> list[Nota]:
    return [
        Nota(t, 1.5, p, 80)
        for t, p in zip(range(0, 16, 2), [41, 41, 46, 46, 48, 48, 44, 44], strict=True)
    ]


def _pad() -> list[Nota]:
    acordes = synth.PROG_F_MENOR
    return [Nota(4.0 * k, 4.0, p, 60) for k, ac in enumerate(acordes) for p in ac]


@pytest.fixture
def manifesto(tmp_path: Path) -> Path:
    """Manifesto de 4 compassos com 3 partes de áudio e 3 MIDI (inclui papel sem uso: textura)."""
    pasta = tmp_path / "loop"
    audio_io.save(pasta / "rhodes.wav", synth.progression(synth.PROG_F_MENOR, BPM, 4))
    audio_io.save(pasta / "hats.wav", synth.drum_loop(BPM, 4, None))
    audio_io.save(pasta / "vox.wav", synth.melody([77, 80, 84, 80], BPM, 4, notas_por_tempo=2))
    write_tracks({"kick": _kick()}, BPM, pasta / "kick.mid")
    write_tracks({"bass": _baixo()}, BPM, pasta / "bass.mid")
    write_tracks({"pad": _pad()}, BPM, pasta / "pad.mid")
    m = Manifest.model_validate(
        {
            "bpm": BPM,
            "tom": "Fm",
            "loop_compassos": 4,
            "partes": [
                {
                    "nome": "sample_rhodes",
                    "tipo": "audio",
                    "papel": "fio_condutor",
                    "arquivo": "rhodes.wav",
                },
                {"nome": "kick", "tipo": "midi", "papel": "fundacao", "arquivo": "kick.mid"},
                {"nome": "bass", "tipo": "midi", "papel": "fundacao", "arquivo": "bass.mid"},
                {"nome": "hats", "tipo": "audio", "papel": "ritmo", "arquivo": "hats.wav"},
                {"nome": "vox_chop", "tipo": "audio", "papel": "fill", "arquivo": "vox.wav"},
                {"nome": "pad", "tipo": "midi", "papel": "textura", "arquivo": "pad.mid"},
            ],
        }
    )
    return m.dump(pasta / "manifest.yaml")


def _plano(caminho: Path, style: str = "rnb_classico"):  # type: ignore[no-untyped-def]
    m = Manifest.load(caminho)
    st = load_style(style)
    feats = {p.nome: part_features(p, caminho.parent, m.bpm, m.loop_compassos) for p in m.partes}
    return m, st, plan(m, st, feats)


# --- Styles ------------------------------------------------------------------------------------


def test_style_rnb_classico() -> None:
    st = load_style("rnb_classico")
    assert [s.tipo for s in st.secoes][:3] == ["intro", "verso", "hook"]
    assert st.total_compassos == 88


@pytest.mark.parametrize(
    "secao",
    [
        {"nome": "verso", "compassos": 6, "energia": 2, "papeis": ["fio_condutor"]},
        {
            "nome": "verso",
            "compassos": 8,
            "energia": 2,
            "papeis": ["fio_condutor", "fundacao", "ritmo", "fill"],
        },
        {"nome": "hook", "compassos": 8, "energia": 5, "papeis": ["fundacao"]},
    ],
)
def test_style_invalido(secao: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Style.model_validate({"nome": "x", "secoes": [secao]})


def test_style_inexistente() -> None:
    with pytest.raises(FileNotFoundError):
        load_style("nao_existe")


# --- Features ----------------------------------------------------------------------------------


def test_features_midi() -> None:
    denso = midi_features("kick", _kick(), 16)
    esparso = midi_features("bass", _baixo(), 16)
    assert denso.energia > esparso.energia
    assert midi_features("pad", _pad(), 16).registro == "medio"
    assert esparso.registro == "grave"


def test_features_audio() -> None:
    forte = audio_features("a", synth.drum_loop(BPM, 2, None), SR, BPM)
    fraco = audio_features("b", synth.chord(synth.C_MAIOR, 4 * 2 * 60 / BPM, amp=0.02), SR, BPM)
    assert forte.energia > fraco.energia
    assert audio_features("g", synth.chord([36, 40, 43], 4.0), SR, BPM).registro == "grave"


# --- Operadores --------------------------------------------------------------------------------


def test_operadores_midi() -> None:
    kick = _kick()
    esparso = ops.apply_midi("esparso", kick, 16, CO)
    assert {n.inicio % 4 for n in esparso} <= {0.0, 2.0} and esparso
    acorde = [Nota(0, 1, 60, 90), Nota(0, 1, 64, 90), Nota(0, 1, 67, 90), Nota(2, 1, 65, 90)]
    assert [n.pitch for n in ops.apply_midi("fundamentais", acorde, 4, CO)] == [60, 65]
    assert all(n.duracao <= 0.5 for n in ops.apply_midi("stabs", _pad(), 16, CO))
    assert all(n.pitch == 48 for n in ops.apply_midi("oitava_acima", [Nota(0, 1, 36, 90)], 4, CO))
    half = ops.apply_midi("half_time", kick, 16, CO)
    assert max(n.inicio for n in half) < 16 and len(half) < len(kick)
    baixo = ops.apply_midi("volume_baixo", kick, 16, CO)
    assert all(b.velocity < k.velocity for b, k in zip(baixo, kick, strict=True))
    with pytest.raises(ValueError):
        ops.apply_midi("corte", kick, 16, CO)


def test_transicoes_midi() -> None:
    secao = [Nota(float(t), 1.0, 60, 90) for t in range(16)]
    corte = ops.transition_midi("corte", secao, 16, CO)
    assert max(n.inicio + n.duracao for n in corte) <= 15
    stutter = ops.transition_midi("stutter", secao, 16, CO)
    assert [n.inicio for n in stutter if n.inicio >= 15] == [15.0, 15.25, 15.5, 15.75]
    rev = ops.transition_midi("reverse", [Nota(12.0, 1.0, 60, 90), Nota(14.0, 1.0, 62, 90)], 16, CO)
    assert [(n.inicio, n.pitch) for n in rev] == [(13.0, 62), (15.0, 60)]


def test_operadores_audio() -> None:
    loop = synth.drum_loop(BPM, 1, None)
    spt = 60 / BPM * SR
    for nome in ("inteiro", "volume_baixo", "filtro_grave", "half_time"):
        assert ops.apply_audio(nome, loop, SR, CO).shape == loop.shape
    beats = np.arange(4) * 60 / BPM
    filtrado = ops.apply_audio("filtro_grave", loop, SR, CO)
    assert np.median(analysis.centroide_por_tempo(filtrado, SR, beats)) < np.median(
        analysis.centroide_por_tempo(loop, SR, beats)
    )
    corte = ops.transition_audio("corte", loop, SR, spt, CO)
    assert np.all(corte[:, -int(spt) + 2 :] == 0)
    rev = ops.transition_audio("reverse", loop, SR, spt, CO)
    assert np.allclose(rev[:, 1000:-1000], loop[:, ::-1][:, 1000:-1000])
    with pytest.raises(ValueError):
        ops.apply_audio("esparso", loop, SR, CO)


def test_fatiar_midi() -> None:
    um_por_tempo = [Nota(float(t), 1.0, 60 + t, 90) for t in range(8)]
    fat = ops.apply_midi("fatiar", um_por_tempo, 8, CO)
    # padrão A B A D por compasso: o tempo 3 repete o tempo 1 do mesmo compasso
    assert [(n.inicio, n.pitch) for n in fat] == [
        (0.0, 60), (1.0, 61), (2.0, 60), (3.0, 63), (4.0, 64), (5.0, 65), (6.0, 64), (7.0, 67)
    ]  # fmt: skip
    longa = ops.apply_midi("fatiar", [Nota(0.0, 4.0, 60, 90)], 4, CO)
    assert [(n.inicio, n.duracao) for n in longa] == [(0.0, 1.0), (2.0, 1.0)]


def test_slice_order() -> None:
    assert ops.slice_order(8, [0, 1, 0, 3]) == [0, 1, 0, 3, 4, 5, 4, 7]
    assert ops.slice_order(2, [0, 1, 0, 3]) == [0, 1]
    assert ops.slice_order(4, [3, 2, 9, 0]) == [3, 2, 2, 0]  # 9 está fora: fatia original


def test_fatiar_audio() -> None:
    spt = 60 / BPM * SR
    n_t = int(round(spt))
    # cada tempo com um nível DC diferente: dá para ver qual fatia foi para onde
    loop = np.concatenate([np.full((2, n_t), 0.1 * (k + 1), np.float32) for k in range(4)], axis=1)
    fat = ops.apply_audio("fatiar", loop, SR, CO, spt)
    assert fat.shape == loop.shape
    meio = [float(fat[0, k * n_t + n_t // 2]) for k in range(4)]
    assert meio == pytest.approx([0.1, 0.2, 0.1, 0.4])
    with pytest.raises(ValueError):
        ops.apply_audio("fatiar", loop, SR, CO)


def test_secao_sobrescreve_operador() -> None:
    secao = {"nome": "hook", "compassos": 8, "energia": 5, "papeis": ["fio_condutor"]}
    st = Style.model_validate(
        {"nome": "x", "secoes": [{**secao, "operadores": {"fio_condutor": "oitava_acima"}}]}
    )
    assert st.secoes[0].operadores == {Role.FIO_CONDUTOR: "oitava_acima"}
    for ruim in ("corte", "nao_existe"):
        with pytest.raises(ValidationError):
            Style.model_validate(
                {"nome": "x", "secoes": [{**secao, "operadores": {"fio_condutor": ruim}}]}
            )


def test_audio_varia_alem_de_volume_e_filtro(manifesto: Path) -> None:
    """Partes de áudio recebem fatiar, half-time e oitava; não só mudo/volume/filtro."""
    m, st, plano = _plano(manifesto)
    assert validate(plano, st) == []
    por_secao = {s.nome: s.partes for s in plano.secoes}
    assert por_secao["verso_2"]["sample_rhodes"].operador == "fatiar"
    assert por_secao["ponte"]["sample_rhodes"].operador == "half_time"
    assert por_secao["verso_1"]["hats"].operador == "fatiar"  # esparso → fatiar no áudio
    assert por_secao["hook_4"]["vox_chop"].operador == "oitava_acima"
    usados = {
        op.operador
        for s in plano.secoes
        for p, op in s.partes.items()
        if plano.tipos[p].value == "audio"
    }
    assert {"fatiar", "half_time", "oitava_acima"} <= usados


# --- Planner -----------------------------------------------------------------------------------


def test_plano_respeita_a_formula(manifesto: Path) -> None:
    m, st, plano = _plano(manifesto)
    assert validate(plano, st) == []
    assert plano.total_compassos == 88
    assert plano.papeis["pad"] is Role.PAD  # textura → pad (equivalência)
    for s in plano.secoes:
        assert "sample_rhodes" in s.partes  # fio condutor em todas
        limite = 3 if s.tipo == "verso" else 4
        assert len(s.partes) <= limite
        assert any(op.transicao for op in s.partes.values())  # sinal no último compasso
    verso, hook = plano.secoes[1], plano.secoes[2]
    assert set(verso.partes) != set(hook.partes) or any(
        verso.partes[p].operador != hook.partes[p].operador for p in verso.partes
    )
    # verso → hook sobe de energia: pausa (corte) em todas as partes
    assert {op.transicao for op in verso.partes.values()} == {"corte"}
    # hook de energia alta escolhe a fundação mais enérgica (kick); a ponte (1) não tem fundação
    assert "kick" in hook.partes and "bass" not in hook.partes
    assert all(plano.papeis[p] is not Role.FUNDACAO for p in plano.secoes[5].partes)


def test_validate_acusa_violacoes(manifesto: Path) -> None:
    m, st, plano = _plano(manifesto)
    del plano.secoes[0].partes["sample_rhodes"]
    plano.secoes[1].partes = dict(plano.secoes[2].partes)
    erros = validate(plano, st)
    assert any("sem fio condutor" in e for e in erros)
    assert any("elementos" in e for e in erros)


# --- Render ------------------------------------------------------------------------------------


def test_render_arquivos(manifesto: Path, tmp_path: Path) -> None:
    m, st, plano = _plano(manifesto)
    destino = render(plano, m, manifesto.parent, tmp_path / "arranjo", validate(plano, st))
    midi = pretty_midi.PrettyMIDI(str(destino / "arranjo.mid"))
    assert sorted(i.name for i in midi.instruments) == ["bass", "kick", "pad"]
    assert [t.text for t in midi.text_events] == [s.nome for s in plano.secoes]
    compasso_s = 4 * 60 / BPM
    kick = next(i for i in midi.instruments if i.name == "kick")
    for s in plano.secoes:
        dentro = [
            n
            for n in kick.notes
            if s.inicio * compasso_s - 1e-3 <= n.start < s.fim * compasso_s - 1e-3
        ]
        assert bool(dentro) == ("kick" in s.partes), s.nome
    assert midi.get_end_time() <= 88 * compasso_s + 1e-3
    preview = audio_io.load(destino / "preview.wav")
    assert preview.shape[1] == int(round(88 * 4 * 60 / BPM * SR))
    assert sorted(p.name for p in (destino / "partes").iterdir()) == [
        "hats.wav",
        "sample_rhodes.wav",
        "vox_chop.wav",
    ]
    edicao = (destino / "edicao_audio.md").read_text(encoding="utf-8")
    assert "## sample_rhodes" in edicao and "mudo" in edicao and "compassos 1–8" in edicao
    plano_md = (destino / "plano.md").read_text(encoding="utf-8")
    assert "todas as regras atendidas" in plano_md and "hook_1" in plano_md
    dados = json.loads((destino / "plano.json").read_text(encoding="utf-8"))
    assert dados["total_compassos"] == 88 and len(dados["secoes"]) == 9


def test_cli_arranjar(manifesto: Path, tmp_path: Path) -> None:
    saida = tmp_path / "runs"
    r = CliRunner().invoke(app, ["arranjar", str(manifesto), "--saida", str(saida), "--no-preview"])
    assert r.exit_code == 0, r.output
    (run,) = list(saida.iterdir())
    arranjo = run / "arranjo"
    assert {p.name for p in arranjo.iterdir()} >= {"arranjo.mid", "edicao_audio.md", "plano.md"}
    assert not (arranjo / "preview.wav").exists()


def test_cli_style_inexistente(manifesto: Path, tmp_path: Path) -> None:
    r = CliRunner().invoke(
        app, ["arranjar", str(manifesto), "--style", "x", "--saida", str(tmp_path)]
    )
    assert r.exit_code == 1 and "não encontrado" in r.output


def test_chopper_para_arranjador(fontes: dict[str, object], tmp_path: Path) -> None:  # noqa: F811
    """Contrato central: o manifesto escrito pelo Chopper é a entrada do Arranjador."""
    variante = _run(fontes).variantes[0].pasta
    saida = tmp_path / "runs_arr"
    r = CliRunner().invoke(
        app, ["arranjar", str(variante / "manifest.yaml"), "--saida", str(saida)]
    )
    assert r.exit_code == 0, r.output
    (run,) = list(saida.iterdir())
    assert (run / "arranjo" / "preview.wav").exists()
    assert "todas as regras atendidas" in (run / "arranjo" / "plano.md").read_text("utf-8")
