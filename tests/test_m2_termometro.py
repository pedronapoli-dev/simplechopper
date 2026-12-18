"""M2 — Termômetro: casos dourados por medida e nota combinada com detalhamento."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simplechopper.chopper import thermometer as th
from simplechopper.common.config import load_config
from tests.fixtures import synth

SR = synth.SR
CFG = load_config("termometro")
BPM = 90
N_TEMPOS = 8
BEATS = np.arange(N_TEMPOS) * 60 / BPM


def camada(nome: str, notas: list[int], segundos: float | None = None, **kw: object) -> th.Layer:
    dur = segundos if segundos is not None else N_TEMPOS * 60 / BPM
    audio = synth.chord(notas, dur)
    return th.build_layer(nome, audio, SR, BEATS, BPM, **kw)  # type: ignore[arg-type]


def camada_sintetica(
    nome: str, notas_por_tempo: list[set[int]], centroide: float = 500.0, **kw: object
) -> th.Layer:
    croma = np.zeros((12, len(notas_por_tempo)))
    for t, ns in enumerate(notas_por_tempo):
        for p in ns:
            croma[p, t] = 1.0
    rms = np.array([1.0 if ns else 0.0 for ns in notas_por_tempo])
    cent = np.full(len(notas_por_tempo), centroide)
    return th.Layer(nome=nome, croma=croma, centroide=cent, rms=rms, **kw)  # type: ignore[arg-type]


# --- Tom, transposição, andamento --------------------------------------------------------------


@pytest.mark.parametrize(
    "a,b,esperado",
    [
        ("Fm", "Fm", 1.0),
        ("Fm", "Ab", 0.8),
        ("C", "Am", 0.8),
        ("C", "G", 0.6),
        ("C", "F", 0.6),
        ("Fm", "Cm", 0.6),
        ("Fm", "Bbm", 0.6),
        ("C", "F#", 0.0),
        ("C", "Em", 0.0),
        ("Db", "C#", 1.0),
    ],
)
def test_key_score(a: str, b: str, esperado: float) -> None:
    assert th.key_score(a, b, CFG["tom"]) == esperado


def test_key_desconhecido_e_invalido() -> None:
    assert th.key_score(None, "C", CFG["tom"]) == CFG["tom"]["desconhecido"]
    with pytest.raises(ValueError):
        th.parse_key("H")


@pytest.mark.parametrize("st,esperado", [(0, 1.0), (2, 0.6), (-2, 0.6), (5, 0.0), (-7, 0.0)])
def test_transposition_score(st: int, esperado: float) -> None:
    assert th.transposition_score(st, CFG["transposicao"]) == pytest.approx(esperado)


def test_best_transposition() -> None:
    assert th.best_transposition("D", "C") == -2
    assert th.best_transposition("Bb", "C") == 2
    assert th.best_transposition("Am", "C") == 0  # relativo já é compatível
    assert th.best_transposition("Gm", "Fm") == -2


def test_andamento_half_double() -> None:
    cfg = CFG["andamento"]
    assert th.best_tempo_factor(90, 90, cfg) == (1.0, 0.0)
    fator, desvio = th.best_tempo_factor(82, 90, cfg)
    assert fator == 1.0 and th.tempo_score(desvio, cfg) == pytest.approx(
        1 - (1 - 82 / 90) / 0.2, abs=0.05
    )
    assert th.best_tempo_factor(45, 90, cfg) == (2.0, 0.0)
    assert th.best_tempo_factor(180, 90, cfg) == (0.5, 0.0)
    sem = {**cfg, "testar_half_double": False}
    _, d = th.best_tempo_factor(45, 90, sem)
    assert th.tempo_score(d, sem) == 0.0


# --- Harmonia ----------------------------------------------------------------------------------


def test_harmonia_mesmo_tom_vence_segunda_menor() -> None:
    """Caso dourado do CLAUDE.md (seção 7), com áudio sintético."""
    ancora = camada("rhodes", synth.C_MAIOR)
    consonante = camada("pad", [57, 60, 64])  # Am: sem 2ª menor nem trítono contra C
    dissonante = camada("pad", [49, 53, 56])  # C# maior: 2ª menor contra C
    bom, _ = th.harmony_score([ancora, consonante], CFG["harmonia"])
    ruim, explic = th.harmony_score([ancora, dissonante], CFG["harmonia"])
    assert bom == 1.0
    assert ruim < 0.2
    assert any("2ª menor entre rhodes e pad" in e for e in explic)


def test_harmonia_tensao_curta_nao_e_penalizada() -> None:
    c = {0, 4, 7}
    a = camada_sintetica("a", [c] * 8)
    b = camada_sintetica(
        "b", [{9}, {9}, {1}, {9}, {9}, {9}, {6}, {9}]
    )  # 1 tempo de 2ªm e de trítono
    s, explic = th.harmony_score([a, b], CFG["harmonia"])
    assert s == 1.0 and explic == []


def test_harmonia_conflito_sustentado_localizado() -> None:
    a = camada_sintetica("rhodes", [{0, 4, 7}] * 8)
    b = camada_sintetica("vocal", [{9}, {9}, {1}, {1}, {1}, {9}, {9}, {9}])
    s, explic = th.harmony_score([a, b], CFG["harmonia"])
    assert s == pytest.approx(1 - 3 / 8)
    assert explic == ["2ª menor entre rhodes e vocal, tempos 3–5"]


@pytest.mark.parametrize(
    "acorde,vocal",
    [
        ({0, 4, 7, 11}, {0}),  # Cmaj7, vocal na fundamental (2ª menor C–B dentro do acorde)
        ({7, 11, 2, 5}, {5}),  # G7, vocal na 7ª (trítono B–F dentro do acorde)
    ],
)
def test_harmonia_nota_do_acorde_nao_e_conflito(acorde: set[int], vocal: set[int]) -> None:
    a = camada_sintetica("rhodes", [acorde] * 8)
    b = camada_sintetica("vocal", [vocal] * 8)
    assert th.harmony_score([a, b], CFG["harmonia"]) == (1.0, [])
    sem_regra = {**CFG["harmonia"], "ignorar_notas_do_acorde": False}
    assert th.harmony_score([a, b], sem_regra)[0] == 0.0


def test_harmonia_nota_estranha_ao_acorde_segue_conflito() -> None:
    a = camada_sintetica("rhodes", [{0, 4, 7}] * 8)
    b = camada_sintetica("vocal", [{1}] * 8)  # C# sobre C maior
    s, explic = th.harmony_score([a, b], CFG["harmonia"])
    assert s == 0.0 and explic == ["2ª menor entre rhodes e vocal, tempos 1–8"]


def test_harmonia_acorde_vigente_vale_entre_respostas() -> None:
    """Âncora toca Cmaj7 no tempo 1 e silencia; o acorde continua valendo para as respostas."""
    a = camada_sintetica("rhodes", [{0, 4, 7, 11}] + [set()] * 7)
    b = camada_sintetica("vocal", [{0}] * 8)
    c = camada_sintetica("baixo", [{11}] * 8)  # B contra C: as duas são notas do Cmaj7
    d = camada_sintetica("flauta", [{1}] * 8)  # C# contra C: estranha ao acorde
    assert th.harmony_score([a, b, c], CFG["harmonia"])[0] == 1.0
    assert th.harmony_score([a, b, d], CFG["harmonia"])[0] < 1.0


def test_harmonia_ignora_silencio() -> None:
    a = camada_sintetica("a", [{0}] * 4 + [set()] * 4)
    b = camada_sintetica("b", [set()] * 4 + [{1}] * 4)  # 2ª menor, mas nunca soam juntos
    assert th.harmony_score([a, b], CFG["harmonia"])[0] == 1.0


# --- Melodia, ritmo e registro -----------------------------------------------------------------


def test_melodia_mesmo_registro_penaliza() -> None:
    ancora = camada_sintetica("rhodes", [{0, 4, 7}] * 8, centroide=500)
    perto = camada_sintetica("vocal", [{4}] * 8, centroide=550)
    longe = camada_sintetica("vocal", [{4}] * 8, centroide=2000)
    s_perto, explic = th.melody_score([ancora, perto], CFG["melodia"], CFG["harmonia"])
    s_longe, _ = th.melody_score([ancora, longe], CFG["melodia"], CFG["harmonia"])
    assert s_longe == 1.0 and s_perto < s_longe
    assert any("mesmo registro" in e for e in explic)


def test_melodia_bonifica_resposta_em_nota_do_acorde() -> None:
    pergunta = [{0, 4, 7}] * 4 + [set()] * 4  # âncora toca e para
    ancora = camada_sintetica("rhodes", pergunta)
    no_acorde = camada_sintetica("vocal", [set()] * 4 + [{7}] * 4, centroide=2000)
    fora = camada_sintetica("vocal", [set()] * 4 + [{2}] * 4, centroide=2000)
    s_in, _ = th.melody_score([ancora, no_acorde], CFG["melodia"], CFG["harmonia"])
    s_out, explic = th.melody_score([ancora, fora], CFG["melodia"], CFG["harmonia"])
    assert s_in == 1.0 and s_out == pytest.approx(1 - CFG["melodia"]["peso_bonus"])
    assert any("no acorde" in e for e in explic)
    meio = camada_sintetica("vocal", [set()] * 4 + [{7, 2}] * 4, centroide=2000)
    s_meio, _ = th.melody_score([ancora, meio], CFG["melodia"], CFG["harmonia"])
    assert s_out < s_meio < s_in


def test_ritmo_ataques_complementares_e_centroide() -> None:
    notas = [{0}] * 8
    a = camada_sintetica("kick", notas, centroide=200, ataques=frozenset(range(0, 32, 4)))
    junto = camada_sintetica("x", notas, centroide=2000, ataques=frozenset(range(0, 32, 4)))
    contra = camada_sintetica("x", notas, centroide=2000, ataques=frozenset(range(2, 32, 4)))
    colado = camada_sintetica("x", notas, centroide=250, ataques=frozenset(range(2, 32, 4)))
    cfg, ch = CFG["ritmo_registro"], CFG["harmonia"]
    s_junto, e_junto = th.rhythm_register_score([a, junto], cfg, ch)
    s_contra, _ = th.rhythm_register_score([a, contra], cfg, ch)
    s_colado, e_colado = th.rhythm_register_score([a, colado], cfg, ch)
    assert s_contra == 1.0 and s_junto < s_contra and s_colado < s_contra
    assert any("atacam juntos" in e for e in e_junto)
    assert any("centroides" in e for e in e_colado)


# --- Nota combinada ----------------------------------------------------------------------------


def test_nota_combinada_e_json(tmp_path: Path) -> None:
    ancora = camada("rhodes", synth.C_MAIOR, tom="C")
    boa = camada("pad", [69, 72, 76], tom="Am", bpm_original=BPM)
    ruim = camada("vocal", [61, 65, 68], tom="C#", bpm_original=70)
    r_boa = th.score([ancora, boa], "C", BPM)
    r_ruim = th.score([ancora, ruim], "C", BPM)
    assert 0 <= r_ruim.nota < r_boa.nota <= 100
    assert set(r_boa.por_medida) == set(th.MEDIDAS)
    assert any(e.startswith("harmonia ") and "2ª menor" in e for e in r_ruim.explicacoes)
    assert any(e.startswith("andamento ") for e in r_ruim.explicacoes)
    assert any(e.startswith("tom 0,00") for e in r_ruim.explicacoes)

    dados = json.loads(r_ruim.dump(tmp_path / "termometro.json").read_text(encoding="utf-8"))
    assert set(dados) == {"nota", "por_medida", "explicacoes", "detalhes"}
    assert dados["detalhes"]["harmonia"]


def test_so_ancora_nota_maxima() -> None:
    assert th.score([camada("rhodes", synth.C_MAIOR, tom="C")], "C", BPM).nota == 100.0


def test_grades_diferentes_sao_recusadas() -> None:
    a = camada_sintetica("a", [{0}] * 8)
    b = camada_sintetica("b", [{0}] * 4)
    with pytest.raises(ValueError):
        th.score([a, b], "C", BPM)
