"""Pipeline do Chopper — M3.

âncora → stems → preparar (alinhar à âncora) → candidatos → termômetro → moldes → render
(docs/contexto-arranjador.md, Módulo 2, "Pipeline (6 passos)").
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from simplechopper.chopper import molds
from simplechopper.chopper import thermometer as th
from simplechopper.chopper.anchor import choose_anchor
from simplechopper.chopper.candidates import (
    Features,
    Grid,
    Phrase,
    build_grid,
    material_features,
    oneshot_candidates,
    phrase_candidates,
    phrase_layer,
)
from simplechopper.chopper.render import LayerMeta, VariantResult, render_variant
from simplechopper.common import analysis, audio_io
from simplechopper.common.analysis import Analysis
from simplechopper.common.config import load_config
from simplechopper.common.manifest import Role
from simplechopper.common.stems import Separator

Analyzer = Callable[[Path], Analysis]


@dataclass(frozen=True)
class Override:
    """Tom/BPM informados à mão para uma fonte (substituem a detecção)."""

    tom: str | None = None
    bpm: float | None = None


@dataclass
class RunResult:
    pasta: Path
    ancora: str
    tom: str
    bpm: float
    variantes: list[VariantResult] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)


def apply_override(a: Analysis, ov: Override, tpc: int = 4) -> Analysis:
    """Aplica tom/BPM manuais. Com BPM manual, os beats viram uma grade regular nesse BPM,
    ancorada no primeiro downbeat detectado (ou em 0 s)."""
    if ov.tom:
        th.parse_key(ov.tom)  # valida
        a = replace(a, tom=ov.tom, tom_confianca=1.0, tom_baixa_confianca=False)
    if ov.bpm:
        periodo = 60.0 / ov.bpm
        origem = a.downbeats[0] if a.downbeats else 0.0
        origem -= periodo * np.floor(origem / periodo)
        beats = np.arange(origem, a.duracao, periodo)
        k0 = int(round(((a.downbeats[0] if a.downbeats else 0.0) - origem) / periodo)) % tpc
        a = replace(a, bpm=ov.bpm, beats=beats.tolist(), downbeats=beats[k0::tpc].tolist())
    return a


def safe_analyze(path: Path, audio: np.ndarray, analyzer: Analyzer, sr: int) -> Analysis:
    """Analisa; fontes curtas demais para achar beats ficam sem grade (usam a da âncora)."""
    try:
        return analyzer(path)
    except ValueError:
        return Analysis(bpm=0.0, duracao=audio_io.duration_seconds(audio, sr))


def _unique_dir(base: Path) -> Path:
    pasta, k = base, 1
    while pasta.exists():
        k += 1
        pasta = base.with_name(f"{base.name}-{k}")
    return pasta


@dataclass
class _Fonte:
    nome: str
    caminho: Path
    analise: Analysis
    grid: Grid
    materiais: dict[str, np.ndarray]
    feats: dict[str, Features]


def run(
    fontes: Sequence[Path],
    saida: Path = Path("runs"),
    ancora: Path | None = None,
    compassos: int = 2,
    overrides: dict[str, Override] | None = None,
    override_ancora: Override | None = None,
    seed: int = 0,
    separator: Separator | None = None,
    analyzer: Analyzer = analysis.analyze_file,
    sr: int = audio_io.SAMPLE_RATE,
) -> RunResult:
    """Fontes de áudio → 4 variantes em `saida/<timestamp>/variante_N/`.

    `overrides` usa como chave o nome do arquivo (com ou sem extensão).
    `override_ancora` (--tom/--bpm da CLI) vale para a fonte que virar âncora.
    `separator=None` trabalha só com a mixagem de cada fonte (sem Demucs).
    """
    cfg = load_config("chopper")
    cfg_term = load_config("termometro")
    validos = [int(n) for n in cfg["loop"]["compassos_validos"]]
    if compassos not in validos:
        raise ValueError(f"o loop tem {validos} compassos, não {compassos}")
    tpc = int(cfg["loop"]["tempos_por_compasso"])
    ppc = int(cfg["loop"]["passos_por_compasso"])
    ppt = ppc // tpc
    papeis, melodicos = cfg["papeis"], set(cfg["melodicos"])
    overrides = overrides or {}
    caminhos = [Path(f) for f in fontes]
    if not caminhos:
        raise ValueError("nenhuma fonte")
    nomes = _nomes(caminhos)
    avisos: list[str] = []

    # 1. Análise + âncora
    audios = [audio_io.load(p, sr) for p in caminhos]
    analises = []
    for p, nome, audio in zip(caminhos, nomes, audios, strict=True):
        a = safe_analyze(p, audio, analyzer, sr)
        ov = overrides.get(p.name) or overrides.get(p.stem) or overrides.get(nome) or Override()
        a = apply_override(a, ov, tpc)
        if not a.beats:
            avisos.append(f"{nome}: curta demais para detectar beats; usa a grade da âncora")
        if a.tom_baixa_confianca:
            avisos.append(f"{nome}: tom {a.tom} com baixa confiança ({a.tom_confianca:.2f})")
        analises.append(a)
    explicita = None
    if ancora is not None:
        alvo = Path(ancora).resolve()
        idx = [i for i, p in enumerate(caminhos) if p.resolve() == alvo]
        if not idx:
            raise ValueError(f"âncora {ancora} não está entre as fontes")
        explicita = idx[0]
    ia = choose_anchor(analises, explicita)
    if override_ancora is not None:
        analises[ia] = apply_override(analises[ia], override_ancora, tpc)
    anc = analises[ia]
    if anc.tom is None:
        raise ValueError("tom da âncora desconhecido: informe --tom")
    if not anc.beats:
        raise ValueError("a âncora precisa ter beats detectáveis (ou informe --bpm)")
    tom_alvo, bpm_alvo = anc.tom, anc.bpm
    if abs(bpm_alvo - round(bpm_alvo)) <= float(cfg["arredondar_bpm_tolerancia"]):
        bpm_alvo = float(round(bpm_alvo))

    # 2–3. Stems e preparação (grade de cada fonte na métrica da âncora)
    fs: list[_Fonte] = []
    for i, (p, nome, audio, a) in enumerate(zip(caminhos, nomes, audios, analises, strict=True)):
        if i == ia:
            st, fator = 0, 1.0
        else:
            if not a.beats:
                a = replace(a, bpm=bpm_alvo)
            fator, _ = th.best_tempo_factor(a.bpm, bpm_alvo, cfg_term["andamento"])
            st = th.best_transposition(a.tom, tom_alvo, cfg_term) if a.tom else 0
        grid = build_grid(a, bpm_alvo, st, fator, tpc)
        materiais = {"mix": audio}
        if separator is not None and i != ia:
            stems = {k: audio_io.load(v, sr) for k, v in separator.separate(p).items()}
            materiais = stems or materiais
        feats = {m: material_features(x, sr, grid) for m, x in materiais.items()}
        fs.append(_Fonte(nome, p, a, grid, materiais, feats))

    # 4. Candidatos (só tamanhos que dividem o loop)
    cfg_cand = {
        **cfg["candidatos"],
        "tamanhos_compassos": [
            n for n in cfg["candidatos"]["tamanhos_compassos"] if compassos % int(n) == 0
        ]
        or [compassos],
    }
    fa = fs[ia]
    frases_anc = phrase_candidates(fa.nome, "mix", fa.grid, fa.feats["mix"], cfg_cand, tpc)
    if not frases_anc:
        raise ValueError("a âncora não tem frases utilizáveis (silenciosa ou curta demais)")
    outras = [
        replace(ph, semitons=st)
        for f in fs
        if f is not fa
        for st in sorted({0, f.grid.semitons})  # sem transpor e a transposição pelo tom
        for m in f.materiais
        for ph in phrase_candidates(f.nome, m, f.grid, f.feats[m], cfg_cand, tpc)
    ]
    por_nome = {f.nome: f for f in fs}
    layers: dict[Phrase, th.Layer] = {}

    def layer(ph: Phrase) -> th.Layer:
        if ph not in layers:
            f = por_nome[ph.fonte]
            layers[ph] = phrase_layer(
                ph,
                f.grid,
                f.feats[ph.material],
                f.analise,
                compassos,
                ph.material in melodicos,
                ppt,
                tpc,
            )
        return layers[ph]

    def nota(*phs: Phrase) -> float:
        return th.score([layer(p) for p in phs], tom_alvo, bpm_alvo, cfg_term).nota

    # 5. Seleção pelo termômetro
    pares = (
        sorted(
            ((nota(a, b), a, b) for a in frases_anc for b in outras),
            key=lambda x: (-x[0], x[1].inicio, x[2].camada, x[2].inicio),
        )
        if outras
        else [(100.0, a, None) for a in frases_anc]
    )
    if not outras and len(fs) > 1:
        avisos.append("nenhuma frase utilizável nas outras fontes: variantes só com a âncora")
    oneshot = _oneshot(fs, ia, cfg_cand, sr)

    # 6. Moldes + render
    todos = {(f.nome, m): x for f in fs for m, x in f.materiais.items()}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    pasta = _unique_dir(Path(saida) / stamp)
    resultado = RunResult(pasta, fa.nome, tom_alvo, bpm_alvo, avisos=avisos)
    usadas: list[Phrase] = []
    tol = float(cfg["selecao"]["tolerancia_terceira_camada"])
    for j, molde in enumerate(molds.MOLDES):
        par = next((p for p in pares if p[1] not in usadas), pares[j % len(pares)])
        usadas.append(par[1])
        _, pa, b = par
        terceira = None
        if b is not None and molde != "pergunta_resposta":
            base = par[0]
            extras = [(nota(pa, b, c), c) for c in outras if c.camada != b.camada]
            extras = [e for e in extras if e[0] >= base - tol]
            if extras:
                terceira = max(extras, key=lambda e: e[0])[1]
        esc = molds.Escolha(
            ancora=pa,
            grids={f.nome: f.grid for f in fs},
            resposta=b,
            terceira=terceira,
            oneshot=oneshot,
        )
        arr = molds.build(molde, esc, compassos, seed, ppc, tpc)
        metas = {}
        for cam in arr.camadas:
            fonte, material = _split_camada(cam, por_nome)
            f = por_nome[fonte]
            metas[cam] = LayerMeta(
                tom=f.analise.tom,
                bpm=f.analise.bpm or bpm_alvo,
                semitons=next(c.semitons for c in arr.chops if c.camada == cam),
                melodica=material in melodicos,
                papel=Role(papeis["ancora"] if f is fa else papeis[material]),
            )
        resultado.variantes.append(
            render_variant(
                arr,
                todos,
                metas,
                bpm_alvo,
                tom_alvo,
                pasta / f"variante_{j + 1}",
                cfg,
                sr,
                cfg_term,
            )
        )
    _write_summary(resultado)
    return resultado


def _nomes(caminhos: list[Path]) -> list[str]:
    """Nome curto e único por fonte (sem '_' para não confundir com o sufixo do material)."""
    nomes: list[str] = []
    for p in caminhos:
        base = "".join(ch if ch.isalnum() else "-" for ch in p.stem).strip("-").lower() or "fonte"
        nome, k = base, 1
        while nome in nomes:
            k += 1
            nome = f"{base}-{k}"
        nomes.append(nome)
    return nomes


def _split_camada(camada: str, por_nome: dict[str, Any]) -> tuple[str, str]:
    fonte, _, material = camada.rpartition("_")
    if fonte not in por_nome:
        raise KeyError(camada)
    return fonte, material


def _oneshot(
    fs: list[_Fonte], ia: int, cfg: dict[str, Any], sr: int
) -> tuple[str, str, float, float] | None:
    """Um one-shot de outra fonte (ou da âncora, se ela for a única), para pergunta e resposta
    quando não houver frase de resposta."""
    ordem = [f for i, f in enumerate(fs) if i != ia] + [fs[ia]]
    for f in ordem:
        for m in f.materiais:
            cortes = oneshot_candidates(f.nome, m, f.grid, f.feats[m], f.materiais[m], sr, cfg)
            if cortes:
                return f.nome, m, *cortes[0]
    return None


def _write_summary(r: RunResult) -> Path:
    linhas = [
        f"# Run {r.pasta.name}",
        "",
        f"Âncora: **{r.ancora}** · {r.tom} · {r.bpm:.1f} BPM",
        "",
        "| Variante | Molde | Nota | Camadas |",
        "|---|---|---|---|",
    ]
    for i, v in enumerate(r.variantes, start=1):
        camadas = (v.pasta / "manifest.yaml").read_text(encoding="utf-8").count("- nome:")
        linhas.append(f"| {i} | {v.molde} | {v.termometro.nota:.0f} | {camadas} |")
    linhas.append("")
    for i, v in enumerate(r.variantes, start=1):
        linhas.append(f"## Variante {i} — {v.molde}")
        linhas += [f"- {e}" for e in v.termometro.explicacoes] or ["- sem penalidades"]
        linhas.append("")
    if r.avisos:
        linhas += ["## Avisos", *[f"- {a}" for a in r.avisos], ""]
    linhas.append(f"Para registrar a escolha: `simplechopper escolher {r.pasta} <N>`")
    caminho = r.pasta / "resumo.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return caminho
