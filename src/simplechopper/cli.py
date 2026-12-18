"""CLI do simplechopper.

Comandos:
- doctor   : verifica dependências de sistema e Python
- chop     : fontes de áudio → 4 variantes de flip
- analisar : BPM, downbeats e tom de um arquivo (opcional: stems), com cache
- arranjar : manifesto → arranjo preliminar (M4)
- escolher : registra a variante escolhida (calibra o termômetro)
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from simplechopper import __version__
from simplechopper.common.manifest import Manifest

app = typer.Typer(
    help="Chopper + Arranjador: do sample à música.",
    no_args_is_help=True,
    add_completion=False,
)

BINARIOS = {"ffmpeg": "brew install ffmpeg", "rubberband": "brew install rubberband"}
MODULOS_BASE = ("numpy", "soundfile", "librosa", "pyrubberband", "pretty_midi", "pydantic", "yaml")
MODULOS_ML = {
    "torch": "torch",
    "demucs": "demucs",
    "beat_this": "beat-this",
    "essentia": "essentia",
}


def _ok(flag: bool) -> str:
    return "✓" if flag else "✗"


@app.command()
def doctor() -> None:
    """Verifica Python, binários de sistema e bibliotecas."""
    falhas = 0
    py_ok = sys.version_info[:2] == (3, 12)
    typer.echo(f"simplechopper {__version__}")
    typer.echo(f"{_ok(py_ok)} Python {sys.version.split()[0]} (esperado 3.12)")
    falhas += not py_ok

    typer.echo("\nBinários de sistema:")
    for nome, dica in BINARIOS.items():
        achou = shutil.which(nome) is not None
        falhas += not achou
        typer.echo(f"  {_ok(achou)} {nome}" + ("" if achou else f"  →  {dica}"))

    typer.echo("\nBibliotecas base:")
    for mod in MODULOS_BASE:
        achou = importlib.util.find_spec(mod) is not None
        falhas += not achou
        typer.echo(f"  {_ok(achou)} {mod}" + ("" if achou else "  →  uv sync"))

    typer.echo("\nModelos (extra 'ml', necessário a partir do M1):")
    for mod, pacote in MODULOS_ML.items():
        achou = importlib.util.find_spec(mod) is not None
        typer.echo(f"  {_ok(achou)} {pacote}" + ("" if achou else "  →  uv sync --extra ml"))

    if falhas:
        typer.echo(f"\n{falhas} item(ns) obrigatório(s) faltando.")
        raise typer.Exit(code=1)
    typer.echo("\nBase pronta.")


@app.command()
def analisar(
    arquivo: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    stems: Annotated[bool, typer.Option(help="Também separa os stems (Demucs).")] = False,
) -> None:
    """BPM, downbeats e tom de um arquivo. Resultados ficam em cache em .cache/."""
    from simplechopper.common.analysis import analyze_file

    a = analyze_file(arquivo)
    aviso = "  (baixa confiança)" if a.tom_baixa_confianca else ""
    typer.echo(f"{arquivo.name}: {a.duracao:.2f} s")
    typer.echo(f"  BPM        {a.bpm:.2f}")
    typer.echo(f"  Tom        {a.tom} (confiança {a.tom_confianca:.2f}){aviso}")
    typer.echo(f"  Beats      {len(a.beats)}")
    typer.echo(
        f"  Downbeats  {len(a.downbeats)}: " + ", ".join(f"{d:.2f}" for d in a.downbeats[:8])
    )
    if stems:
        from simplechopper.common.stems import DemucsSeparator

        for nome, caminho in DemucsSeparator().separate(arquivo).items():
            typer.echo(f"  stem {nome:<7} {caminho}")


def _pares(valores: list[str], opcao: str) -> dict[str, str]:
    saida = {}
    for v in valores:
        nome, sep, valor = v.partition("=")
        if not sep or not nome or not valor:
            raise typer.BadParameter("use NOME=VALOR (ex.: rhodes.wav=Fm)", param_hint=opcao)
        saida[nome] = valor
    return saida


@app.command()
def chop(
    fontes: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    ancora: Annotated[Path | None, typer.Option(help="Fonte que define tom e BPM.")] = None,
    compassos: Annotated[int, typer.Option(min=1, max=4, help="Tamanho do loop.")] = 2,
    tom: Annotated[str | None, typer.Option(help="Sobrescreve o tom detectado da âncora.")] = None,
    bpm: Annotated[float | None, typer.Option(help="Sobrescreve o BPM detectado.")] = None,
    fonte_tom: Annotated[
        list[str], typer.Option(help="Tom manual por fonte: NOME=Fm (repetível).")
    ] = [],  # noqa: B006
    fonte_bpm: Annotated[
        list[str], typer.Option(help="BPM manual por fonte: NOME=90 (repetível).")
    ] = [],  # noqa: B006
    seed: Annotated[int, typer.Option(help="Mesma seed → mesmas variantes.")] = 0,
    stems: Annotated[bool, typer.Option(help="Separar stems das outras fontes (Demucs).")] = True,
    saida: Annotated[Path, typer.Option(help="Pasta das execuções.")] = Path("runs"),
) -> None:
    """Fontes de áudio → 4 variantes de flip em runs/<timestamp>/."""
    from simplechopper.chopper.pipeline import Override, run
    from simplechopper.chopper.thermometer import parse_key

    toms, bpms = _pares(fonte_tom, "--fonte-tom"), _pares(fonte_bpm, "--fonte-bpm")
    try:
        for t in [*toms.values(), *([tom] if tom else [])]:
            parse_key(t)
        overrides = {
            n: Override(tom=toms.get(n), bpm=float(bpms[n]) if n in bpms else None)
            for n in {*toms, *bpms}
        }
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    separator = None
    if stems:
        from simplechopper.common.stems import DemucsSeparator

        separator = DemucsSeparator()
    try:
        r = run(
            fontes,
            saida=saida,
            ancora=ancora,
            compassos=compassos,
            overrides=overrides,
            override_ancora=Override(tom=tom, bpm=bpm) if (tom or bpm) else None,
            seed=seed,
            separator=separator,
        )
    except ValueError as e:
        typer.echo(f"Erro: {e}")
        raise typer.Exit(code=1) from e
    typer.echo(f"Âncora: {r.ancora} · {r.tom} · {r.bpm:.1f} BPM")
    for i, v in enumerate(r.variantes, start=1):
        typer.echo(f"  variante_{i}  {v.molde:<18} nota {v.termometro.nota:5.1f}")
    for a in r.avisos:
        typer.echo(f"  aviso: {a}")
    typer.echo(f"Saída: {r.pasta}  (resumo em {r.pasta / 'resumo.md'})")


@app.command()
def arranjar(
    manifest: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    style: Annotated[str, typer.Option(help="Nome do style em config/styles/.")] = "rnb_classico",
) -> None:
    """Manifesto → arranjo preliminar. (Implementação: M4; a validação já funciona.)"""
    try:
        m = Manifest.load(manifest)
    except ValidationError as e:
        typer.echo(f"Manifesto inválido:\n{e}")
        raise typer.Exit(code=1) from e
    typer.echo(f"Manifesto válido: {len(m.partes)} parte(s), {m.bpm} BPM, {m.tom}.")
    typer.echo(f"Planner com style '{style}' ainda não implementado (M4).")
    raise typer.Exit(code=2)


@app.command()
def escolher(
    run: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    variante: Annotated[int, typer.Argument(min=1, max=4)],
    nota: Annotated[str | None, typer.Option(help="Comentário livre sobre a escolha.")] = None,
) -> None:
    """Registra a variante escolhida em runs/choices.jsonl."""
    log = run.parent / "choices.jsonl"
    registro: dict[str, object] = {
        "quando": datetime.now().isoformat(timespec="seconds"),
        "run": run.name,
        "variante": variante,
        "nota": nota,
    }
    termometro = run / f"variante_{variante}" / "termometro.json"
    if termometro.exists():
        dados = json.loads(termometro.read_text(encoding="utf-8"))
        registro["termometro"] = {"nota": dados["nota"], "por_medida": dados["por_medida"]}
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    typer.echo(f"Escolha registrada em {log}.")


if __name__ == "__main__":
    app()
