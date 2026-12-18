"""Render do arranjo — M4.

runs/<timestamp>/arranjo/{arranjo.mid, edicao_audio.md, plano.md, plano.json,
partes/*.wav, preview.wav}

- arranjo.mid: uma trilha por parte MIDI (loop repetido por seção, com operador e transição)
  e marcadores de texto nas seções.
- edicao_audio.md: lista de edição das partes de áudio (compassos, operador, automação,
  transição) para montar no Ableton.
- partes/*.wav e preview.wav: as partes de áudio já arranjadas, para ouvir antes de montar
  (as partes MIDI não entram no preview: não há sintetizador aqui).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from simplechopper.arranjador import operators as ops
from simplechopper.arranjador.planner import Plano
from simplechopper.common import audio_io
from simplechopper.common.config import load_config
from simplechopper.common.manifest import Manifest, PartType
from simplechopper.common.midi import Nota, read_part, write_tracks

TEMPOS_POR_COMPASSO = 4


def _loop_midi(notas: list[Nota], loop_tempos: float) -> list[Nota]:
    return [n for n in notas if n.inicio < loop_tempos]


def midi_part_notes(plano: Plano, parte: str, notas: list[Nota], cfg: dict[str, Any]) -> list[Nota]:
    """Notas da parte no arranjo inteiro (tempos absolutos)."""
    loop_t = plano.loop_compassos * TEMPOS_POR_COMPASSO
    base = _loop_midi(notas, loop_t)
    saida: list[Nota] = []
    for s in plano.secoes:
        op = s.partes.get(parte)
        if op is None:
            continue
        variado = ops.apply_midi(op.operador, base, loop_t, cfg)
        ini_t, fim_t = s.inicio * TEMPOS_POR_COMPASSO, s.fim * TEMPOS_POR_COMPASSO
        secao = [
            Nota(ini_t + k * loop_t + n.inicio, n.duracao, n.pitch, n.velocity)
            for k in range(int(np.ceil((fim_t - ini_t) / loop_t)))
            for n in variado
            if ini_t + k * loop_t + n.inicio < fim_t
        ]
        secao = [
            Nota(n.inicio, min(n.duracao, fim_t - n.inicio), n.pitch, n.velocity) for n in secao
        ]
        if op.transicao:
            secao = ops.transition_midi(op.transicao, secao, fim_t, cfg)
        saida += secao
    return saida


def audio_part(
    plano: Plano, parte: str, loop: np.ndarray, sr: int, cfg: dict[str, Any]
) -> np.ndarray:
    """A parte de áudio arranjada (canais, n), com duração exata do arranjo."""
    spt = 60.0 / plano.bpm * sr  # amostras por tempo
    n_loop = int(round(plano.loop_compassos * TEMPOS_POR_COMPASSO * spt))
    loop = _fix(loop, n_loop)
    total = int(round(plano.total_compassos * TEMPOS_POR_COMPASSO * spt))
    out = np.zeros((2, total), np.float32)
    cache: dict[str, np.ndarray] = {}
    for s in plano.secoes:
        op = s.partes.get(parte)
        if op is None:
            continue
        if op.operador not in cache:
            cache[op.operador] = ops.apply_audio(op.operador, loop, sr, cfg, spt)
        variado = cache[op.operador]
        a = int(round(s.inicio * TEMPOS_POR_COMPASSO * spt))
        b = int(round(s.fim * TEMPOS_POR_COMPASSO * spt))
        reps = int(np.ceil((b - a) / n_loop))
        secao = np.tile(variado, (1, reps))[:, : b - a]
        if op.transicao:
            secao = ops.transition_audio(op.transicao, secao, sr, spt, cfg)
        out[:, a:b] = secao
    return out


def _fix(audio: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.shape[-1] >= n:
        return a[..., :n]
    return np.pad(a, ((0, 0), (0, n - a.shape[-1])))


def _compassos(ini: int, fim: int) -> str:
    return f"{ini + 1}–{fim}"


def write_plan_md(plano: Plano, avisos: list[str], caminho: Path) -> Path:
    partes = list(plano.papeis)
    minutos = plano.total_compassos * TEMPOS_POR_COMPASSO / plano.bpm
    linhas = [
        f"# Plano de arranjo — style `{plano.style}`",
        "",
        f"{plano.bpm:g} BPM · {plano.tom} · loop de {plano.loop_compassos} compasso(s) · "
        f"{plano.total_compassos} compassos (~{minutos:.1f} min)",
        "",
        "## Partes",
        "",
        "| Parte | Tipo | Papel | Energia | Registro |",
        "|---|---|---|---|---|",
    ]
    for p in partes:
        f = plano.features[p]
        est = " (estimada)" if f.estimado else ""
        linhas.append(
            f"| {p} | {plano.tipos[p].value} | {plano.papeis[p].value} | "
            f"{f.energia:.2f}{est} | {f.registro} |"
        )
    linhas += ["", "## Seções × partes × operador", ""]
    linhas.append("| Seção | Compassos | Energia | " + " | ".join(partes) + " |")
    linhas.append("|---|---|---|" + "---|" * len(partes))
    for s in plano.secoes:
        celulas = []
        for p in partes:
            op = s.partes.get(p)
            celulas.append(
                "—" if op is None else op.operador + (f" → {op.transicao}" if op.transicao else "")
            )
        linhas.append(
            f"| {s.nome} | {_compassos(s.inicio, s.fim)} | {'▮' * s.energia} | "
            + " | ".join(celulas)
            + " |"
        )
    linhas += ["", "`a → b`: operador da seção → sinal de transição no último compasso.", ""]
    linhas += ["## Operadores", ""]
    usados = sorted(
        {
            o
            for s in plano.secoes
            for op in s.partes.values()
            for o in (op.operador, op.transicao)
            if o
        }
    )
    linhas += [f"- **{o}**: {ops.OPERADORES[o].descricao}" for o in usados]
    linhas += ["", "## Checagem da fórmula", ""]
    linhas += [f"- ⚠ {a}" for a in avisos] or ["- ✓ todas as regras atendidas"]
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return caminho


def write_edit_list(plano: Plano, caminho: Path, cfg: dict[str, Any]) -> Path:
    linhas = [
        "# Lista de edição — partes de áudio",
        "",
        f"{plano.bpm:g} BPM · loop de {plano.loop_compassos} compasso(s). Compassos contados a "
        "partir de 1. Os WAVs já arranjados estão em `partes/` (referência ou para arrastar).",
        "",
    ]
    audio = [p for p in plano.papeis if plano.tipos[p] is PartType.AUDIO]
    if not audio:
        linhas.append("Nenhuma parte de áudio no manifesto.")
    for p in audio:
        linhas += [f"## {p} ({plano.papeis[p].value})", ""]
        for s in plano.secoes:
            op = s.partes.get(p)
            if op is None:
                linhas.append(f"- compassos {_compassos(s.inicio, s.fim)} ({s.nome}): **mudo**")
                continue
            reps = s.compassos / plano.loop_compassos
            det = ops.OPERADORES[op.operador].descricao
            extra = ""
            if op.operador == "volume_baixo":
                extra = f" ({cfg['volume_baixo_db']:+g} dB)"
            elif op.operador == "filtro_grave":
                extra = f" (passa-baixa em {cfg['filtro_grave_hz']:g} Hz, automação de filtro)"
            elif op.operador == "fatiar":
                letras = "".join(chr(65 + int(i)) for i in cfg["fatiar_padrao"])
                extra = (
                    f" (fatias de {cfg['fatiar_unidade_tempos']:g} tempo(s) na ordem {letras}"
                    f" a cada {len(cfg['fatiar_padrao'])})"
                )
            linha = (
                f"- compassos {_compassos(s.inicio, s.fim)} ({s.nome}): loop ×{reps:g}, "
                f"{det}{extra}"
            )
            if op.transicao:
                linha += f"; compasso {s.fim}: {ops.OPERADORES[op.transicao].descricao}"
            linhas.append(linha)
        linhas.append("")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return caminho


def render(
    plano: Plano,
    manifesto: Manifest,
    base: Path,
    destino: Path,
    avisos: list[str],
    preview: bool = True,
    cfg: dict[str, Any] | None = None,
    sr: int = audio_io.SAMPLE_RATE,
) -> Path:
    """Escreve os arquivos do arranjo em `destino` (relativos de `manifesto` a partir de `base`)."""
    c = cfg or load_config("arranjador")
    co = c["operadores"]
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=False)

    trilhas: dict[str, list[Nota]] = {}
    audios: dict[str, np.ndarray] = {}
    for parte in manifesto.partes:
        arquivo = base / parte.arquivo if parte.arquivo else None
        existe = arquivo is not None and arquivo.exists()
        if parte.tipo is PartType.MIDI:
            notas = read_part(arquivo)[0] if existe and arquivo else []
            trilhas[parte.nome] = midi_part_notes(plano, parte.nome, notas, co)
        elif existe and arquivo and preview:
            audios[parte.nome] = audio_part(plano, parte.nome, audio_io.load(arquivo, sr), sr, co)

    marcadores = [(float(s.inicio * TEMPOS_POR_COMPASSO), s.nome) for s in plano.secoes]
    write_tracks(trilhas, plano.bpm, destino / "arranjo.mid", marcadores)
    write_edit_list(plano, destino / "edicao_audio.md", co)
    write_plan_md(plano, avisos, destino / "plano.md")
    (destino / "plano.json").write_text(
        json.dumps(
            {
                "style": plano.style,
                "bpm": plano.bpm,
                "tom": plano.tom,
                "loop_compassos": plano.loop_compassos,
                "total_compassos": plano.total_compassos,
                "partes": {
                    p: {
                        "tipo": plano.tipos[p].value,
                        "papel": plano.papeis[p].value,
                        **asdict(plano.features[p]),
                    }
                    for p in plano.papeis
                },
                "secoes": [
                    {
                        "nome": s.nome,
                        "tipo": s.tipo,
                        "inicio": s.inicio,
                        "compassos": s.compassos,
                        "energia": s.energia,
                        "partes": {p: asdict(op) for p, op in s.partes.items()},
                    }
                    for s in plano.secoes
                ],
                "avisos": avisos,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if audios:
        mix = sum(audios.values(), np.zeros_like(next(iter(audios.values()))))
        pico = float(np.max(np.abs(mix)))
        ganho = min(1.0, float(c["render"]["pico_maximo"]) / pico) if pico > 0 else 1.0
        for nome, a in audios.items():
            audio_io.save(destino / "partes" / f"{nome}.wav", a, sr)
        audio_io.save(destino / "preview.wav", mix * ganho, sr)
    return destino
