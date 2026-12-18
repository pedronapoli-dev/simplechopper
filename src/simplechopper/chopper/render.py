"""Render das variantes — M3.

runs/<timestamp>/variante_N/{loop.wav, camadas/*.wav, chops/*.wav, pads.mid, arranjo.json,
termometro.json, manifest.yaml}

Cada chop é cortado da fonte original, esticado para um número inteiro de passos
(Rubber Band) e transposto. O loop tem duração exata em amostras; as camadas saem
separadas para o Arranjador (o manifesto aponta para elas).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simplechopper.chopper import thermometer as th
from simplechopper.chopper.molds import Arranjo
from simplechopper.common import audio_io, transform
from simplechopper.common.manifest import Manifest, Part, PartType, Role
from simplechopper.common.midi import write_pad_map


@dataclass(frozen=True)
class LayerMeta:
    """Metadados de uma camada para o termômetro e o manifesto."""

    tom: str | None
    bpm: float | None
    semitons: int
    melodica: bool
    papel: Role


@dataclass(frozen=True)
class VariantResult:
    pasta: Path
    molde: str
    termometro: th.ThermometerResult


def loop_samples(compassos: int, bpm: float, sr: int, tpc: int = 4) -> int:
    return int(round(compassos * tpc * 60.0 / bpm * sr))


def render_chop(
    src: np.ndarray,
    sr: int,
    inicio_s: float,
    fim_s: float,
    n_amostras: int,
    semitons: int,
    fade_ms: float,
) -> np.ndarray:
    a = max(0, int(round(inicio_s * sr)))
    b = min(src.shape[-1], int(round(fim_s * sr)))
    seg = src[:, a:b] if b > a else np.zeros((src.shape[0], 1), np.float32)
    out = transform.stretch_to_length(seg, sr, n_amostras)
    out = transform.transpose(out, sr, semitons)
    return transform.fade(out, sr, fade_ms)


def render_variant(
    arr: Arranjo,
    materiais: dict[tuple[str, str], np.ndarray],
    metas: dict[str, LayerMeta],
    bpm: float,
    tom: str,
    destino: Path,
    cfg: dict[str, Any],
    sr: int = audio_io.SAMPLE_RATE,
    cfg_term: dict[str, Any] | None = None,
) -> VariantResult:
    tpc = int(cfg["loop"]["tempos_por_compasso"])
    ppt = arr.passos_por_compasso // tpc
    passo = 60.0 / bpm / ppt * sr  # amostras por passo (fracionário)
    n_loop = loop_samples(arr.compassos, bpm, sr, tpc)
    fade_ms = float(cfg["render"]["fade_ms"])

    chops = [
        render_chop(
            materiais[(c.fonte, c.material)],
            sr,
            c.inicio_s,
            c.fim_s,
            int(round(c.n_passos * passo)),
            c.semitons,
            fade_ms,
        )
        for c in arr.chops
    ]
    camadas = {nome: np.zeros((2, n_loop), np.float32) for nome in arr.camadas}
    for ev in arr.eventos:
        chop = chops[ev.chop]
        a = int(round(ev.inicio * passo))
        n = min(int(round(ev.passos * passo)), chop.shape[-1], n_loop - a)
        if n <= 0:
            continue
        trecho = chop[:, :n] if n == chop.shape[-1] else transform.fade(chop[:, :n], sr, fade_ms)
        camadas[arr.chops[ev.chop].camada][:, a : a + n] += trecho

    loop = sum(camadas.values(), np.zeros((2, n_loop), np.float32))
    pico = float(np.max(np.abs(loop))) if loop.size else 0.0
    ganho = min(1.0, float(cfg["render"]["pico_maximo"]) / pico) if pico > 0 else 1.0

    destino = Path(destino)
    audio_io.save(destino / "loop.wav", loop * ganho, sr)
    for nome, audio in camadas.items():
        audio_io.save(destino / "camadas" / f"{nome}.wav", audio * ganho, sr)
    for i, (spec, audio) in enumerate(zip(arr.chops, chops, strict=True), start=1):
        audio_io.save(destino / "chops" / f"{i:02d}_{spec.camada}.wav", audio * ganho, sr)
    write_pad_map(
        ((ev.chop, ev.inicio, ev.passos) for ev in arr.eventos), bpm, ppt, destino / "pads.mid"
    )
    (destino / "arranjo.json").write_text(
        json.dumps(
            {
                "molde": arr.molde,
                "compassos": arr.compassos,
                "passos_por_compasso": arr.passos_por_compasso,
                "bpm": bpm,
                "tom": tom,
                "chops": [asdict(c) for c in arr.chops],
                "eventos": [asdict(e) for e in arr.eventos],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    beats = np.arange(arr.compassos * tpc) * 60.0 / bpm
    layers = [
        th.build_layer(
            nome,
            camadas[nome],
            sr,
            beats,
            bpm,
            tom=metas[nome].tom,
            bpm_original=metas[nome].bpm,
            semitons=metas[nome].semitons,
            melodica=metas[nome].melodica,
            cfg=cfg_term,
        )
        for nome in arr.camadas
    ]
    resultado = th.score(layers, tom, bpm, cfg_term)
    resultado.dump(destino / "termometro.json")

    Manifest(
        bpm=bpm,
        tom=tom,
        loop_compassos=arr.compassos,
        partes=[
            Part(
                nome=nome,
                tipo=PartType.AUDIO,
                papel=metas[nome].papel,
                arquivo=Path("camadas") / f"{nome}.wav",
            )
            for nome in arr.camadas
        ],
    ).dump(destino / "manifest.yaml")
    return VariantResult(destino, arr.molde, resultado)
