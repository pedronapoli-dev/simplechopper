"""Geração de candidatos — M3.

- Frases de 1–2 compassos cortadas no downbeat (número inteiro de compassos; regra do
  the-good-bits: https://github.com/itsdarklikehell/the-good-bits).
- One-shots cortados em transientes (`librosa.onset`, via common/analysis.py).

Todo candidato é descrito no tempo ORIGINAL da fonte, sobre uma grade com um ponto por
tempo da âncora (`Grid`). Features por tempo são invariantes ao andamento (beat-synchronous
features, `librosa.util.sync`), então o termômetro avalia candidatos sem esticar áudio:
só os chops escolhidos passam pelo Rubber Band no render. A transposição é aplicada aos
features rodando o croma (classe de altura + semitons) e escalando o centroide por 2^(st/12).
A transposição é do candidato (`Phrase.semitons`), não da fonte: o pipeline oferece mais de
uma opção e o termômetro escolhe (a detecção de tom erra, sobretudo entre homônimos e relativos).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from simplechopper.chopper import thermometer as th
from simplechopper.common import analysis
from simplechopper.common.analysis import Analysis


@dataclass(frozen=True)
class Grid:
    """Um instante (s, tempo da fonte) por tempo da âncora, e os índices dos downbeats."""

    tempos: np.ndarray
    downbeats: np.ndarray  # índices em `tempos`
    fator: float  # 1, 2 (double-time) ou 0,5 (half-time)
    semitons: int
    duracao: float  # s, duração da fonte

    def time_at(self, idx: float) -> float:
        """Instante (s) de um índice fracionário da grade; extrapola após o último tempo."""
        t = self.tempos
        if len(t) == 0:
            raise ValueError("grade vazia")
        ultimo = len(t) - 1
        if idx <= ultimo:
            return float(np.interp(idx, np.arange(len(t)), t))
        passo = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        return float(t[-1] + (idx - ultimo) * passo)


def build_grid(
    analise: Analysis,
    bpm_alvo: float,
    semitons: int,
    fator: float,
    tempos_por_compasso: int = 4,
) -> Grid:
    """Grade da fonte na métrica da âncora.

    fator 2: cada tempo da fonte vale 2 tempos da âncora (insere os pontos médios);
    fator ½: 2 tempos da fonte valem 1 da âncora (fica com um a cada dois).
    Sem beats detectados (fonte curta): grade no BPM da âncora a partir de 0 s.
    """
    tpc = tempos_por_compasso
    beats = np.asarray(analise.beats, dtype=np.float64)
    if len(beats) < 2:
        tempos = np.arange(0.0, max(analise.duracao, 1e-9), 60.0 / bpm_alvo)
        return Grid(tempos, np.arange(0, len(tempos), tpc), 1.0, semitons, analise.duracao)

    downs = np.asarray(analise.downbeats, dtype=np.float64)
    j0 = int(np.abs(beats - downs[0]).argmin()) if len(downs) else 0
    if fator == 2.0:
        meios = (beats[:-1] + beats[1:]) / 2
        tempos = np.sort(np.concatenate([beats, meios]))
        fase = (2 * j0) % tpc
    elif fator == 0.5:
        tempos = beats[j0 % 2 :: 2]
        fase = (j0 // 2) % tpc
    else:
        tempos = beats
        fase = j0 % tpc
    return Grid(tempos, np.arange(fase, len(tempos), tpc), fator, semitons, analise.duracao)


@dataclass(frozen=True)
class Features:
    """Features por tempo de um material inteiro, na grade da fonte."""

    croma: np.ndarray
    centroide: np.ndarray
    rms: np.ndarray
    onsets: np.ndarray  # s


def material_features(audio: np.ndarray, sr: int, grid: Grid) -> Features:
    t = grid.tempos
    return Features(
        croma=analysis.chroma_por_tempo(audio, sr, t),
        centroide=analysis.centroide_por_tempo(audio, sr, t),
        rms=analysis.rms_por_tempo(audio, sr, t),
        onsets=analysis.onsets(audio, sr),
    )


@dataclass(frozen=True)
class Phrase:
    """Frase candidata: `n_compassos` a partir do downbeat no índice `inicio` da grade."""

    fonte: str
    material: str
    inicio: int
    n_compassos: int
    inicio_s: float
    fim_s: float
    semitons: int = 0
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def camada(self) -> str:
        return f"{self.fonte}_{self.material}"


def phrase_candidates(
    fonte: str,
    material: str,
    grid: Grid,
    feats: Features,
    cfg: dict[str, Any],
    tempos_por_compasso: int = 4,
) -> list[Phrase]:
    """Frases de `tamanhos_compassos` em cada downbeat, filtradas por atividade e ordenadas
    pela energia média (as `max_frases_por_material` mais fortes)."""
    rms_max = float(np.max(feats.rms)) if feats.rms.size else 0.0
    if rms_max <= 0:
        return []
    ativo = feats.rms >= float(cfg["rms_minimo_relativo"]) * rms_max
    frases: list[tuple[float, Phrase]] = []
    for n in cfg["tamanhos_compassos"]:
        nb = int(n) * tempos_por_compasso
        for i in grid.downbeats:
            i = int(i)
            if i + nb > len(grid.tempos):
                continue
            fim = grid.time_at(i + nb)
            if fim > grid.duracao + 1e-6:
                continue
            if ativo[i : i + nb].mean() < float(cfg["fracao_ativa_minima"]):
                continue
            ph = Phrase(fonte, material, i, int(n), float(grid.tempos[i]), fim)
            frases.append((float(feats.rms[i : i + nb].mean()), ph))
    frases.sort(key=lambda x: (-x[0], x[1].n_compassos, x[1].inicio))
    por_tamanho: dict[int, list[Phrase]] = {}
    for _, ph in frases:
        lista = por_tamanho.setdefault(ph.n_compassos, [])
        if len(lista) < int(cfg["max_frases_por_material"]):
            lista.append(ph)
    return [ph for n in sorted(por_tamanho) for ph in por_tamanho[n]]


def oneshot_candidates(
    fonte: str,
    material: str,
    grid: Grid,
    feats: Features,
    audio: np.ndarray,
    sr: int,
    cfg: dict[str, Any],
) -> list[tuple[float, float]]:
    """One-shots (início, fim) em s: de um ataque até o próximo, no máximo
    `oneshot_max_tempos` tempos; os `max_oneshots` de maior pico."""
    if len(grid.tempos) < 2:
        return []
    tempo_s = float(np.median(np.diff(grid.tempos)))
    max_dur = float(cfg["oneshot_max_tempos"]) * tempo_s
    ons = np.asarray(feats.onsets, dtype=np.float64)
    mono = analysis.to_mono(audio)
    cortes = []
    for k, t in enumerate(ons):
        fim = min(ons[k + 1] if k + 1 < len(ons) else grid.duracao, t + max_dur)
        if fim - t < tempo_s / 8:
            continue
        a, b = int(t * sr), int(fim * sr)
        cortes.append((float(np.max(np.abs(mono[a:b]))) if b > a else 0.0, float(t), float(fim)))
    cortes.sort(key=lambda c: -c[0])
    return [(t, f) for _, t, f in cortes[: int(cfg["max_oneshots"])]]


def phrase_layer(
    ph: Phrase,
    grid: Grid,
    feats: Features,
    analise: Analysis,
    loop_compassos: int,
    melodica: bool,
    passos_por_tempo: int,
    tempos_por_compasso: int = 4,
) -> th.Layer:
    """Layer do termômetro para a frase repetida até preencher o loop, já transposta."""
    nb = ph.n_compassos * tempos_por_compasso
    reps = loop_compassos // ph.n_compassos
    st = ph.semitons
    sl = slice(ph.inicio, ph.inicio + nb)
    croma = np.tile(np.roll(feats.croma[:, sl], st, axis=0), (1, reps))
    cent = np.tile(feats.centroide[sl] * 2 ** (st / 12), reps)
    rms = np.tile(feats.rms[sl], reps)
    ons = feats.onsets[(feats.onsets >= ph.inicio_s) & (feats.onsets < ph.fim_s)]
    idx = np.interp(ons, grid.tempos, np.arange(len(grid.tempos)))
    passos = {int(round((i - ph.inicio) * passos_por_tempo)) for i in idx}
    total = nb * passos_por_tempo
    ataques = frozenset(p + r * total for r in range(reps) for p in passos if 0 <= p < total)
    return th.Layer(
        nome=ph.camada,
        croma=croma,
        centroide=cent,
        rms=rms,
        ataques=ataques,
        tom=analise.tom,
        bpm=analise.bpm,
        semitons=st,
        melodica=melodica,
    )
