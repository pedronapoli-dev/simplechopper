"""Operadores de variação — M4.

Áudio e MIDI: ligar/desligar, filtro/volume, fatiar e reordenar por tempo, transpor (oitava),
reverse, stutter, half-time.
Só MIDI: simplificar notas (fundamentais, stabs), mudar ritmo (esparso).
Toda variação deriva do loop; nunca material solto (docs/contexto-arranjador.md,
"Operadores" e regra 4 da fórmula).

Dois tipos:
- de seção: transformam o loop inteiro (`apply_midi` / `apply_audio`);
- de transição: atuam só no último compasso da seção (`transition_midi` / `transition_audio`).

Funções puras. Filtro: Butterworth passa-baixa (scipy.signal.butter + sosfiltfilt, fase zero).
Half-time e oitava em áudio: Rubber Band (common/transform.py).
Fatiar: re-sequenciamento de fatias na grade, como o slice-and-rearrange da MPC/Ableton
(Simpler "Slice"); o padrão por grupo de fatias vem de config/arranjador.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import signal

from simplechopper.common import transform
from simplechopper.common.midi import Nota


@dataclass(frozen=True)
class Operador:
    nome: str
    descricao: str
    midi: bool
    audio: bool
    transicao: bool = False


OPERADORES: dict[str, Operador] = {
    o.nome: o
    for o in (
        Operador("inteiro", "loop inteiro, sem mudança", True, True),
        Operador("volume_baixo", "volume reduzido", True, True),
        Operador("filtro_grave", "filtro passa-baixa (abafado)", True, True),
        Operador("fatiar", "fatiado por tempo e reordenado", True, True),
        Operador("esparso", "só os ataques nos tempos fortes", True, False),
        Operador("fundamentais", "só a nota mais grave de cada ataque", True, False),
        Operador("stabs", "notas curtas (stabs)", True, False),
        Operador("oitava_acima", "uma oitava acima", True, True),
        Operador("half_time", "half-time (metade do loop esticada ao dobro)", True, True),
        Operador("corte", "pausa no último tempo", True, True, transicao=True),
        Operador("stutter", "stutter: 1ª semicolcheia do último tempo ×4", True, True, True),
        Operador("reverse", "último compasso invertido", True, True, transicao=True),
    )
}


def check(nome: str) -> Operador:
    if nome not in OPERADORES:
        raise ValueError(f"operador desconhecido: {nome}")
    return OPERADORES[nome]


def slice_order(n_fatias: int, padrao: list[int]) -> list[int]:
    """Fatia de origem de cada fatia de destino: o padrão vale por grupo de len(padrao) fatias,
    com índices relativos ao início do grupo. Índice fora do loop mantém a fatia original."""
    g = len(padrao)
    ordem = []
    for d in range(n_fatias):
        origem = (d // g) * g + int(padrao[d % g])
        ordem.append(origem if 0 <= origem < n_fatias else d)
    return ordem


# --- MIDI ------------------------------------------------------------------------------------


def _agrupa(notas: list[Nota], tol: float) -> list[list[Nota]]:
    grupos: list[list[Nota]] = []
    for n in sorted(notas, key=lambda x: (x.inicio, x.pitch)):
        if grupos and abs(n.inicio - grupos[-1][0].inicio) <= tol:
            grupos[-1].append(n)
        else:
            grupos.append([n])
    return grupos


def apply_midi(nome: str, notas: list[Nota], loop_tempos: float, cfg: dict[str, Any]) -> list[Nota]:
    """Aplica um operador de seção às notas de um loop de `loop_tempos` tempos."""
    check(nome)
    tol = float(cfg["tolerancia_tempos"])
    if nome == "inteiro":
        return list(notas)
    if nome == "filtro_grave":
        # MIDI não tem filtro: o plano anota a automação; nas notas, a velocity cai
        fator = float(cfg["filtro_grave_velocity"])
        return [replace(n, velocity=max(1, int(round(n.velocity * fator)))) for n in notas]
    if nome == "volume_baixo":
        fator = 10 ** (float(cfg["volume_baixo_db"]) / 20)
        return [replace(n, velocity=max(1, int(round(n.velocity * fator)))) for n in notas]
    if nome == "esparso":
        fortes = [float(t) for t in cfg["esparso_tempos"]]
        return [n for n in notas if any(abs((n.inicio % 4) - t) <= tol for t in fortes)]
    if nome == "fundamentais":
        return [min(g, key=lambda n: n.pitch) for g in _agrupa(notas, tol)]
    if nome == "stabs":
        d = float(cfg["stabs_duracao_tempos"])
        return [replace(n, duracao=min(n.duracao, d)) for n in notas]
    if nome == "oitava_acima":
        return [replace(n, pitch=min(127, n.pitch + 12)) for n in notas]
    if nome == "half_time":
        return [
            replace(n, inicio=n.inicio * 2, duracao=n.duracao * 2)
            for n in notas
            if n.inicio * 2 < loop_tempos
        ]
    if nome == "fatiar":
        u = float(cfg["fatiar_unidade_tempos"])
        ordem = slice_order(int(round(loop_tempos / u)), [int(i) for i in cfg["fatiar_padrao"]])
        saida = []
        for d, o in enumerate(ordem):
            ini = o * u
            for n in notas:
                if ini - tol <= n.inicio < ini + u - tol:
                    novo = d * u + max(0.0, n.inicio - ini)
                    saida.append(
                        replace(n, inicio=novo, duracao=min(n.duracao, (d + 1) * u - novo))
                    )
        return sorted(saida, key=lambda n: (n.inicio, n.pitch))
    raise ValueError(f"{nome} é operador de transição")


def transition_midi(
    nome: str, notas: list[Nota], fim_secao: float, cfg: dict[str, Any]
) -> list[Nota]:
    """Aplica a transição ao último compasso (4 tempos) das notas de uma seção que termina
    em `fim_secao` (tempos)."""
    op = check(nome)
    if not op.transicao:
        raise ValueError(f"{nome} não é operador de transição")
    ultimo_tempo, ultimo_compasso = fim_secao - 1, fim_secao - 4
    if nome == "corte":
        return [
            replace(n, duracao=min(n.duracao, ultimo_tempo - n.inicio))
            for n in notas
            if n.inicio < ultimo_tempo
        ]
    if nome == "stutter":
        antes = [
            replace(n, duracao=min(n.duracao, ultimo_tempo - n.inicio))
            for n in notas
            if n.inicio < ultimo_tempo
        ]
        sem = [n for n in notas if ultimo_tempo <= n.inicio < ultimo_tempo + 0.25]
        reps = [
            replace(n, inicio=ultimo_tempo + k * 0.25, duracao=0.25) for k in range(4) for n in sem
        ]
        return antes + reps
    # reverse: espelha o último compasso
    fora = [n for n in notas if n.inicio < ultimo_compasso]
    dentro = [n for n in notas if n.inicio >= ultimo_compasso]
    espelho = [
        replace(
            n, inicio=max(ultimo_compasso, fim_secao - (n.inicio - ultimo_compasso) - n.duracao)
        )
        for n in dentro
    ]
    return fora + sorted(espelho, key=lambda n: n.inicio)


# --- Áudio -----------------------------------------------------------------------------------


def apply_audio(
    nome: str,
    audio: np.ndarray,
    sr: int,
    cfg: dict[str, Any],
    samples_por_tempo: float | None = None,
) -> np.ndarray:
    """Aplica um operador de seção a um loop de áudio (canais, n); a duração não muda.
    `samples_por_tempo` é obrigatório para `fatiar`."""
    op = check(nome)
    if not op.audio or op.transicao:
        raise ValueError(f"{nome} não se aplica a um loop de áudio")
    a = np.asarray(audio, dtype=np.float32)
    if nome == "inteiro":
        return a.copy()
    if nome == "volume_baixo":
        return a * np.float32(10 ** (float(cfg["volume_baixo_db"]) / 20))
    if nome == "filtro_grave":
        sos = signal.butter(
            int(cfg["filtro_ordem"]), float(cfg["filtro_grave_hz"]), "lowpass", fs=sr, output="sos"
        )
        return np.asarray(signal.sosfiltfilt(sos, a, axis=-1), dtype=np.float32)
    if nome == "oitava_acima":
        return transform.transpose(a, sr, 12)
    if nome == "fatiar":
        if not samples_por_tempo:
            raise ValueError("fatiar precisa de samples_por_tempo")
        tam = float(cfg["fatiar_unidade_tempos"]) * samples_por_tempo
        n = a.shape[-1]
        n_fatias = int(round(n / tam))
        ordem = slice_order(n_fatias, [int(i) for i in cfg["fatiar_padrao"]])
        out = np.zeros_like(a)
        fade_ms = float(cfg["fade_ms"])
        for d, o in enumerate(ordem):
            da, db = int(round(d * tam)), n if d == n_fatias - 1 else int(round((d + 1) * tam))
            oa = int(round(o * tam))
            pedaco = a[..., oa : min(n, oa + db - da)]
            if d != o:  # só as fatias movidas ganham fade (as demais seguem contínuas)
                pedaco = transform.fade(pedaco, sr, fade_ms)
            out[..., da : da + pedaco.shape[-1]] = pedaco
        return out
    # half_time: a primeira metade do loop esticada ao dobro
    metade = a[..., : a.shape[-1] // 2]
    return transform.stretch_to_length(metade, sr, a.shape[-1])


def transition_audio(
    nome: str, audio: np.ndarray, sr: int, samples_por_tempo: float, cfg: dict[str, Any]
) -> np.ndarray:
    """Aplica a transição ao último compasso de uma seção de áudio (canais, n)."""
    op = check(nome)
    if not op.transicao:
        raise ValueError(f"{nome} não é operador de transição")
    out = np.asarray(audio, dtype=np.float32).copy()
    n = out.shape[-1]
    ultimo = max(0, n - int(round(samples_por_tempo)))
    fade_ms = float(cfg["fade_ms"])
    if nome == "corte":
        out[..., ultimo:] = 0
        out[..., :ultimo] = transform.fade(out[..., :ultimo], sr, fade_ms) if ultimo else 0
        return out
    if nome == "stutter":
        semi = max(1, int(round(samples_por_tempo / 4)))
        pedaco = transform.fade(out[..., ultimo : ultimo + semi], sr, fade_ms)
        for k in range(4):
            a = ultimo + k * semi
            b = min(n, a + pedaco.shape[-1])
            out[..., a:b] = pedaco[..., : b - a]
        return out
    compasso = max(0, n - int(round(4 * samples_por_tempo)))
    out[..., compasso:] = transform.fade(out[..., compasso:][..., ::-1], sr, fade_ms)
    return out
