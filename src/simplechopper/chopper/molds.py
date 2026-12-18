"""Moldes de flip — M3.

Grade de 16 passos por compasso, máx. 3 camadas. Quatro moldes, um por variante
(docs/contexto-arranjador.md, Pipeline passo 6):
- direto: frase da âncora em loop + resposta
- resequenciado: chops da âncora em A-A-B-A
- pergunta_resposta: âncora pergunta, outra fonte responde no fim da frase
- corte_final: stutter ou silêncio no último tempo

Funções puras e determinísticas dada a seed: entram frases escolhidas, sai um `Arranjo`
(chops descritos no tempo da fonte + eventos na grade). O áudio só é tocado no render.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simplechopper.chopper.candidates import Grid, Phrase

MOLDES = ("direto", "resequenciado", "pergunta_resposta", "corte_final")
PASSOS_POR_COMPASSO = 16
MAX_CAMADAS = 3


@dataclass(frozen=True)
class ChopSpec:
    """Trecho de uma fonte que vira um pad. `n_passos` é a duração final na grade."""

    camada: str
    fonte: str
    material: str
    inicio_s: float
    fim_s: float
    n_passos: int
    semitons: int
    tipo: str  # "frase" (começa no downbeat) | "fatia" | "oneshot"


@dataclass(frozen=True)
class Evento:
    chop: int  # índice em Arranjo.chops (= pad)
    inicio: int  # passo
    passos: int


@dataclass
class Arranjo:
    molde: str
    compassos: int
    passos_por_compasso: int
    chops: list[ChopSpec] = field(default_factory=list)
    eventos: list[Evento] = field(default_factory=list)

    @property
    def total_passos(self) -> int:
        return self.compassos * self.passos_por_compasso

    @property
    def camadas(self) -> list[str]:
        vistas: list[str] = []
        for c in self.chops:
            if c.camada not in vistas:
                vistas.append(c.camada)
        return vistas

    def add_chop(self, chop: ChopSpec) -> int:
        if chop in self.chops:
            return self.chops.index(chop)
        self.chops.append(chop)
        return len(self.chops) - 1

    def tocar(self, chop: int, inicio: int, passos: int) -> None:
        passos = min(passos, self.total_passos - inicio)
        if passos > 0:
            self.eventos.append(Evento(chop, inicio, passos))

    def truncar(self, a_partir: int, exceto: set[int] | None = None) -> None:
        """Corta tudo o que soa a partir do passo `a_partir` (menos os chops em `exceto`)."""
        novos = []
        for ev in self.eventos:
            if exceto and ev.chop in exceto:
                novos.append(ev)
            elif ev.inicio < a_partir:
                novos.append(Evento(ev.chop, ev.inicio, min(ev.passos, a_partir - ev.inicio)))
        self.eventos = novos


@dataclass(frozen=True)
class Escolha:
    """Frases escolhidas pelo termômetro para uma variante."""

    ancora: Phrase
    grids: dict[str, Grid]  # fonte → grade
    resposta: Phrase | None = None
    terceira: Phrase | None = None
    oneshot: tuple[str, str, float, float] | None = None  # (fonte, material, início, fim)


def _spec(
    ph: Phrase, grid: Grid, beat_ini: float, n_tempos: float, passos_por_tempo: int, tipo: str
) -> ChopSpec:
    ini = ph.inicio + beat_ini
    return ChopSpec(
        camada=ph.camada,
        fonte=ph.fonte,
        material=ph.material,
        inicio_s=grid.time_at(ini),
        fim_s=grid.time_at(ini + n_tempos),
        n_passos=int(round(n_tempos * passos_por_tempo)),
        semitons=ph.semitons,
        tipo=tipo,
    )


def phrase_chop(ph: Phrase, grid: Grid, ppc: int, tpc: int = 4) -> ChopSpec:
    """A frase inteira como um chop (começa no downbeat)."""
    return _spec(ph, grid, 0, ph.n_compassos * tpc, ppc // tpc, "frase")


def _loop_frase(arr: Arranjo, ph: Phrase, grid: Grid, tpc: int) -> int:
    chop = arr.add_chop(phrase_chop(ph, grid, arr.passos_por_compasso, tpc))
    passos = arr.chops[chop].n_passos
    for inicio in range(0, arr.total_passos, passos):
        arr.tocar(chop, inicio, passos)
    return chop


def direto(
    esc: Escolha, compassos: int, rng: np.random.Generator, ppc: int = 16, tpc: int = 4
) -> Arranjo:
    arr = Arranjo("direto", compassos, ppc)
    for ph in (esc.ancora, esc.resposta, esc.terceira):
        if ph is not None:
            _loop_frase(arr, ph, esc.grids[ph.fonte], tpc)
    return arr


def resequenciado(
    esc: Escolha, compassos: int, rng: np.random.Generator, ppc: int = 16, tpc: int = 4
) -> Arranjo:
    """A frase da âncora vira 4 fatias iguais; toca A-A-B-A com B sorteado entre as outras 3."""
    arr = Arranjo("resequenciado", compassos, ppc)
    ph, grid = esc.ancora, esc.grids[esc.ancora.fonte]
    n_tempos = ph.n_compassos * tpc / 4
    fatias = [_spec(ph, grid, k * n_tempos, n_tempos, ppc // tpc, "fatia") for k in range(4)]
    a = arr.add_chop(fatias[0])
    b = arr.add_chop(fatias[int(rng.integers(1, 4))])
    passos = fatias[0].n_passos
    padrao = [a, a, b, a]
    for k, inicio in enumerate(range(0, arr.total_passos, passos)):
        arr.tocar(padrao[k % 4], inicio, passos)
    for extra in (esc.resposta, esc.terceira):
        if extra is not None:
            _loop_frase(arr, extra, esc.grids[extra.fonte], tpc)
    return arr


def pergunta_resposta(
    esc: Escolha, compassos: int, rng: np.random.Generator, ppc: int = 16, tpc: int = 4
) -> Arranjo:
    """Âncora em loop, calada no último meio compasso; ali entra a resposta (meio compasso
    da frase de resposta, sorteado, ou um one-shot)."""
    arr = Arranjo("pergunta_resposta", compassos, ppc)
    _loop_frase(arr, esc.ancora, esc.grids[esc.ancora.fonte], tpc)
    meio = ppc // 2
    inicio_resposta = arr.total_passos - meio
    arr.truncar(inicio_resposta)
    if esc.resposta is not None:
        ph, grid = esc.resposta, esc.grids[esc.resposta.fonte]
        metades = ph.n_compassos * 2
        k = int(rng.integers(0, metades))
        chop = arr.add_chop(_spec(ph, grid, k * tpc / 2, tpc / 2, ppc // tpc, "fatia"))
        arr.tocar(chop, inicio_resposta, meio)
    elif esc.oneshot is not None:
        fonte, material, ini, fim = esc.oneshot
        grid = esc.grids[fonte]
        tempo_s = float(np.median(np.diff(grid.tempos))) if len(grid.tempos) > 1 else fim - ini
        n = max(1, min(meio, int(round((fim - ini) / tempo_s * (ppc // tpc)))))
        chop = arr.add_chop(
            ChopSpec(f"{fonte}_{material}", fonte, material, ini, fim, n, grid.semitons, "oneshot")
        )
        for inicio in range(inicio_resposta, arr.total_passos, n):
            arr.tocar(chop, inicio, n)
    return arr


def corte_final(
    esc: Escolha, compassos: int, rng: np.random.Generator, ppc: int = 16, tpc: int = 4
) -> Arranjo:
    """Como o direto, mas o último tempo vira stutter (semicolcheia da âncora ×4) ou silêncio."""
    arr = direto(esc, compassos, rng, ppc, tpc)
    arr.molde = "corte_final"
    passos_tempo = ppc // tpc
    ultimo = arr.total_passos - passos_tempo
    arr.truncar(ultimo)
    if rng.random() < 0.5:
        ph, grid = esc.ancora, esc.grids[esc.ancora.fonte]
        # semicolcheia que cai no último tempo do loop, dentro da frase da âncora
        beat = (ultimo // passos_tempo) % (ph.n_compassos * tpc)
        chop = arr.add_chop(_spec(ph, grid, beat, 1 / passos_tempo, passos_tempo, "fatia"))
        for inicio in range(ultimo, arr.total_passos):
            arr.tocar(chop, inicio, 1)
    return arr


FUNCOES = {
    "direto": direto,
    "resequenciado": resequenciado,
    "pergunta_resposta": pergunta_resposta,
    "corte_final": corte_final,
}


def build(
    molde: str,
    esc: Escolha,
    compassos: int,
    seed: int,
    ppc: int = PASSOS_POR_COMPASSO,
    tpc: int = 4,
) -> Arranjo:
    """Aplica um molde. Mesma seed → mesmo arranjo."""
    rng = np.random.default_rng([seed, MOLDES.index(molde)])
    arr = FUNCOES[molde](esc, compassos, rng, ppc, tpc)
    if len(arr.camadas) > MAX_CAMADAS:
        raise ValueError(f"molde {molde} gerou mais de {MAX_CAMADAS} camadas")
    return arr
