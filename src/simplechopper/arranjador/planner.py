"""Planner — M4.

Aplica um Style às partes do manifesto respeitando a fórmula
(docs/contexto-arranjador.md, "A fórmula"):
1. seções de 4/8/12/16 compassos; verso e hook claramente diferentes;
2. máx. 3 elementos no verso e 4 no hook;
3. fio condutor em todas as seções;
4. toda seção derivada do loop por um operador (nunca material solto);
5. último compasso de cada seção = sinal de transição;
6. curva de energia do style (1–5) decide o operador de cada papel.

Arranjo = sequência de (duração, transformação do loop, elementos ativos), como o
`arrange([8, intro], [16, verso], ...)` do Strudel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from simplechopper.arranjador.features import PartFeatures
from simplechopper.arranjador.operators import check
from simplechopper.arranjador.styles import Style
from simplechopper.common.config import load_config
from simplechopper.common.manifest import Manifest, Part, PartType, Role


@dataclass(frozen=True)
class Operacao:
    """O que uma parte faz numa seção."""

    operador: str
    transicao: str | None = None


@dataclass
class SecaoPlano:
    nome: str
    tipo: str
    inicio: int  # compasso (0-based)
    compassos: int
    energia: int
    partes: dict[str, Operacao] = field(default_factory=dict)

    @property
    def fim(self) -> int:
        return self.inicio + self.compassos


@dataclass
class Plano:
    style: str
    bpm: float
    tom: str
    loop_compassos: int
    secoes: list[SecaoPlano]
    features: dict[str, PartFeatures]
    papeis: dict[str, Role]
    tipos: dict[str, PartType]

    @property
    def total_compassos(self) -> int:
        return sum(s.compassos for s in self.secoes)


def _papel_efetivo(papel: Role, usados: set[Role], cfg: dict[str, Any]) -> Role:
    if papel in usados:
        return papel
    eq = cfg["equivalencias"].get(papel.value)
    return Role(eq) if eq else papel


def _operador(
    papel: Role,
    energia: int,
    tipo: PartType,
    cfg: dict[str, Any],
    da_secao: dict[Role, str] | None = None,
) -> str:
    """Operador da seção do style, se houver; senão o da tabela de energia. Operador só-MIDI
    numa parte de áudio vira o `fallback_audio`."""
    tabela = cfg["operadores_por_energia"][energia]
    nome = (da_secao or {}).get(papel) or str(tabela.get(papel.value, tabela["_"]))
    if tipo is PartType.AUDIO and not check(nome).audio:
        nome = str(cfg["fallback_audio"][nome])
    return nome


def plan(
    manifesto: Manifest,
    style: Style,
    features: dict[str, PartFeatures],
    cfg: dict[str, Any] | None = None,
) -> Plano:
    c = cfg or load_config("arranjador")
    usados = {p for s in style.secoes for p in s.papeis}
    papeis = {p.nome: _papel_efetivo(p.papel, usados, c) for p in manifesto.partes}
    tipos = {p.nome: p.tipo for p in manifesto.partes}
    secoes: list[SecaoPlano] = []
    inicio = 0
    for s in style.secoes:
        alvo = s.energia / 5
        escolhidas: list[Part] = []
        for papel in s.papeis:  # ordem do style = prioridade (fio condutor primeiro)
            candidatas = [p for p in manifesto.partes if papeis[p.nome] is papel]
            candidatas.sort(key=lambda p: (abs(features[p.nome].energia - alvo), p.nome))
            if papel is Role.FIO_CONDUTOR:
                escolhidas += candidatas  # o fio condutor nunca sai
            elif candidatas:
                escolhidas.append(candidatas[0])
        fios = [p for p in escolhidas if papeis[p.nome] is Role.FIO_CONDUTOR]
        resto = [p for p in escolhidas if papeis[p.nome] is not Role.FIO_CONDUTOR]
        limite = max(s.max_elementos(style.regras), len(fios))
        if s.energia >= int(c["preencher_a_partir_da_energia"]):
            # seção no topo da curva: as partes que sobraram completam até o máximo
            sobras = [p for p in manifesto.partes if p not in escolhidas]
            sobras.sort(key=lambda p: (-features[p.nome].energia, p.nome))
            resto += sobras
        escolhidas = (fios + resto)[:limite]
        sp = SecaoPlano(s.nome, s.tipo, inicio, s.compassos, s.energia)
        for p in escolhidas:
            sp.partes[p.nome] = Operacao(
                _operador(papeis[p.nome], s.energia, p.tipo, c, s.operadores)
            )
        secoes.append(sp)
        inicio += s.compassos

    _diferenciar_versos(secoes, papeis, tipos, c)
    if style.regras.sinal_de_transicao_no_ultimo_compasso:
        _transicoes(secoes, papeis, c)
    return Plano(
        style.nome,
        manifesto.bpm,
        manifesto.tom,
        manifesto.loop_compassos,
        secoes,
        features,
        papeis,
        tipos,
    )


def _assinatura(s: SecaoPlano) -> set[tuple[str, str]]:
    return {(p, o.operador) for p, o in s.partes.items()}


def _diferenciar_versos(
    secoes: list[SecaoPlano],
    papeis: dict[str, Role],
    tipos: dict[str, PartType],
    cfg: dict[str, Any],
) -> None:
    """Regra 1: verso e hook claramente diferentes. Com poucas partes (ex.: só o fio condutor),
    o verso pode sair igual ao hook; aí o fio condutor do verso recebe o operador
    `diferenciar_verso` (variação por transformação, não por troca)."""
    hooks = [_assinatura(s) for s in secoes if s.tipo == "hook"]
    for s in secoes:
        if s.tipo != "verso" or _assinatura(s) not in hooks:
            continue
        for parte in s.partes:
            if papeis[parte] is Role.FIO_CONDUTOR:
                nome = str(cfg["diferenciar_verso"])
                if tipos[parte] is PartType.AUDIO and not check(nome).audio:
                    nome = str(cfg["fallback_audio"][nome])
                s.partes[parte] = Operacao(nome)


def _transicoes(secoes: list[SecaoPlano], papeis: dict[str, Role], cfg: dict[str, Any]) -> None:
    """Último compasso de cada seção anuncia a próxima: corte antes de subir, reverse antes de
    descer, stutter quando a energia se mantém. A última seção termina com corte."""
    t = cfg["transicao"]
    alvo_papeis = {Role(p) for p in t["papeis"]}
    for i, s in enumerate(secoes):
        if i + 1 < len(secoes):
            prox = secoes[i + 1].energia
            nome = (
                t["subida"]
                if prox > s.energia
                else t["descida"]
                if prox < s.energia
                else t["igual"]
            )
        else:
            nome = t["subida"]  # fim da música: pausa seca
        for parte, op in list(s.partes.items()):
            if nome == "corte" or papeis[parte] in alvo_papeis:
                s.partes[parte] = Operacao(op.operador, nome)


def validate(plano: Plano, style: Style) -> list[str]:
    """Violações da fórmula (lista vazia = plano válido)."""
    erros: list[str] = []
    regras = style.regras
    por_nome = {s.nome: s for s in style.secoes}
    for s in plano.secoes:
        if s.compassos not in (4, 8, 12, 16):
            erros.append(f"{s.nome}: {s.compassos} compassos")
        if len(s.partes) > por_nome[s.nome].max_elementos(regras):
            erros.append(f"{s.nome}: {len(s.partes)} elementos")
        if regras.fio_condutor_em_todas_as_secoes and not any(
            plano.papeis[p] is Role.FIO_CONDUTOR for p in s.partes
        ):
            erros.append(f"{s.nome}: sem fio condutor")
        if regras.sinal_de_transicao_no_ultimo_compasso and not any(
            op.transicao for op in s.partes.values()
        ):
            erros.append(f"{s.nome}: sem sinal de transição")
        for p, op in s.partes.items():
            o = check(op.operador)
            if plano.tipos[p] is PartType.AUDIO and not o.audio:
                erros.append(f"{s.nome}/{p}: {op.operador} não vale para áudio")
    versos = [s for s in plano.secoes if s.tipo == "verso"]
    hooks = [s for s in plano.secoes if s.tipo == "hook"]
    for v in versos:
        for h in hooks:
            if {(p, o.operador) for p, o in v.partes.items()} == {
                (p, o.operador) for p, o in h.partes.items()
            }:
                erros.append(f"{v.nome} e {h.nome} iguais")
    return erros
