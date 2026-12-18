"""Styles (seções × papéis × curva de tensão) — M4.

Carrega templates de config/styles/*.yaml. Style por artista = mapa de referência convertido
(marcar as seções de uma faixa real, contar os compassos; copia estrutura, não conteúdo).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from simplechopper.arranjador.operators import check
from simplechopper.common.config import CONFIG_DIR
from simplechopper.common.manifest import Role

STYLES_DIR = CONFIG_DIR / "styles"
TAMANHOS_VALIDOS = (4, 8, 12, 16)  # regra 1 da fórmula
TIPOS = ("intro", "verso", "pre", "hook", "ponte", "outro")


class Regras(BaseModel):
    max_elementos_verso: int = Field(default=3, ge=1)
    max_elementos_hook: int = Field(default=4, ge=1)
    sinal_de_transicao_no_ultimo_compasso: bool = True
    fio_condutor_em_todas_as_secoes: bool = True


class Secao(BaseModel):
    nome: str
    compassos: int
    energia: int = Field(ge=1, le=5)
    papeis: list[Role] = Field(min_length=1)
    tipo: str = ""
    # sobrescreve o operador da tabela de energia para um papel nesta seção
    operadores: dict[Role, str] = Field(default_factory=dict)

    @field_validator("compassos")
    @classmethod
    def tamanho_valido(cls, v: int) -> int:
        if v not in TAMANHOS_VALIDOS:
            raise ValueError(f"seções têm {TAMANHOS_VALIDOS} compassos, não {v}")
        return v

    @model_validator(mode="after")
    def tipo_pelo_nome(self) -> Secao:
        if not self.tipo:
            self.tipo = next((t for t in TIPOS if self.nome.startswith(t)), "outro")
        if self.tipo not in TIPOS:
            raise ValueError(f"tipo de seção desconhecido: {self.tipo}")
        for papel, nome in self.operadores.items():
            if check(nome).transicao:
                raise ValueError(f"{self.nome}/{papel.value}: {nome} é operador de transição")
        return self

    def max_elementos(self, regras: Regras) -> int:
        return regras.max_elementos_verso if self.tipo == "verso" else regras.max_elementos_hook


class Style(BaseModel):
    nome: str
    regras: Regras = Field(default_factory=Regras)
    secoes: list[Secao] = Field(min_length=1)

    @model_validator(mode="after")
    def papeis_cabem(self) -> Style:
        for s in self.secoes:
            if len(s.papeis) > s.max_elementos(self.regras):
                raise ValueError(f"{s.nome}: {len(s.papeis)} papéis acima do máximo")
            if self.regras.fio_condutor_em_todas_as_secoes and Role.FIO_CONDUTOR not in s.papeis:
                raise ValueError(f"{s.nome}: sem fio condutor")
        return self

    @property
    def total_compassos(self) -> int:
        return sum(s.compassos for s in self.secoes)


def available_styles() -> list[str]:
    return sorted(p.stem for p in STYLES_DIR.glob("*.yaml"))


def load_style(nome_ou_caminho: str | Path) -> Style:
    """Carrega um style pelo nome (config/styles/<nome>.yaml) ou por caminho."""
    caminho = Path(nome_ou_caminho)
    if not caminho.suffix:
        caminho = STYLES_DIR / f"{nome_ou_caminho}.yaml"
    if not caminho.exists():
        raise FileNotFoundError(
            f"style {nome_ou_caminho!r} não encontrado; disponíveis: {available_styles()}"
        )
    with caminho.open(encoding="utf-8") as f:
        return Style.model_validate(yaml.safe_load(f))
