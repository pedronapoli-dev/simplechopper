"""Manifesto: o contrato único entre Chopper e Arranjador.

O Chopper escreve, o Arranjador lê. Um manifesto escrito à mão também precisa validar.
Ver docs/contexto-arranjador.md (seção "Entrada: manifesto").
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

TOM_REGEX = r"^[A-G](#|b)?m?$"


class PartType(StrEnum):
    MIDI = "midi"
    AUDIO = "audio"


class Role(StrEnum):
    FUNDACAO = "fundacao"
    PAD = "pad"
    RITMO = "ritmo"
    LEAD = "lead"
    FILL = "fill"
    FIO_CONDUTOR = "fio_condutor"
    TEXTURA = "textura"


class Part(BaseModel):
    nome: str = Field(min_length=1)
    tipo: PartType
    papel: Role
    arquivo: Path | None = None


class Manifest(BaseModel):
    bpm: float = Field(gt=0, le=300)
    tom: str = Field(pattern=TOM_REGEX)
    loop_compassos: int = Field(gt=0, le=64)
    partes: list[Part] = Field(min_length=1)

    @field_validator("partes")
    @classmethod
    def nomes_unicos(cls, partes: list[Part]) -> list[Part]:
        nomes = [p.nome for p in partes]
        if len(nomes) != len(set(nomes)):
            raise ValueError("nomes de partes repetidos")
        return partes

    @classmethod
    def load(cls, path: Path) -> Manifest:
        with Path(path).open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))

    def dump(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json", exclude_none=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        return path
