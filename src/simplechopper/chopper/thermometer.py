"""Termômetro de compatibilidade — M2.

Seis medidas normalizadas de 0 a 1, média ponderada × 100, com detalhamento por medida.
Pesos e limites em config/termometro.yaml. Especificação: CLAUDE.md, seção 6.
Só penalizar conflito harmônico SUSTENTADO; tensão curta é tempero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MEDIDAS = ("tom", "transposicao", "andamento", "harmonia", "melodia", "ritmo_registro")


@dataclass
class ThermometerResult:
    nota: float  # 0–100
    por_medida: dict[str, float] = field(default_factory=dict)  # 0–1
    explicacoes: list[str] = field(default_factory=list)


# TODO(M2): score_key / score_transposition / score_tempo / score_harmony /
#           score_melody / score_rhythm_register / combine(config) -> ThermometerResult
