"""Escolha da âncora — M3.

A âncora define tom e BPM; as outras fontes se adaptam a ela e ela vira o fio condutor no
Arranjador. Padrão (docs/contexto-arranjador.md, Pipeline passo 1): a fonte passada em
`--ancora`; sem ela, a "mais harmônica", medida pela confiança do KeyExtractor do Essentia
(perfil de croma estável e bem definido); empate fica com a primeira fonte.
"""

from __future__ import annotations

from collections.abc import Sequence

from simplechopper.common.analysis import Analysis


def choose_anchor(analises: Sequence[Analysis], explicita: int | None = None) -> int:
    """Índice da fonte âncora."""
    if not analises:
        raise ValueError("nenhuma fonte")
    if explicita is not None:
        if not 0 <= explicita < len(analises):
            raise ValueError("âncora fora da lista de fontes")
        return explicita
    confiancas = [a.tom_confianca if a.tom is not None else None for a in analises]
    if all(c is None for c in confiancas):
        return 0
    return max(range(len(analises)), key=lambda i: (confiancas[i] or -1.0, -i))
