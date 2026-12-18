"""Moldes de flip — M3.

Grade de 16 passos por compasso, máx. 3 camadas. Quatro moldes, um por variante:
- direto: frase da âncora em loop + resposta
- resequenciado: chops da âncora em A-A-B-A
- pergunta_resposta: âncora pergunta, outra fonte responde no fim da frase
- corte_final: stutter ou silêncio no último tempo

Determinístico dado uma seed.
"""

from __future__ import annotations

MOLDES = ("direto", "resequenciado", "pergunta_resposta", "corte_final")
PASSOS_POR_COMPASSO = 16
MAX_CAMADAS = 3
