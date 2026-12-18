# Pendências

Trabalho restante. O roteiro do teste manual está no README ("Teste manual (M5)"); as decisões de projeto, no `CLAUDE.md`.

## M5 — Escuta real (manual, pelo produtor)

Rodar com samples liberados. Critério de aceite: ≥ 1 em 4 variantes dá vontade de continuar no Ableton.

Pontos a observar e calibrar via `runs/choices.jsonl` e `config/`:

### Termômetro
- [ ] Notas de passagem em melodias rápidas viram conflito "sustentado" no croma por tempo.
- [ ] Tom recebe 0 quando o Essentia erra o modo (F × Fm). Contorno atual: `--fonte-tom`.
- [ ] Calibrar os pesos iniciais (`config/termometro.yaml`) pelo log de escolhas.

### Chopper
- [ ] A âncora entra só com a mixagem, com a bateria do sample incluída.
- [ ] Frases escolhidas pela energia (`max_frases_por_material`): conferir se as melhores ficam de fora.

### Arranjador
- [ ] As partes MIDI não entram no `preview.wav` (não há sintetizador).
- [ ] Só existe o style `rnb_classico`; criar outros a partir de mapas de referência.
- [ ] Ajustar de ouvido `fatiar_padrao` e a tabela `operadores_por_energia` (`config/arranjador.yaml`), inclusive half-time na ponte e oitava acima no último hook.

## Depois
- [ ] Integração com o Ableton via Ableton MCP.
- [ ] Trocar Demucs por `demucs-mlx` se a velocidade importar.
- [ ] Integração com o Garimpo.
