# System Design — Chopper + Arranjador

Instruções de construção. Ler junto com `docs/contexto-arranjador.md` (o quê e por quê). Este arquivo define o **como**.

## Estado atual
- **M0 — Fundação: feito.** Estrutura, `pyproject.toml`, CLI (`doctor`, `escolher` funcionando; `chop` e `arranjar` como stubs), `common/audio_io.py`, `common/manifest.py`, fixtures sintéticas e testes de fumaça.
- **M1 — Análise: feito.** `common/analysis.py` (Beat This! → BPM por regressão + downbeats com compasso regularizado; Essentia → tom; librosa → croma/centroide/RMS por tempo e onsets), `common/stems.py` (`CachedSeparator` + `DemucsSeparator`), cache em `.cache/<sha256>/` (`analise.json`, `stems/<modelo>/`), `config/analise.yaml`, comando `simplechopper analisar`, `common/transform.py` (`stretch_to_bpm` com duração exata em amostras, `transpose`, `slice_bars`/`bar_bounds` em compassos inteiros). Fixture `synth.drum_loop` (kick/caixa/chimbal + acorde por compasso): clicks puros não bastam para o detector de downbeat.
- **M2 — Termômetro: feito.** `chopper/thermometer.py`: `Layer` (features por tempo já alinhados à grade da âncora), `score(layers, tom_alvo, bpm_alvo) → ThermometerResult` (nota 0–100, `por_medida`, `explicacoes` "harmonia 0,40: 2ª menor entre rhodes e vocal, tempos 3–5", `detalhes`, `dump()` → `termometro.json`), `build_layer` (áudio → Layer), `best_transposition` (−6…+6 st) e `best_tempo_factor` (×1/×2/×½). Conflito harmônico só conta se durar > `sustentado_minimo_tempos`; tempos em silêncio (RMS relativo) não contam. Novos limites em `config/termometro.yaml`.
- **M3 — Chopper ponta a ponta: feito.** `chopper/pipeline.run` (análise com overrides por fonte → âncora → grade de cada fonte na métrica da âncora com half/double-time → candidatos → seleção pelo termômetro → 4 moldes → render), `anchor.py`, `candidates.py` (`Grid`, `Features`, `Phrase`, frases no downbeat, one-shots, `phrase_layer`), `molds.py` (`Arranjo`/`ChopSpec`/`Evento`, 4 moldes determinísticos por seed), `render.py` (loop exato em amostras, `camadas/*.wav`, `chops/NN_*.wav`, `pads.mid`, `arranjo.json`, `termometro.json`, `manifest.yaml`), `resumo.md` por run, `common/midi.write_pad_map`, `transform.stretch_to_length`/`fade`, `config/chopper.yaml`. CLI `chop` completa (`--fonte-tom/--fonte-bpm NOME=…`, `--seed`, `--no-stems`, `--saida`); `escolher` copia nota e `por_medida` para o `choices.jsonl`.
  - Decisões: features por tempo são calculados na grade original da fonte (invariantes ao andamento) e só os chops escolhidos passam pelo Rubber Band. A transposição é por candidato: o pipeline oferece {0, `best_transposition`} e o termômetro escolhe — a detecção de tom confunde homônimos (F × Fm) e isso causava transposições ruins. A âncora entra só com a mixagem; as outras fontes entram pelos stems (ou pela mixagem com `--no-stems`). Nomes de camada = `<fonte>_<material>`.
- **M4 — Arranjador: feito.** `arranjador/styles.py` (pydantic `Style`/`Secao`/`Regras`, tamanhos 4/8/12/16, tipo pelo nome), `features.py` (energia 0–1 = intensidade + densidade de ataques; registro; parte sem arquivo = padrão do papel), `operators.py` (registro `OPERADORES`; seção: inteiro, volume_baixo, filtro_grave, esparso/fundamentais/stabs só MIDI, oitava_acima, half_time; transição: corte, stutter, reverse — MIDI e áudio), `planner.py` (`plan` + `validate` das regras da fórmula; equivalência de papéis; hook de energia 5 completa as vagas; verso igual a hook → fio condutor do verso vira `diferenciar_verso`; transição por subida/descida/igual de energia), `render.py` (`arranjo.mid` multitrack com marcadores, `edicao_audio.md`, `plano.md`, `plano.json`, `partes/*.wav`, `preview.wav`), `common/midi.read_part`/`write_tracks`, `config/arranjador.yaml`. CLI `arranjar` completa (`--style`, `--saida`, `--no-preview`). Teste de integração Chopper → Arranjador pelo manifesto.
  - Ajustes transversais feitos no M4: `analysis.onsets` usa limiar absoluto (`features.onset_delta`) no envelope não normalizado — sons sustentados geravam ataques falsos (também afetava "ataques complementares" do termômetro); BPM da âncora perto de inteiro é arredondado (`arredondar_bpm_tolerancia`).
- **Auditoria pré-M5 (corrigido):** termômetro não pune intervalo áspero entre duas notas do acorde vigente da âncora (`harmonia.ignorar_notas_do_acorde`; antes, fundamental sobre Cmaj7 dava harmonia 0); operador `fatiar` (MIDI e áudio, `fatiar_padrao`), `esparso` → `fatiar` no áudio, energia 1 → `half_time` e 3 → `fatiar` no fio condutor, `operadores` por seção no style (`hook_4` com `fill: oitava_acima`); `escolher` grava nota e `por_medida` de todas as variantes do run; loop só de 1, 2 ou 4 compassos (`loop.compassos_validos`).
- **Próximo: M5 — Escuta real (manual, pelo produtor).** Roteiro no README ("Teste manual"). Pontos a observar e calibrar via `choices.jsonl` / configs:
  - termômetro: notas de passagem em melodias rápidas viram conflito "sustentado" no croma por tempo; tom 0 quando o Essentia erra o modo (usar `--fonte-tom`); pesos iniciais.
  - chopper: a âncora entra só com a mixagem (bateria do sample incluída); frases escolhidas pela energia (`max_frases_por_material`).
  - arranjador: as partes MIDI não entram no `preview.wav` (sem sintetizador); styles além do `rnb_classico`; `fatiar_padrao` e a tabela de operadores por energia.
- Ao terminar um marco: atualizar esta seção e o roadmap do `README.md`.
- Comandos: `uv sync` · `uv sync --extra ml` · `uv run pytest` (`-m "not ml"` para pular os modelos) · `uv run ruff check .` · `uv run mypy src`.

## 1. Decisões

| Decisão | Escolha | Motivo |
|---|---|---|
| Linguagem do motor | **Python 3.12** | Todo o ecossistema de análise de áudio (stems, beats, tom) é Python |
| Gerenciador de ambiente | **uv** | Rápido, lockfile, Demucs v4.1 já documenta uso com uv |
| Interface v1 | **CLI** (Typer) | Sem UI: a escuta acontece no Ableton. CLI é testável e automatizável |
| Armazenamento | **Sistema de arquivos** | Uma pasta por execução + cache. Sem banco de dados na v1 |
| Servidor / nuvem | **Nenhum** | Roda local, no Mac |
| Plataforma alvo | **macOS Apple Silicon** (assumido; Intel exige Python ≤ 3.12 e roda Demucs em CPU) | Máquina do produtor |
| Integração Ableton | **Fase posterior**, via Ableton MCP | v1 entrega arquivos (WAV, MIDI, YAML) para arrastar no Live |

**Só Python?** O código, sim. Abaixo do Python há três dependências que não são Python:

1. **ffmpeg** (binário): decodificar MP3 e outros formatos.
2. **Rubber Band** (binário): time-stretch e pitch-shift de qualidade. Usado via `pyrubberband`.
3. **PyTorch** (vem com Demucs e Beat This): roda os modelos neurais, com aceleração Metal (MPS) no Apple Silicon.

Instalação de sistema: `brew install ffmpeg rubberband`.

## 2. Stack

| Função | Biblioteca | Observação |
|---|---|---|
| Leitura/escrita de áudio | `soundfile` + ffmpeg | WAV 24-bit na saída, nunca sobrescrever originais |
| Separação de stems | `demucs` (v4.1, modelo `htdemucs`) | Atrás de uma interface `Separator`; trocar por `demucs-mlx` se a velocidade importar |
| Beats e downbeats | `beat-this` (CPJKU, ISMIR 2024) | Estado da arte, pip, CLI e API Python |
| Tom | `essentia` (KeyExtractor) | Tem wheels para macOS ARM64. **Licença AGPL**: ok para uso pessoal; trocar se virar produto comercial |
| Croma, onsets, centroide, RMS | `librosa` | Features de baixo nível do termômetro |
| Stretch/pitch | `pyrubberband` | Requer o binário Rubber Band |
| MIDI | `pretty_midi` | Ler loops MIDI e escrever mapas de pad e arranjos |
| Schemas | `pydantic` v2 + `PyYAML` | Manifesto e configs validados |
| CLI | `typer` | |
| Testes / lint | `pytest`, `ruff`, `mypy` | |

## 3. Estrutura do repositório

```
simplechopper/
├─ pyproject.toml
├─ CLAUDE.md                  # este arquivo (ou um resumo apontando para ele)
├─ docs/contexto-arranjador.md
├─ config/
│  ├─ termometro.yaml         # pesos e limites
│  └─ styles/                 # templates de arranjo (R&B etc.)
├─ src/simplechopper/
│  ├─ cli.py                  # `simplechopper chop`, `simplechopper arranjar`
│  ├─ common/
│  │  ├─ audio_io.py          # load → float32, 44.1 kHz, estéreo
│  │  ├─ analysis.py          # bpm, beats, downbeats, tom, croma, centroide, onsets
│  │  ├─ stems.py             # interface Separator + DemucsSeparator + cache
│  │  ├─ transform.py         # stretch, pitch, corte em grade
│  │  ├─ manifest.py          # modelos pydantic: Manifest, Part, Role
│  │  └─ midi.py
│  ├─ chopper/
│  │  ├─ anchor.py            # escolha da âncora
│  │  ├─ candidates.py        # frases (downbeat) + one-shots (transiente)
│  │  ├─ thermometer.py       # 6 medidas + nota 0–100 com detalhamento
│  │  ├─ molds.py             # direto, re-sequenciado, pergunta-resposta, corte final
│  │  ├─ render.py            # WAV, chops, MIDI, manifesto
│  │  └─ pipeline.py
│  └─ arranjador/
│     ├─ features.py          # peso de energia por parte (MIDI e áudio)
│     ├─ styles.py            # carrega templates seções × papéis × tensão
│     ├─ operators.py         # transformações MIDI e áudio
│     ├─ planner.py           # aplica style + regras da fórmula
│     └─ render.py            # MIDI multitrack, lista de edição, plano
├─ tests/
│  ├─ fixtures/synth.py       # gera áudio sintético com BPM/tom conhecidos
│  └─ ...
├─ runs/                      # saídas (gitignored)
└─ .cache/                    # stems e análises (gitignored)
```

## 4. Fluxo de dados

```
fontes (mp3/wav)
  → audio_io ─→ analysis (bpm, downbeats, tom) ─→ stems (cache por sha256)
  → anchor ─→ transform (alinha tudo à âncora)
  → candidates ─→ thermometer ─→ molds (4 variantes)
  → render ─→ runs/<timestamp>/variante_N/{loop.wav, chops/*.wav, pads.mid, termometro.json, manifest.yaml}
                                                                              │
manifest.yaml + arquivos das partes ──────────────────────────────────────────┘
  → arranjador.features ─→ planner (style) ─→ operators
  → render ─→ runs/<timestamp>/arranjo/{arranjo.mid, edicao_audio.md, plano.md}
```

**Contrato central:** o `manifest.yaml` (schema em `common/manifest.py`) é a única interface entre os módulos. O Chopper escreve e o Arranjador lê. Um manifesto escrito à mão também precisa funcionar.

**Cache:** stems e análises são guardados em `.cache/<sha256-do-arquivo>/`. Rodar de novo com a mesma fonte não recalcula.

## 5. CLI

```bash
simplechopper chop fontes/*.wav --ancora fontes/rhodes.wav --compassos 2 \
  [--tom Fm --bpm 82]          # sobrescreve a detecção da âncora
simplechopper arranjar runs/<id>/variante_2/manifest.yaml --style rnb_classico
simplechopper escolher runs/<id> 2   # registra a variante escolhida (choices.jsonl)
```

`simplechopper escolher` grava cada escolha num log, para calibrar os pesos do termômetro depois.

## 6. Termômetro: especificação inicial

Cada medida é normalizada de 0 a 1. A nota final é a média ponderada × 100. **Todos os valores abaixo são iniciais**: ficam em `config/termometro.yaml` e serão calibrados pelo log de escolhas.

| Medida | Peso | Regra inicial |
|---|---|---|
| Tom | 0,20 | 1,0 mesmo tom · 0,8 relativo · 0,6 ±1 quinta · 0 além disso |
| Custo de transposição | 0,10 | 1,0 em 0 semitons, cai linearmente até 0 em ±5 |
| Custo de andamento | 0,10 | 1,0 sem esticar, cai até 0 em ±20%; testar half/double-time e ficar com o menor custo |
| Harmonia | 0,30 | Croma por tempo entre camadas; penaliza 2ª menor e trítono **sustentados por mais de 1 tempo** |
| Melodia | 0,15 | Penaliza duas partes melódicas no mesmo registro; bonifica respostas em notas do acorde |
| Ritmo e registro | 0,15 | Bonifica ataques complementares e separação de centroide espectral |

Saída `termometro.json`: nota final, nota por medida e uma frase explicando cada penalidade (ex.: "harmonia 0,40: 2ª menor entre Rhodes e vocal, tempo 3").

## 7. Testes

- **Nenhum áudio protegido no repositório.** As fixtures são geradas por código (`tests/fixtures/synth.py`): acordes de senoide em tom conhecido, clicks em BPM conhecido, loops com downbeat marcado.
- **Análise**: detectar BPM com tolerância de ±1 e tom correto (ou relativo, marcado como aviso).
- **Termômetro**: dois acordes no mesmo tom precisam pontuar mais que dois acordes a uma 2ª menor; casos dourados com valor esperado.
- **Moldes**: saída determinística dada uma seed; duração exata em compassos; todo chop de frase começa em downbeat.
- **Render**: o WAV tem a duração esperada em amostras; o MIDI dispara o número certo de pads; o manifesto valida no schema.

## 8. Marcos

Cada marco só termina com os testes verdes.

| Marco | Entrega | Critério de aceite |
|---|---|---|
| **M0 — Fundação** | Repo, uv, CLI vazia, `audio_io`, fixtures sintéticas, CI local (ruff, mypy, pytest) | `simplechopper --help` funciona; fixtures geradas |
| **M1 — Análise** | `analysis.py` + `stems.py` com cache | BPM, downbeats e tom corretos nas fixtures; stems em cache |
| **M2 — Termômetro** | `thermometer.py` + config | Casos dourados passam; JSON com detalhamento |
| **M3 — Chopper ponta a ponta** | âncora, candidatos, 4 moldes, render | `simplechopper chop` com 2–3 fontes gera 4 variantes completas |
| **M4 — Arranjador** | features, styles (1 de R&B), operators, planner, render | `simplechopper arranjar` gera MIDI multitrack + lista de edição a partir de um manifesto |
| **M5 — Escuta real** | Rodar com samples liberados do produtor | Critério do contexto: ≥ 1 em 4 variantes dá vontade de continuar no Ableton |
| Depois | Ableton MCP, demucs-mlx, Garimpo | — |

## 9. Convenções para quem constrói (humano ou agente)

- Type hints em tudo; funções puras em `analysis`, `thermometer` e `molds` (entra array, sai valor).
- Nenhum valor mágico no código: limites e pesos vêm de `config/`.
- Nunca sobrescrever arquivos de entrada; toda saída vai para `runs/`.
- Commits pequenos por marco; não commitar áudio, `runs/` nem `.cache/`.
- Ao implementar algo de análise, partir de uma referência existente (documentação da lib, paper, repo open source) e citar a referência no docstring. Nada de algoritmo inventado do zero.
- Na dúvida entre duas abordagens, escolher a mais simples que passa nos testes.

## 10. Riscos

| Risco | Mitigação |
|---|---|
| Detecção de tom erra (relativos, pouco conteúdo harmônico) | Override manual na CLI; marcar baixa confiança no JSON |
| Downbeat errado desalinha todos os chops | Beat This + checagem: frase precisa ter duração inteira em compassos |
| Stretch/pitch altos degradam o timbre | Custo de andamento e de transposição no termômetro; half/double-time |
| Licença AGPL do Essentia | Ok para uso pessoal; isolar em `analysis.py` para trocar se virar produto |
| Termômetro preferir sempre o "bonitinho" | Só penalizar conflito sustentado; calibrar pelo log de escolhas |
