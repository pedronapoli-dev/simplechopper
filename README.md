# simplechopper

Dois módulos encadeados para sair do sample e chegar à música:

- **Chopper**: recebe 2–5 fontes de áudio liberadas e entrega 4 variantes de flip (loop, chops, MIDI de pads e uma nota de compatibilidade baseada em teoria musical).
- **Arranjador**: recebe um loop (ou a saída do Chopper) e entrega um arranjo preliminar seguindo um style (ex.: R&B clássico).

O contrato entre os dois é o `manifest.yaml`. Contexto completo em [`docs/contexto-arranjador.md`](docs/contexto-arranjador.md); decisões técnicas em [`CLAUDE.md`](CLAUDE.md).

---

## Configuração passo a passo (macOS Apple Silicon)

### 1. Pré-requisitos

- macOS no Apple Silicon (M1 ou mais novo). Em Mac Intel funciona, mas a separação de stems roda em CPU e fica bem mais lenta.
- [Homebrew](https://brew.sh) instalado.
- Ferramentas de linha de comando do Xcode (trazem o `git`): `xcode-select --install`.

### 2. Dependências de sistema

```bash
brew install uv ffmpeg rubberband
```

| Ferramenta | Para quê |
|---|---|
| `uv` | Gerencia Python 3.12, ambiente virtual e dependências |
| `ffmpeg` | Lê MP3 e outros formatos |
| `rubberband` | Time-stretch e pitch-shift de qualidade |

### 3. Conectar a pasta ao GitHub

Na pasta do projeto:

```bash
cd ~/Developer/simplechopper
git init -b main
git remote add origin https://github.com/pedronapoli-dev/simplechopper.git
git add .
git commit -m "M0: fundação do projeto"
git push -u origin main
```

Se o `push` for recusado porque o repositório foi criado no GitHub com README ou licença:

```bash
git pull origin main --allow-unrelated-histories --no-rebase
git checkout --ours README.md   # mantém este README, se houver conflito
git add . && git commit -m "Merge com o repositório remoto"
git push -u origin main
```

### 4. Ambiente Python

```bash
uv sync                  # Python 3.12 + bibliotecas base + ferramentas de dev
```

O `uv` baixa o Python 3.12 sozinho se ele não estiver instalado (a versão está fixada em `.python-version`).

### 5. Modelos de IA (a partir do M1)

```bash
uv sync --extra ml       # PyTorch, Demucs, Beat This!, Essentia (download grande, ~2 GB)
```

Na primeira separação de stems, o Demucs ainda baixa os pesos do modelo (algumas centenas de MB).

### 6. Verificar a instalação

```bash
uv run simplechopper doctor
```

Tudo marcado com ✓ na parte obrigatória = base pronta. Os itens da seção "Modelos" só ficam ✓ depois do passo 5.

### 7. Rodar os testes

```bash
uv run pytest            # testes
uv run ruff check .      # lint
uv run mypy src          # tipos
```

---

## Uso

> Todos os comandos funcionam: `doctor`, `analisar`, `chop`, `escolher` e `arranjar`.

```bash
# Análise de uma fonte: BPM, downbeats, tom (e stems com --stems). Fica em cache em .cache/
uv run simplechopper analisar fontes/rhodes.wav --stems

# Chopper: fontes → 4 variantes em runs/<timestamp>/
uv run simplechopper chop fontes/rhodes.wav fontes/vocal.wav --ancora fontes/rhodes.wav --compassos 2

# Se a fonte informar tom e BPM, eles substituem a detecção (--tom/--bpm valem para a âncora)
uv run simplechopper chop fontes/*.wav --tom Fm --bpm 82
uv run simplechopper chop fontes/*.wav --fonte-tom vocal.wav=Fm --fonte-bpm vocal.wav=90

# Sem separar stems (mais rápido; usa a mixagem de cada fonte) e com outra seed
uv run simplechopper chop fontes/*.wav --no-stems --seed 3

# Cada run tem runs/<timestamp>/resumo.md com as notas e explicações das 4 variantes.
# Cada variante: loop.wav, camadas/*.wav, chops/*.wav, pads.mid, termometro.json, manifest.yaml

# Registrar a variante que você escolheu (calibra o termômetro)
uv run simplechopper escolher runs/<timestamp> 2 --nota "pergunta e resposta ficou boa"

# Arranjador: manifesto → arranjo preliminar em runs/<timestamp>/arranjo/
uv run simplechopper arranjar runs/<timestamp>/variante_2/manifest.yaml --style rnb_classico
#   arranjo.mid      trilhas das partes MIDI + marcadores de seção
#   edicao_audio.md  lista de edição das partes de áudio (compassos, operador, transição)
#   plano.md         seções × partes × operador + checagem da fórmula
#   partes/*.wav, preview.wav   partes de áudio já arranjadas, para ouvir (--no-preview pula)
```

Um manifesto escrito à mão também funciona (partes MIDI com `.mid` de um loop, partes de
áudio com `.wav`; caminhos relativos ao manifesto). Partes sem arquivo entram no plano com
energia estimada pelo papel.

### Teste manual (M5)

1. Coloque 2–3 samples liberados em `fontes/` (WAV de preferência).
2. `uv run simplechopper chop fontes/a.wav fontes/b.wav --ancora fontes/a.wav --compassos 2`
3. Abra `runs/<timestamp>/resumo.md`; ouça `variante_N/loop.wav`. No Ableton: arraste
   `chops/*.wav` para um Drum Rack (na ordem, a partir de C1) e `pads.mid` para a trilha.
4. Registre a melhor: `uv run simplechopper escolher runs/<timestamp> N --nota "por quê"`.
5. `uv run simplechopper arranjar runs/<timestamp>/variante_N/manifest.yaml` e ouça
   `arranjo/preview.wav`; monte no Live seguindo `edicao_audio.md` e `plano.md`.
6. Se o tom/BPM detectado estiver errado: `--tom`, `--bpm`, `--fonte-tom NOME=Fm`, `--fonte-bpm NOME=90`.

**Fontes:** coloque os samples em `fontes/`. Somente material liberado (royalty-free, Tracklib). Nenhum áudio vai para o Git.

---

## Estrutura

```
simplechopper/
├─ CLAUDE.md                  # system design e instruções de construção
├─ docs/contexto-arranjador.md
├─ config/
│  ├─ analise.yaml            # beats, tom, features, stems
│  ├─ termometro.yaml         # pesos e limites do termômetro
│  ├─ chopper.yaml            # candidatos, seleção, render
│  ├─ arranjador.yaml         # operadores por energia, transições, energia das partes
│  └─ styles/rnb_classico.yaml
├─ src/simplechopper/
│  ├─ cli.py
│  ├─ common/                 # audio_io, analysis, stems, transform, manifest, midi
│  ├─ chopper/                # anchor, candidates, thermometer, molds, render, pipeline
│  └─ arranjador/             # features, styles, operators, planner, render
├─ tests/                     # fixtures sintéticas, sem áudio protegido
├─ fontes/                    # seus samples (fora do Git)
├─ runs/                      # saídas (fora do Git)
└─ .cache/                    # stems e análises (fora do Git)
```

---

## Roadmap

- [x] **M0 — Fundação**: estrutura, CLI, `audio_io`, manifesto, fixtures sintéticas, testes
- [x] **M1 — Análise**: BPM, downbeats, tom, croma; stems com cache
- [x] **M2 — Termômetro**: 6 medidas, nota 0–100 com detalhamento
- [x] **M3 — Chopper ponta a ponta**: âncora, candidatos, 4 moldes, render
- [x] **M4 — Arranjador**: features, style de R&B, operadores, planner, render
- [ ] **M5 — Escuta real**: rodar com samples liberados; ≥ 1 em 4 variantes dá vontade de continuar no Ableton
- [ ] Depois: Ableton MCP, demucs-mlx, integração com o Garimpo

---

## Continuar a construção com o Claude Code

Com o [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) instalado:

```bash
cd ~/Developer/simplechopper
claude
```

O `CLAUDE.md` é lido automaticamente. Prompt sugerido:

> Leia o CLAUDE.md e o docs/contexto-arranjador.md. Execute os marcos M1 a M4 em ordem. Só avance para o próximo marco com `pytest`, `ruff` e `mypy` verdes. Ao final de cada marco, atualize a seção "Estado atual" do CLAUDE.md e o Roadmap do README, e faça um commit.

---

## Solução de problemas

| Sintoma | Solução |
|---|---|
| `doctor` acusa `ffmpeg` ou `rubberband` | `brew install ffmpeg rubberband` |
| `essentia` não instala no `uv sync --extra ml` | As wheels mais novas exigem macOS 15+. Atualize o macOS ou fixe uma versão mais antiga no `pyproject.toml` |
| Separação de stems lenta | Confirme que está no Apple Silicon; trocar por `demucs-mlx` está previsto no roadmap |
| `uv` usa outro Python | `uv python install 3.12` e rode de novo `uv sync` |
