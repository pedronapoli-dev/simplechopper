# Projeto: Arranjador + Chopper — do sample à música

Dois módulos encadeados: **Chopper** (fontes de áudio → flip) e **Arranjador** (loop → música). O manifesto do Chopper é a entrada do Arranjador.

---

# Módulo 1: Arranjador

## Objetivo
Criar um processo (e, depois, uma ferramenta) que transforme um loop de 16 tempos (4 compassos em 4/4) num arranjo preliminar completo, **sem depender de ouvir o áudio**: trabalhando com estrutura, papéis e distribuição de energia. Mira final: arranjos que façam artistas quererem o instrumental (foco inicial em R&B).

## Contexto do produtor
- DAW: Ableton Live 12.
- Trabalha a partir de samples em loop, construindo bateria/percussão por cima.
- Estética minimalista: "deixar o beat respirar".
- Estuda live coding com Strudel; a função `arrange` provocou a ideia de arranjo como dado.
- Dor central: trava na passagem do loop para o arranjo final. Esticar e silenciar faixas soa repetitivo.

## Ferramentas existentes (pesquisa dez/2026)
| Ferramenta | O que faz | Limite |
|---|---|---|
| **Form** (XY StudioTools) — M4L, Base gratuita | Lê clipes, nomes de faixa e labels (não ouve áudio). "Style" = seções + papéis por seção + curva de tensão. Tem ponte com ChatGPT/Claude. | Só reposiciona/silencia clipes. Sem pacote de R&B conhecido (house, tech house, techno, dubstep). |
| **LOOP2TRACK** — M4L, ~US$20–35 | Monta faixa a partir do Arrangement. Tamanhos de seção vindos de mediana de 710 faixas anotadas. AUTO/ALWAYS/NEVER por faixa. | Não cria material novo, não escreve automação. Vocabulário eletrônico (build/drop), frases de 8 compassos. |
| **Song Sketch 2** (XY StudioTools) | Templates de arranjo por gênero (160+). | Substituído pelo Form; templates compatíveis. |
| **Ableton MCP** (ahujasid/ableton-mcp e forks) | Liga o Claude ao Ableton: lê e escreve clipes MIDI, cria arranjos no Arrangement View; forks escrevem automação. | Setup técnico (Remote Script + servidor MCP). |
| **Harmonix Set** (dataset) | 912 faixas pop com batidas, downbeats e seções anotadas. | Pop ocidental; cobertura de R&B incerta. |

**Lacuna identificada:** nenhuma ferramenta cria *variação por transformação*. Todas só ligam/desligam clipes, que é exatamente o que soa repetitivo.

## Base teórica
- **Composição** = o quê (melodia, harmonia, letra). **Arranjo** = como, quem toca, quando.
- **Eixo horizontal**: seções no tempo. **Eixo vertical**: camadas simultâneas.
- **Cinco elementos (Bobby Owsinski)**: Fundação (bateria + baixo), Pad (sustentados), Ritmo (contra a fundação, dá movimento), Lead (voz/instrumento principal), Fills (respondem ao lead).
- **Regra de densidade**: em geral até 4 elementos simultâneos; 3 costuma funcionar; 5 raramente. Num beat para artista, a voz é o lead → **3 vagas instrumentais no verso**.
- **Forma clássica de R&B**: Intro – Verso – Hook – Verso – Hook – Ponte – Hook – Hook – Outro.

## A cola (por que esticar soa repetitivo × soa como música)
1. **Fio condutor**: um elemento que atravessa a música inteira e continua *reconhecível*. Duas formas:
   - mesmo elemento transformado (filtro, volume, densidade, registro), timbre-base mantido;
   - mesmo motivo (célula de 2–4 notas) passando entre instrumentos; o timbre muda, o desenho segura a identidade.
   - Erro: mudar timbre **e** desenho ao mesmo tempo.
2. **Variação por transformação, não por troca**: toda seção deriva do loop (baixo só nas fundamentais, acordes em stab, kick esparso…). Material solto faz soar como outra faixa.
3. **Transição como gramática**: o último compasso de cada seção anuncia a próxima (pausa, virada, reverse, filtro).
4. **Pergunta e resposta**: buracos onde o artista respira; fills no fim das frases de 2/4 compassos.

## O que artistas precisam no instrumental (fontes de estúdio)
- Seções de verso e hook **claramente separadas**.
- Contagens padrão: versos de **12 ou 16 compassos**; nada de compassos ímpares.
- **Poucos drops fixos**: o engenheiro adiciona depois da voz gravada.
- **Espaço na região da voz** (médios livres, mix não lotado).
- O artista escolhe o beat nos primeiros 10–15 s pelo *loop* (timbre e sensação). A fórmula não cria esse desejo, só remove motivos de recusa.

## A fórmula
**Arranjo = sequência de (duração, transformação do loop, elementos ativos)**, com as restrições:
1. Seções de 4, 8, 12 ou 16 compassos; verso e hook claramente diferentes.
2. Máx. 3 elementos instrumentais no verso, 4 no hook.
3. Fio condutor presente em todas as seções.
4. Toda seção derivada do loop por um operador, nunca por material solto.
5. Último compasso de cada seção = sinal de transição.
6. Curva de energia: intro 2 · verso 2–3 · pré 3–4 · hook 5 · ponte 1–2 · hook final 5.

Equivalente em Strudel: `arrange([8, intro], [16, verso], [8, hook], ...)`, com `verso = loop.mask(...)` etc. Cada seção é uma função do mesmo loop.

## Arquitetura do sistema
### Entrada: manifesto (o produtor só declara nome, tipo e papel)
```yaml
bpm: 82
tom: Fm
loop_compassos: 4
partes:
  - nome: sample_rhodes
    tipo: audio
    papel: fio_condutor
  - nome: kick
    tipo: midi
    papel: fundacao
  - nome: bass
    tipo: midi
    papel: fundacao
  - nome: hats
    tipo: audio
    papel: ritmo
  - nome: vox_chop
    tipo: audio
    papel: fill
```
Papéis: `fundacao`, `pad`, `ritmo`, `lead`, `fill`, `fio_condutor`, `textura`.

### Análise automática (sem ouvir)
- **MIDI**: densidade de notas, registro médio, velocity, ataques por compasso, posições no loop.
- **Áudio** (librosa): RMS por tempo (volume), centroide espectral (grave/médio/agudo), densidade de onsets.
- Resultado: **peso de energia** e **registro** de cada parte.

### Operadores
| Operador | MIDI | Áudio |
|---|---|---|
| Ligar/desligar por seção | ✓ | ✓ |
| Filtro, volume, sends (automação) | ✓ | ✓ |
| Fatiar e reordenar por tempo/compasso | ✓ | ✓ |
| Transpor/oitava | ✓ | ✓ |
| Reverse, stutter, half-time | ✓ | ✓ |
| Simplificar notas (fundamentais, stabs) | ✓ | ✗ |
| Mudar ritmo nota a nota | ✓ | ✗ |

### Style (template de estilo/artista)
Seções × papéis × curva de tensão. O "style por artista" vem de um **mapa de referência**: marcar as seções de uma faixa real, contar os compassos e converter em template (copia estrutura, não conteúdo).

### Saída
1. Plano: seções × partes × operador.
2. MIDI pronto para as partes MIDI.
3. Lista de edição para as partes de áudio (compassos, cortes, automação).
4. Fase posterior: aplicar direto no set via Ableton MCP.

## Roteiro
1. **Linha de base**: fazer o loop com faixas nomeadas em inglês pela função e rodar o Form Base (grátis).
2. **Primeiro teste**: exportar cada parte (MIDI .mid, áudio WAV de 4 compassos) + manifesto + 1–2 faixas de R&B de referência estrutural → Claude devolve o arranjo com operadores anotados.
3. **Comparar** Form × arranjo com operadores. Se a camada de variação fizer diferença, seguir.
4. **Biblioteca de Styles de R&B** a partir de mapas de referência.
5. **Automação total** via Ableton MCP (eliminar exportação).

Contraponto registrado: se o Form sozinho resolver o bloqueio, não construir nada próprio.

---

# Módulo 2: Chopper (flip automático estilo MPC)

## Objetivo
Receber várias faixas de áudio e entregar flips prontos (chopped samples) para produção. Princípio central: **a máquina propõe, o ouvido escolhe**. O sistema gera poucas variantes boas, rápido, e o produtor faz a curadoria.

## Fontes
Somente material liberado: samples royalty-free e compras da Tracklib. Formatos: WAV (preferível) ou MP3. Disco comercial sem liberação fica só para estudo.

## Lacuna em relação ao mercado
- **Sotto Sampler** (Sottovoce DSP, nov/2026, ~CAD 229): carrega várias músicas, alinha tom/andamento/groove, separa stems, acha chops. Mas o flip é tocado à mão; não monta o padrão.
- **Serato Sample**: Find Samples, stems, key/BPM sync. Uma fonte por vez.
- **FlipCraft**: dois decks, stems, auto-chop.
- **the-good-bits** (GitHub, open source): referência técnica; regra de chops sempre em número inteiro de compassos.
- Ninguém entrega o flip montado. Essa é a camada a construir.

## Entrada
- 2 a 5 arquivos de áudio.
- Opcional: tom e BPM manuais por fonte (substituem a detecção).

## Pipeline (6 passos)
1. **Âncora**: uma fonte define tom e BPM (padrão: a primeira, ou a mais harmônica). Vira o fio condutor no arranjador.
2. **Stems**: Demucs separa cada fonte em vocal, bateria, baixo e outros.
3. **Preparar**: detectar BPM, downbeats e tom; esticar/transpor para a âncora (rubberband). Testar half-time/double-time quando reduzir o esticamento.
4. **Candidatos**: frases de 1–2 compassos (cortes no downbeat) + one-shots (transientes).
5. **Selecionar com o termômetro** (abaixo), atribuindo papéis: âncora = base harmônica; demais = resposta, textura, percussão.
6. **Montar** numa grade de 16 passos/compasso, máx. 3 camadas, com 4 moldes:
   - **direto**: frase da âncora em loop + resposta;
   - **re-sequenciado**: chops da âncora em A-A-B-A;
   - **pergunta e resposta**: âncora pergunta, outra fonte responde no fim da frase;
   - **corte final**: stutter ou silêncio no último tempo.

## Termômetro de compatibilidade (teoria musical)
| Medida | Verifica | Como mede |
|---|---|---|
| Tom | Tons compatíveis | Distância no ciclo de quintas (mesmo tom, relativo, ±1 quinta) |
| Custo de transposição | Deformação de timbre | Semitons deslocados por fonte |
| Custo de andamento | Deformação por esticamento | Razão BPM original/final; opções half/double-time |
| Harmonia | Conflito de notas simultâneas | Croma por tempo; penaliza 2ª menor e trítono **sustentados** |
| Melodia | Linhas brigando por espaço | Sobreposição de registro; respostas em notas do acorde |
| Ritmo e registro | Complementaridade | Coincidência de ataques; separação de centroide espectral |

- Nota final 0–100 **com detalhamento por medida** (ex.: "harmonia 40: 2ª menor entre Rhodes e vocal no tempo 3").
- Limite 1: detecção de tom erra (sobretudo entre relativos) → entrada manual opcional.
- Limite 2: consonância não é clima. Tensão curta é tempero; só conflito sustentado é penalizado. O termômetro elimina o ruim; o ouvido escolhe entre os bons.

## Saída (por variante, 4 variantes)
- Loop em WAV (2 ou 4 compassos).
- Chops numerados em WAV.
- MIDI disparando os chops num Drum Rack/Simpler.
- Nota do termômetro com detalhamento.
- **Manifesto no formato do arranjador** → ponto de integração: a saída do chopper é a entrada do arranjador.

## Escopo do primeiro protótipo
- Entra: 2–3 fontes, 4/4, loop de 2 compassos, stems, termômetro, 4 moldes, saídas completas.
- Fica para depois: plugin no Ableton, tempo real, Garimpo (digging por similaridade → chopper → arranjador).
- Critério de sucesso: das 4 variantes, pelo menos uma dá vontade de abrir o Ableton e continuar.

## Stack prevista
Python: Demucs (stems), librosa/essentia (BPM, downbeats, tom, croma, centroide), pyrubberband (stretch/pitch), mido/pretty_midi (MIDI), soundfile (WAV).

## Referências
- Form (XY StudioTools): https://xystudiotools.com/pages/form
- LOOP2TRACK: https://na7an.gumroad.com/l/loop2track
- Ableton MCP: https://github.com/ahujasid/ableton-mcp
- Harmonix Set: https://github.com/urinieto/harmonixset
- Elementos de arranjo (Owsinski): https://bobbyowsinskiblog.com/song-arrangement-elements/
- O que estúdios corrigem em beats (Reverb): https://reverb.com/news/what-youre-getting-wrong-when-mixing-hip-hop-beats
- Strudel `arrange`: https://strudel.cc/learn/factories
- Estruturas de beat/R&B (HipHopMakers): https://hiphopmakers.com/how-to-make-beats-song-arrangements
- Mapa de referência: https://beatkitchen.io/guides/electronic-music/10-from-loop-to-track/
- Sotto Sampler: https://blog.dubspot.com/sotto-sampler-2026
- Serato Sample: https://serato.com/sample
- FlipCraft: https://gearspace.com/board/new-product-alert-2-older-threads/1456120-mikey-audio-unveils-flipcraft-ultimate-sample-chopping-plugin.html
- the-good-bits: https://github.com/itsdarklikehell/the-good-bits
