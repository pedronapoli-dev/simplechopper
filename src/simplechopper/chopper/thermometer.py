"""Termômetro de compatibilidade — M2.

Seis medidas normalizadas de 0 a 1, média ponderada × 100, com detalhamento por medida.
Pesos e limites em config/termometro.yaml. Especificação: CLAUDE.md, seção 6, e
docs/contexto-arranjador.md ("Termômetro de compatibilidade").

Referências:
- Relações de tom pelo ciclo de quintas (mesmo tom, relativo, ±1 quinta): o "Camelot wheel"
  usado em harmonic mixing e a distância de tons em Lerdahl, *Tonal Pitch Space* (2001).
- Dissonância por classe de intervalo (2ª menor/7ª maior e trítono como as mais ásperas):
  Plomp & Levelt (1965); Huron, "Interval-class content in equally tempered pitch-class sets"
  (Music Perception, 1994).
- Croma por tempo (librosa.feature.chroma_cqt + librosa.util.sync), centroide espectral como
  proxy de registro/brilho (Grey, 1977) e onsets do librosa: ver common/analysis.py.

Regra de ouro: só penalizar conflito harmônico SUSTENTADO; tensão curta é tempero.
Funções puras: entram features, sai nota.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from simplechopper.common import analysis
from simplechopper.common.config import load_config
from simplechopper.common.transform import stretch_ratio

MEDIDAS = ("tom", "transposicao", "andamento", "harmonia", "melodia", "ritmo_registro")
NOMES_NOTAS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOMES_INTERVALOS = {
    1: "2ª menor",
    2: "2ª maior",
    3: "3ª menor",
    4: "3ª maior",
    5: "4ª",
    6: "trítono",
}
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_TOM_RE = re.compile(r"^([A-G])(#|b)?(m?)$")


@dataclass
class ThermometerResult:
    nota: float  # 0–100
    por_medida: dict[str, float] = field(default_factory=dict)  # 0–1
    explicacoes: list[str] = field(default_factory=list)
    detalhes: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nota": round(self.nota, 1),
            "por_medida": {k: round(v, 3) for k, v in self.por_medida.items()},
            "explicacoes": self.explicacoes,
            "detalhes": self.detalhes,
        }

    def dump(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return path


@dataclass(frozen=True)
class Layer:
    """Uma camada do flip, já alinhada à grade de tempos da âncora.

    `croma` (12, n), `centroide` e `rms` (n,) são por tempo; `ataques` são índices de passo
    na grade de `passos_por_tempo` por tempo. `tom`/`bpm` são os ORIGINAIS da fonte;
    `semitons` e `fator_andamento` dizem o que o pipeline aplicou para alinhar.
    """

    nome: str
    croma: np.ndarray
    centroide: np.ndarray
    rms: np.ndarray
    ataques: frozenset[int] = frozenset()
    tom: str | None = None
    bpm: float | None = None
    semitons: int = 0
    melodica: bool = True

    @property
    def n_tempos(self) -> int:
        return int(self.croma.shape[1])


def _fmt(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


# --- Tom -------------------------------------------------------------------------------------


def parse_key(tom: str) -> tuple[int, bool]:
    """ "F#m" → (6, True). Notação do manifesto (`TOM_REGEX`)."""
    m = _TOM_RE.match(tom)
    if not m:
        raise ValueError(f"tom inválido: {tom!r}")
    letra, acidente, menor = m.groups()
    pc = _PC[letra] + {"#": 1, "b": -1, None: 0}[acidente]
    return pc % 12, menor == "m"


def key_name(pc: int, menor: bool) -> str:
    return NOMES_NOTAS[pc % 12] + ("m" if menor else "")


def transpose_key(tom: str, semitons: int) -> str:
    pc, menor = parse_key(tom)
    return key_name(pc + semitons, menor)


def _posicao_quintas(pc: int, menor: bool) -> int:
    """Posição no ciclo de quintas; tons menores ocupam a posição do relativo maior."""
    return ((pc + 3 if menor else pc) * 7) % 12


def key_relation(tom_a: str, tom_b: str) -> str:
    """'mesmo_tom' | 'relativo' | 'uma_quinta' | 'outro'."""
    pa, ma = parse_key(tom_a)
    pb, mb = parse_key(tom_b)
    qa, qb = _posicao_quintas(pa, ma), _posicao_quintas(pb, mb)
    dist = min((qa - qb) % 12, (qb - qa) % 12)
    if dist == 0:
        return "mesmo_tom" if ma == mb else "relativo"
    if dist == 1 and ma == mb:
        return "uma_quinta"
    return "outro"


def key_score(tom: str | None, tom_alvo: str | None, cfg: dict[str, Any]) -> float:
    if tom is None or tom_alvo is None:
        return float(cfg["desconhecido"])
    return float(cfg[key_relation(tom, tom_alvo)])


def transposition_score(semitons: float, cfg: dict[str, Any]) -> float:
    return float(np.clip(1 - abs(semitons) / float(cfg["limite_semitons"]), 0.0, 1.0))


def best_transposition(tom: str, tom_alvo: str, cfg: dict[str, Any] | None = None) -> int:
    """Semitons (−6…+6) que maximizam peso_tom × tom + peso_transp × custo; empate → menor |st|."""
    c = cfg or load_config("termometro")
    pt, px = float(c["pesos"]["tom"]), float(c["pesos"]["transposicao"])

    def valor(st: int) -> tuple[float, int]:
        s = pt * key_score(transpose_key(tom, st), tom_alvo, c["tom"])
        return s + px * transposition_score(st, c["transposicao"]), -abs(st)

    return max(range(-6, 7), key=valor)


# --- Andamento -------------------------------------------------------------------------------


def best_tempo_factor(bpm: float, bpm_alvo: float, cfg: dict[str, Any]) -> tuple[float, float]:
    """(fator, desvio): fator ∈ {1, 2, ½} multiplica o BPM da fonte (double/half-time);
    desvio = |razão de esticamento − 1| com esse fator. Fica com o menor desvio."""
    fatores = (1.0, 2.0, 0.5) if cfg["testar_half_double"] else (1.0,)
    opcoes = [(f, abs(stretch_ratio(bpm * f, bpm_alvo) - 1)) for f in fatores]
    return min(opcoes, key=lambda o: o[1])


def tempo_score(desvio: float, cfg: dict[str, Any]) -> float:
    return float(np.clip(1 - desvio / float(cfg["limite_desvio"]), 0.0, 1.0))


# --- Harmonia --------------------------------------------------------------------------------


def interval_class(a: int, b: int) -> int:
    d = (a - b) % 12
    return min(d, 12 - d)


def active_notes(layer: Layer, cfg: dict[str, Any]) -> list[set[int]]:
    """Classes de altura soando em cada tempo (vazio se a camada está em silêncio)."""
    rms_max = float(np.max(layer.rms)) if layer.rms.size else 0.0
    notas: list[set[int]] = []
    for t in range(layer.n_tempos):
        if rms_max <= 0 or layer.rms[t] < float(cfg["rms_minimo_relativo"]) * rms_max:
            notas.append(set())
            continue
        c = layer.croma[:, t]
        topo = float(np.max(c))
        if topo <= 0:
            notas.append(set())
            continue
        c = c / topo
        ordem = np.argsort(c)[::-1][: int(cfg["max_notas_ativas"])]
        notas.append({int(p) for p in ordem if c[p] >= float(cfg["limiar_nota_ativa"])})
    return notas


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Trechos contíguos verdadeiros como (início, comprimento)."""
    runs, inicio = [], None
    for i, f in enumerate([*flags, False]):
        if f and inicio is None:
            inicio = i
        elif not f and inicio is not None:
            runs.append((inicio, i - inicio))
            inicio = None
    return runs


def _tempos(inicio: int, n: int) -> str:
    return f"tempo {inicio + 1}" if n == 1 else f"tempos {inicio + 1}–{inicio + n}"


def chords_in_force(notas_ancora: list[set[int]]) -> list[set[int]]:
    """Acorde vigente por tempo = notas do último tempo em que a âncora soou."""
    acorde: set[int] = set()
    acordes = []
    for ns in notas_ancora:
        acorde = ns or acorde
        acordes.append(acorde)
    return acordes


def harmony_score(layers: list[Layer], cfg: dict[str, Any]) -> tuple[float, list[str]]:
    """1 − fração de tempos em conflito SUSTENTADO (2ª menor/trítono), média entre pares.

    Com `ignorar_notas_do_acorde`, um intervalo áspero entre duas notas que pertencem ao acorde
    vigente da âncora (a primeira camada) não é conflito: a 7ª maior de um Cmaj7 contra a
    fundamental cantada, ou o trítono 3ª–7ª de um G7, são notas do acorde, não choques. É a
    distinção entre nota do acorde e nota estranha ao acorde (Aldwell & Schachter, *Harmony and
    Voice Leading*, cap. sobre acordes de sétima; Levine, *The Jazz Theory Book*, cap. 1–2).
    """
    penalizados = {int(i) for i in cfg["intervalos_penalizados"]}
    minimo = int(cfg["sustentado_minimo_tempos"])
    notas = {ly.nome: active_notes(ly, cfg) for ly in layers}
    vazio: list[set[int]] = [set() for _ in range(layers[0].n_tempos)] if layers else []
    acordes = (
        chords_in_force(notas[layers[0].nome])
        if layers and cfg.get("ignorar_notas_do_acorde", False)
        else vazio
    )
    notas_pares, explic = [], []
    for a, b in combinations(layers, 2):
        conflito: list[int | None] = []
        for na, nb, acorde in zip(notas[a.nome], notas[b.nome], acordes, strict=True):
            ics = sorted(
                {interval_class(x, y) for x in na for y in nb if not (x in acorde and y in acorde)}
                & penalizados
            )
            conflito.append(ics[0] if ics else None)
        sustentados = [r for r in _runs([c is not None for c in conflito]) if r[1] > minimo]
        fracao = sum(n for _, n in sustentados) / max(a.n_tempos, 1)
        notas_pares.append(1 - fracao)
        for inicio, n in sustentados:
            nome = NOMES_INTERVALOS[next(c for c in conflito[inicio : inicio + n] if c)]
            explic.append(f"{nome} entre {a.nome} e {b.nome}, {_tempos(inicio, n)}")
    return (float(np.mean(notas_pares)) if notas_pares else 1.0), explic


# --- Melodia ---------------------------------------------------------------------------------


def melody_score(
    layers: list[Layer], cfg_mel: dict[str, Any], cfg_harm: dict[str, Any]
) -> tuple[float, list[str]]:
    """Penaliza partes melódicas no mesmo registro (centroide a < limiar oitavas, tocando juntas);
    bonifica respostas (camadas não-âncora) pela fração das suas notas que está no acorde
    vigente da âncora (o último que ela tocou)."""
    melodicas = [ly for ly in layers if ly.melodica]
    notas = {ly.nome: active_notes(ly, cfg_harm) for ly in layers}
    limiar = float(cfg_mel["limiar_registro_oitavas"])
    separacoes, explic = [], []
    for a, b in combinations(melodicas, 2):
        juntos = [t for t in range(a.n_tempos) if notas[a.nome][t] and notas[b.nome][t]]
        if not juntos:
            separacoes.append(1.0)
            continue
        mesmo = [
            t
            for t in juntos
            if abs(np.log2(max(a.centroide[t], 1.0) / max(b.centroide[t], 1.0))) < limiar
        ]
        fracao = len(mesmo) / len(juntos)
        separacoes.append(1 - fracao)
        if mesmo:
            explic.append(
                f"{a.nome} e {b.nome} no mesmo registro em {len(mesmo)} de {len(juntos)} tempos"
            )
    base = float(np.mean(separacoes)) if separacoes else 1.0
    if not cfg_mel["bonus_resposta_em_nota_do_acorde"] or not layers:
        return base, explic

    ancora = layers[0]
    acordes = chords_in_force(notas[ancora.nome])
    fracoes = [
        len(ns & acordes[t]) / len(ns)
        for ly in melodicas
        if ly is not ancora
        for t, ns in enumerate(notas[ly.nome])
        if ns and acordes[t]
    ]
    if not fracoes:
        return base, explic
    fracao = float(np.mean(fracoes))
    if fracao < 1:
        explic.append(
            f"só {round(100 * fracao)}% das notas das respostas estão no acorde da âncora"
        )
    peso = float(cfg_mel["peso_bonus"])
    return (1 - peso) * base + peso * fracao, explic


# --- Ritmo e registro ------------------------------------------------------------------------


def rhythm_register_score(
    layers: list[Layer], cfg: dict[str, Any], cfg_harm: dict[str, Any]
) -> tuple[float, list[str]]:
    """Média entre pares de: complementaridade de ataques (1 − coincidência) e separação de
    centroide (mediana da diferença nos tempos em que as duas soam ÷ separação mínima)."""
    notas = {ly.nome: active_notes(ly, cfg_harm) for ly in layers}
    peso = float(cfg["peso_ataques"]) if cfg["bonus_ataques_complementares"] else 0.0
    sep_min = float(cfg["separacao_minima_centroide_hz"])
    pares, explic = [], []
    for a, b in combinations(layers, 2):
        if a.ataques and b.ataques:
            coincid = len(a.ataques & b.ataques) / min(len(a.ataques), len(b.ataques))
        else:
            coincid = 0.0
        juntos = [t for t in range(a.n_tempos) if notas[a.nome][t] and notas[b.nome][t]]
        if juntos:
            sep = float(np.median([abs(a.centroide[t] - b.centroide[t]) for t in juntos]))
            s_sep = min(1.0, sep / sep_min)
        else:
            sep, s_sep = float("inf"), 1.0
        pares.append(peso * (1 - coincid) + (1 - peso) * s_sep)
        if peso and coincid > 0.5:
            explic.append(
                f"{a.nome} e {b.nome} atacam juntos em {round(100 * coincid)}% dos ataques"
            )
        if s_sep < 1:
            explic.append(f"{a.nome} e {b.nome} com centroides a só {round(sep)} Hz")
    return (float(np.mean(pares)) if pares else 1.0), explic


# --- Combinação ------------------------------------------------------------------------------


def score(
    layers: list[Layer],
    tom_alvo: str | None,
    bpm_alvo: float | None,
    cfg: dict[str, Any] | None = None,
) -> ThermometerResult:
    """Nota do termômetro para um conjunto de camadas; a primeira é a âncora."""
    c = cfg or load_config("termometro")
    if not layers:
        raise ValueError("nenhuma camada")
    if len({ly.n_tempos for ly in layers}) != 1:
        raise ValueError("camadas precisam estar na mesma grade de tempos")
    outras = layers[1:]
    det: dict[str, list[str]] = {m: [] for m in MEDIDAS}
    s: dict[str, float] = {}

    tons = []
    for ly in outras:
        final = transpose_key(ly.tom, ly.semitons) if ly.tom else None
        v = key_score(final, tom_alvo, c["tom"])
        tons.append(v)
        if v < 1:
            rel = key_relation(final, tom_alvo) if final and tom_alvo else "tom desconhecido"
            det["tom"].append(f"{ly.nome} em {final or '?'} vs {tom_alvo or '?'} ({rel})")
    s["tom"] = float(np.mean(tons)) if tons else 1.0

    transp = [transposition_score(ly.semitons, c["transposicao"]) for ly in outras]
    det["transposicao"] = [
        f"{ly.nome} transposto {ly.semitons:+d} st" for ly in outras if ly.semitons
    ]
    s["transposicao"] = float(np.mean(transp)) if transp else 1.0

    tempos = []
    for ly in outras:
        if ly.bpm is None or bpm_alvo is None:
            continue
        fator, desvio = best_tempo_factor(ly.bpm, bpm_alvo, c["andamento"])
        tempos.append(tempo_score(desvio, c["andamento"]))
        if desvio > 0.005:
            modo = {1.0: "", 2.0: " (double-time)", 0.5: " (half-time)"}[fator]
            det["andamento"].append(
                f"{ly.nome} esticado {round(100 * desvio)}% ({ly.bpm:.0f}→{bpm_alvo:.0f} BPM){modo}"
            )
    s["andamento"] = float(np.mean(tempos)) if tempos else 1.0

    s["harmonia"], det["harmonia"] = harmony_score(layers, c["harmonia"])
    s["melodia"], det["melodia"] = melody_score(layers, c["melodia"], c["harmonia"])
    s["ritmo_registro"], det["ritmo_registro"] = rhythm_register_score(
        layers, c["ritmo_registro"], c["harmonia"]
    )

    pesos = {m: float(c["pesos"][m]) for m in MEDIDAS}
    nota = 100 * sum(pesos[m] * s[m] for m in MEDIDAS) / sum(pesos.values())
    explicacoes = [f"{m} {_fmt(s[m])}: {'; '.join(det[m])}" for m in MEDIDAS if det[m]]
    return ThermometerResult(nota=nota, por_medida=s, explicacoes=explicacoes, detalhes=det)


# --- Montagem de camadas a partir de áudio ---------------------------------------------------


def build_layer(
    nome: str,
    audio: np.ndarray,
    sr: int,
    beats: list[float] | np.ndarray,
    bpm: float,
    tom: str | None = None,
    bpm_original: float | None = None,
    semitons: int = 0,
    melodica: bool = True,
    cfg: dict[str, Any] | None = None,
) -> Layer:
    """Extrai os features por tempo de um áudio JÁ alinhado à grade `beats`/`bpm` da âncora."""
    c = cfg or load_config("termometro")
    passos = int(c["ritmo_registro"]["passos_por_tempo"])
    origem = float(np.asarray(beats)[0]) if len(beats) else 0.0
    ataques = analysis.onsets(audio, sr)
    idx = np.round((ataques - origem) / (60.0 / bpm) * passos).astype(int)
    return Layer(
        nome=nome,
        croma=analysis.chroma_por_tempo(audio, sr, beats),
        centroide=analysis.centroide_por_tempo(audio, sr, beats),
        rms=analysis.rms_por_tempo(audio, sr, beats),
        ataques=frozenset(int(i) for i in idx if i >= 0),
        tom=tom,
        bpm=bpm_original if bpm_original is not None else bpm,
        semitons=semitons,
        melodica=melodica,
    )
