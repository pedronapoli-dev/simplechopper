"""Análise de áudio — M1.

- BPM, beats e downbeats: Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024)
  https://github.com/CPJKU/beat_this — API `beat_this.inference.Audio2Beats`.
- Tom: Essentia KeyExtractor (AGPL; isolado aqui para poder trocar)
  https://essentia.upf.edu/reference/std_KeyExtractor.html
- Croma, onsets, centroide espectral, RMS: librosa, sincronizados por tempo com
  `librosa.util.sync` (padrão do exemplo "beat-synchronous features" da documentação).

Funções puras: entra array, sai valor. Parâmetros vêm de config/analise.yaml.
O único estado é o cache de modelos carregados em memória e o cache em disco de `analyze_file`.
Áudio de entrada: (canais, n) ou (n,), float32, como em `audio_io`.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from simplechopper.common import audio_io
from simplechopper.common.cache import CACHE_DIR, cache_dir_for
from simplechopper.common.config import load_config, resolve_device

ANALISE_ARQUIVO = "analise.json"


@dataclass(frozen=True)
class Analysis:
    bpm: float
    beats: list[float] = field(default_factory=list)  # segundos
    downbeats: list[float] = field(default_factory=list)  # segundos
    tom: str | None = None  # ex.: "Fm"
    tom_confianca: float | None = None
    tom_baixa_confianca: bool = False
    duracao: float = 0.0  # segundos

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Analysis:
        return cls(**data)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """(canais, n) → (n,) float32 pela média dos canais."""
    a = np.asarray(audio, dtype=np.float32)
    return a.mean(axis=0) if a.ndim == 2 else a


# --- Beats, downbeats e BPM -------------------------------------------------------------------


@cache
def _beat_model(checkpoint: str, device: str, dbn: bool) -> Any:
    from beat_this.inference import Audio2Beats

    return Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=dbn)


def bpm_from_beats(beats: np.ndarray) -> float:
    """BPM pela inclinação da regressão linear tempo-do-beat × índice.

    Mais robusto que a mediana dos intervalos: o Beat This! quantiza os beats a 50 fps
    (20 ms), e a regressão sobre todos os beats dilui esse erro. Supõe andamento constante,
    que é o caso de samples e loops.
    """
    b = np.asarray(beats, dtype=np.float64)
    if len(b) < 2:
        raise ValueError("são necessários pelo menos 2 beats para estimar o BPM")
    inclinacao = np.polyfit(np.arange(len(b)), b, 1)[0]
    return float(60.0 / inclinacao)


def regularize_downbeats(beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """Força compasso constante: os downbeats viram a grade "1 a cada N beats".

    N (tempos por compasso) e a fase são a moda entre os downbeats detectados; cada downbeat
    é associado ao beat mais próximo. Corrige downbeats espúrios ou perdidos nas bordas do
    áudio e garante que toda frase tenha duração inteira em compassos (CLAUDE.md, seção 10).
    É a mesma restrição de compasso constante que o DBN do madmom impõe
    (Böck, Krebs & Widmer, ISMIR 2016), aplicada depois da detecção.
    """
    b = np.asarray(beats, dtype=np.float64)
    d = np.asarray(downbeats, dtype=np.float64)
    if len(d) < 2 or len(b) < 2:
        return d
    idx = np.unique(np.abs(b[None, :] - d[:, None]).argmin(axis=1))
    intervalos = np.diff(idx)
    if len(intervalos) == 0:
        return d
    n = int(np.bincount(intervalos).argmax())
    if n < 2:
        return d
    fase = int(np.bincount(idx % n).argmax())
    return np.asarray(b[fase::n])


def detect_beats(
    audio: np.ndarray, sr: int, cfg: dict[str, Any] | None = None
) -> tuple[float, list[float], list[float]]:
    """(bpm, beats, downbeats) em segundos, via Beat This! (`Audio2Beats`).

    Referência: https://github.com/CPJKU/beat_this#python-class
    """
    c = cfg or load_config("analise")["beats"]
    modelo = _beat_model(c["checkpoint"], resolve_device(c["device"]), bool(c["dbn"]))
    beats, downbeats = modelo(to_mono(audio), sr)
    # Descarta o beat "fantasma" no fim do loop: não há áudio depois dele.
    limite = audio_io.duration_seconds(audio, sr) - float(c["margem_final_s"])
    beats = np.asarray(beats, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)
    beats, downbeats = beats[beats < limite], downbeats[downbeats < limite]
    if c["regularizar_compasso"]:
        downbeats = regularize_downbeats(beats, downbeats)
    return bpm_from_beats(beats), beats.tolist(), downbeats.tolist()


# --- Tom ---------------------------------------------------------------------------------------


def detect_key(
    audio: np.ndarray, sr: int, cfg: dict[str, Any] | None = None
) -> tuple[str, float, bool]:
    """(tom, confiança, baixa_confiança) via Essentia KeyExtractor.

    O tom sai na notação do manifesto: "F", "Fm", "Bb", "C#m".
    Referência: https://essentia.upf.edu/reference/std_KeyExtractor.html
    """
    import essentia.standard as es

    c = cfg or load_config("analise")["tom"]
    mono = to_mono(audio)
    if sr != audio_io.SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=audio_io.SAMPLE_RATE)
    extractor = es.KeyExtractor(sampleRate=float(audio_io.SAMPLE_RATE), profileType=c["perfil"])
    nota, modo, forca = extractor(np.ascontiguousarray(mono, dtype=np.float32))
    tom = f"{nota}{'m' if modo == 'minor' else ''}"
    forca = float(forca)
    return tom, forca, forca < float(c["confianca_minima"])


# --- Features por tempo (termômetro) -----------------------------------------------------------


def _hop(hop_length: int | None) -> int:
    return int(hop_length or load_config("analise")["features"]["hop_length"])


def _sync_por_tempo(
    feature: np.ndarray, beats: list[float] | np.ndarray, sr: int, hop: int
) -> np.ndarray:
    """Agrega um feature (d, frames) em segmentos [beat_i, beat_i+1); o último vai até o fim.

    Retorna (d, n_beats). Agregação pela mediana, como em `librosa.util.sync`.
    """
    n_frames = feature.shape[-1]
    frames = librosa.time_to_frames(np.asarray(beats, dtype=np.float64), sr=sr, hop_length=hop)
    frames = np.clip(frames, 0, n_frames - 1)
    idx: list[int] = np.concatenate([frames, [n_frames]]).astype(int).tolist()
    return np.asarray(librosa.util.sync(feature, idx, aggregate=np.median, pad=False))


def chroma_por_tempo(
    audio: np.ndarray, sr: int, beats: list[float] | np.ndarray, hop_length: int | None = None
) -> np.ndarray:
    """Croma (12, n_beats), C=0 … B=11, via `librosa.feature.chroma_cqt` sincronizado por tempo."""
    hop = _hop(hop_length)
    with warnings.catch_warnings():
        # Em áudio muito curto (one-shots) as oitavas graves do CQT avisam que a janela é
        # maior que o sinal; o croma continua válido nas oitavas que cabem.
        warnings.filterwarnings("ignore", message="n_fft=.*is too large", category=UserWarning)
        croma = librosa.feature.chroma_cqt(y=to_mono(audio), sr=sr, hop_length=hop)
    return _sync_por_tempo(croma, beats, sr, hop)


def centroide_por_tempo(
    audio: np.ndarray, sr: int, beats: list[float] | np.ndarray, hop_length: int | None = None
) -> np.ndarray:
    """Centroide espectral em Hz por tempo (n_beats,), via `librosa.feature.spectral_centroid`."""
    hop = _hop(hop_length)
    cent = librosa.feature.spectral_centroid(y=to_mono(audio), sr=sr, hop_length=hop)
    return _sync_por_tempo(cent, beats, sr, hop)[0]


def rms_por_tempo(
    audio: np.ndarray, sr: int, beats: list[float] | np.ndarray, hop_length: int | None = None
) -> np.ndarray:
    """Energia RMS por tempo (n_beats,), via `librosa.feature.rms`."""
    hop = _hop(hop_length)
    rms = librosa.feature.rms(y=to_mono(audio), hop_length=hop)
    return _sync_por_tempo(rms, beats, sr, hop)[0]


def onsets(
    audio: np.ndarray, sr: int, hop_length: int | None = None, delta: float | None = None
) -> np.ndarray:
    """Instantes dos ataques em segundos, via `librosa.onset.onset_detect`.

    O pico precisa passar a média local por `delta` (config `features.onset_delta`) no
    envelope de onset sem normalização (`librosa.onset.onset_strength`, diferenças de
    espectro log-mel): sons sustentados não geram ataques falsos e o limiar não depende do volume.
    """
    hop = _hop(hop_length)
    d = float(delta if delta is not None else load_config("analise")["features"]["onset_delta"])
    env = librosa.onset.onset_strength(y=to_mono(audio), sr=sr, hop_length=hop)
    return np.asarray(
        librosa.onset.onset_detect(
            onset_envelope=env, sr=sr, hop_length=hop, units="time", normalize=False, delta=d
        )
    )


# --- Análise completa e cache ------------------------------------------------------------------


def analyze(audio: np.ndarray, sr: int, cfg: dict[str, Any] | None = None) -> Analysis:
    """BPM, beats, downbeats e tom de um áudio."""
    c = cfg or load_config("analise")
    bpm, beats, downbeats = detect_beats(audio, sr, c["beats"])
    tom, confianca, baixa = detect_key(audio, sr, c["tom"])
    return Analysis(
        bpm=bpm,
        beats=beats,
        downbeats=downbeats,
        tom=tom,
        tom_confianca=confianca,
        tom_baixa_confianca=baixa,
        duracao=audio_io.duration_seconds(audio, sr),
    )


def analyze_file(
    path: Path, cache_dir: Path = CACHE_DIR, cfg: dict[str, Any] | None = None
) -> Analysis:
    """`analyze` com cache em .cache/<sha256>/analise.json.

    O cache só vale se os parâmetros (beats, tom) forem os mesmos da execução que o gerou.
    """
    c = cfg or load_config("analise")
    params = {"beats": c["beats"], "tom": c["tom"]}
    destino = cache_dir_for(path, cache_dir) / ANALISE_ARQUIVO
    if destino.exists():
        salvo = json.loads(destino.read_text(encoding="utf-8"))
        if salvo.get("params") == params:
            return Analysis.from_dict(salvo["analise"])
    resultado = analyze(audio_io.load(path), audio_io.SAMPLE_RATE, c)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"params": params, "analise": resultado.to_dict()}, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(destino)
    return resultado
