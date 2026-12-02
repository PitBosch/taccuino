"""Transcription (Whisper on OpenVINO GenAI, or Parakeet / Whisper on whisper.cpp on the CPU) and diarization
(sherpa-onnx, CPU)."""
from __future__ import annotations

import gc
import re
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import os

from .config import EMBEDDING_URL, MODELS_DIR, SEGMENTATION_URL, is_native, is_parakeet, is_whisper_cpp, model_path

PARAKEET_URL = "https://huggingface.co/ggml-org/parakeet-GGUF/resolve/main/ggml-{name}.bin"
WHISPER_CPP_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"


def ensure_whisper(repo_id: str) -> str:
    if is_native(repo_id):
        return ensure_ggml(repo_id)
    p = model_path(repo_id)
    marker = p / ".taccuino-complete"
    if not marker.exists():
        from huggingface_hub import snapshot_download
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"[taccuino] downloading {repo_id} …", flush=True)
        snapshot_download(repo_id, local_dir=str(p))
        marker.touch()
    return str(p)


def ensure_ggml(repo_id: str) -> str:
    """Model in ggml format for the native library (a single file); its folder has the same marker as the
    OpenVINO models."""
    p = model_path(repo_id)
    f = p / "model.bin"
    marker = p / ".taccuino-complete"
    if not marker.exists():
        p.mkdir(parents=True, exist_ok=True)
        print(f"[taccuino] downloading {repo_id} …", flush=True)
        tmp = f.with_suffix(".part")
        name = repo_id.split("/")[-1]
        url = PARAKEET_URL.format(name=name) if is_parakeet(repo_id) else \
            WHISPER_CPP_URL.format(name=name.removeprefix("whisper-"))
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(f)
        marker.touch()
    return str(f)


def make_asr(repo_id: str, device: str, language: str | None = None, vocabulary: str = "", quiet: bool = False):
    """The right engine for the configured model: Parakeet or Whisper on whisper.cpp, or Whisper (OpenVINO)."""
    if is_parakeet(repo_id):
        return ParakeetASR(repo_id, device, language, vocabulary, quiet)
    if is_whisper_cpp(repo_id):
        return WhisperCppASR(repo_id, device, language, vocabulary, quiet)
    return ASR(repo_id, device, language, vocabulary, quiet)


def ensure_diarization_models() -> tuple[str, str]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    seg = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.int8.onnx"
    emb = MODELS_DIR / EMBEDDING_URL.rsplit("/", 1)[1]
    if not seg.exists():
        print("[taccuino] downloading the segmentation model …", flush=True)
        with tempfile.TemporaryDirectory() as tmp:  # NamedTemporaryFile cannot be reopened on Windows
            archive = Path(tmp) / "seg.tar.bz2"
            urllib.request.urlretrieve(SEGMENTATION_URL, archive)
            with tarfile.open(archive) as t:
                t.extractall(MODELS_DIR, filter="data")
    if not emb.exists():
        print("[taccuino] downloading the speaker embedding model …", flush=True)
        urllib.request.urlretrieve(EMBEDDING_URL, emb)
    return str(seg), str(emb)


def embedding_model() -> str | None:
    """Path of the speaker embedding model if already downloaded (downloads nothing: used by the live view)."""
    p = MODELS_DIR / EMBEDDING_URL.rsplit("/", 1)[1]
    return str(p) if p.exists() else None


_LANG_NAMES = {"it": "Italian", "en": "English", "fr": "French", "de": "German", "es": "Spanish"}


class ASR:
    """Whisper or Qwen3-ASR through openvino_genai.ASRPipeline (CPU/GPU/NPU)."""

    def __init__(self, repo_id: str, device: str, language: str | None = None, vocabulary: str = "",
                 quiet: bool = False):
        import openvino_genai as ov_genai
        t = time.time()
        self.path = ensure_whisper(repo_id)
        self.whisper = "whisper" in repo_id.lower()
        self.cls = ov_genai.WhisperPipeline if self.whisper else ov_genai.ASRPipeline
        self.cache = MODELS_DIR.parent / "ov_cache"  # compiled GPU/NPU kernels: the second start is much faster
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device, self.pipe = device, None
        self._open(device)
        self.language, self.vocabulary = language, vocabulary
        if not quiet:
            print(f"[taccuino] {repo_id.split('/')[-1]} on {self.device} ready in {time.time() - t:.1f}s", flush=True)

    def _open(self, device: str):
        self.pipe = None  # free the previous model before reloading it (one model in RAM)
        gc.collect()
        try:
            props = {"CACHE_DIR": str(self.cache)}
            if device.startswith("GPU"):
                # without this the driver busy-waits one core at 100% while the GPU works:
                # same speed, ~8× less CPU (2.65 s → 0.34 s per call on Iris Xe)
                props.update(GPU_QUEUE_THROTTLE="LOW", GPU_HOST_TASK_PRIORITY="LOW")
            self.pipe = self.cls(self.path, device, **props)
        except Exception:  # noqa: BLE001
            self.pipe = self.cls(self.path, device)
        self.device = device

    def transcribe(self, audio: np.ndarray) -> str:
        try:
            return self._transcribe(audio)
        except Exception as e:  # noqa: BLE001
            # device lost (e.g. DEVICE_LOST): reload the SAME model on the same device and retry, at most twice
            for attempt in (1, 2):
                print(f"[taccuino] error on {self.device} ({str(e)[:120]}): reloading and retrying ({attempt}/2)",
                      flush=True)
                time.sleep(2)
                try:
                    self._open(self.device)
                    return self._transcribe(audio)
                except Exception as e2:  # noqa: BLE001
                    e = e2
            raise e

    def _transcribe(self, audio: np.ndarray) -> str:
        kw: dict = {}
        if self.whisper:
            kw["task"] = "transcribe"
            if self.language:
                kw["language"] = f"<|{self.language}|>"
            if self.vocabulary:
                kw["initial_prompt"] = self.vocabulary
        else:
            if self.language:
                kw["language"] = _LANG_NAMES.get(self.language, self.language)
            if self.vocabulary:
                kw["context"] = self.vocabulary
        res = self.pipe.generate(audio.astype(np.float32).tolist(), **kw)
        text = res.texts[0].strip() if res.texts else ""
        text = re.sub(r"^language \w+<asr_text>", "", text).strip()  # Qwen3-ASR prefix
        if self.vocabulary and len(text.split()) >= 3 and text.lower().strip(" .,") in self.vocabulary.lower():
            return ""  # on silence/noise Whisper can repeat the prompt (the list of terms)
        return "" if _HALLU.match(text) else text


def split_quiet(x: np.ndarray, max_secs: float, sr: int = 16000) -> list[np.ndarray]:
    """Cuts the audio into pieces ≤ max_secs, each at the quietest point of its last third (so words are not split)."""
    out, n, hop = [], int(max_secs * sr), sr // 20
    while x.size > n:
        lo = int(n * 2 / 3)
        frames = x[lo:n][: (n - lo) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin((frames ** 2).mean(axis=1))) * hop + hop // 2
        out.append(x[:cut])
        x = x[cut:]
    out.append(x)
    return out


# Logit bonus for the tokens of the vocabulary terms (continuations of a term being matched get double). Not
# measured in general: chosen on real calls, see tests/test_parakeet.py and docs/reference.md.
HOTWORD_BOOST = 1.5


def parakeet_languages(language: str | None) -> str:
    """Languages Parakeet may write: the meeting's one plus English (technical terms, calls with foreigners)."""
    return ",".join(dict.fromkeys([language, "en"])) if language else ""


def hotwords(text: str) -> list[str]:
    """Terms of the vocabulary (comma or newline separated), without duplicates and without very short ones."""
    return [w for w in dict.fromkeys(t.strip() for t in re.split(r"[,\n]", text or "")) if len(w) >= 3]


class ParakeetASR:
    """Parakeet TDT 0.6B v3 on whisper.cpp on the CPU, with the encoder weights read from disk layer by layer.

    The model has no language input: it guesses the language of every sentence and sometimes gets it wrong (Portuguese
    or Swedish words in Italian speech). `languages` ("it,en") removes from the decoder the tokens of other languages,
    and `vocabulary` (names and terms, comma or newline separated) gives their tokens a bonus in the decoder, so that
    "Salesorg" wins over "Sensor". Same interface as `ASR` (`transcribe`, `vocabulary`, `device`)."""

    def __init__(self, repo_id: str, device: str = "CPU", language: str | None = None, vocabulary: str = "",
                 quiet: bool = False, threads: int = 4, languages: str | None = None):
        from . import native
        t = time.time()
        self.path = ensure_ggml(repo_id)
        self.device, self.language = "CPU", language
        if device != "CPU":
            raise RuntimeError(f"Parakeet runs on the CPU only (configured: {device})")
        self.lib = native.load()
        self.h = self.lib.tq_open(self.path.encode("utf-8"), threads, 1)
        if not self.h:
            raise RuntimeError(f"Parakeet: cannot load {self.path}")
        self.languages = parakeet_languages(language) if languages is None else languages
        if hasattr(self.lib, "tq_set_languages"):
            self.lib.tq_set_languages(self.h, self.languages.encode())
        elif not quiet:
            print("[taccuino] the Parakeet library is old (no language restriction or hotwords): "
                  "run `taccuino parakeet-build`", flush=True)
        self.vocabulary = vocabulary
        if not quiet:
            print(f"[taccuino] {repo_id.split('/')[-1]} on CPU ready in {time.time() - t:.1f}s", flush=True)

    @property
    def vocabulary(self) -> str:
        return self._vocabulary

    @vocabulary.setter
    def vocabulary(self, text: str) -> None:
        """Also called by the live transcript when the meeting's folder (and so its vocabulary) becomes known."""
        self._vocabulary = text or ""
        if getattr(self, "h", None) and hasattr(self.lib, "tq_set_hotwords"):
            words = "\n".join(hotwords(self._vocabulary))
            self.lib.tq_set_hotwords(self.h, words.encode("utf-8"), HOTWORD_BOOST if words else 0.0)

    MAX_SECS = 30.0  # longer audio is cut: activation RAM grows with duration

    def transcribe(self, audio: np.ndarray) -> str:
        x = np.ascontiguousarray(audio, dtype=np.float32)
        parts = [self._one(c) for c in split_quiet(x, self.MAX_SECS)]
        return " ".join(p for p in parts if p)

    def _one(self, x: np.ndarray) -> str:
        import ctypes
        if x.size < 1600:  # less than 0.1 s
            return ""
        r = self.lib.tq_transcribe(self.h, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(x.size))
        if r is None:
            raise RuntimeError("Parakeet: transcription failed")
        text = r.decode("utf-8", "replace").strip()
        return "" if _HALLU.match(text) else text

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.tq_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def _cpu_threads() -> int:
    """Physical cores, roughly: with hyper-threading more threads than cores make whisper.cpp slower."""
    return max(1, min(8, (os.cpu_count() or 4) // 2))


class WhisperCppASR:
    """Whisper (ggml, e.g. large-v3-turbo q8_0) on whisper.cpp on the CPU, with the encoder weights read from disk
    layer by layer (~500 MB of RAM instead of ~1.1 GB). Accurate, but every call encodes a 30 s window: on a laptop
    CPU it takes tens of seconds per sentence. Same interface as `ASR`."""

    def __init__(self, repo_id: str, device: str = "CPU", language: str | None = None, vocabulary: str = "",
                 quiet: bool = False, threads: int = 0):
        from . import native
        t = time.time()
        if device != "CPU":
            raise RuntimeError(f"Whisper on whisper.cpp runs on the CPU only (configured: {device})")
        self.path = ensure_ggml(repo_id)
        self.device, self.language, self.vocabulary = "CPU", language, vocabulary
        self.lib = native.load()
        self.h = self.lib.tw_open(self.path.encode("utf-8"), threads or _cpu_threads(), 1)
        if not self.h:
            raise RuntimeError(f"Whisper: cannot load {self.path}")
        if not quiet:
            print(f"[taccuino] {repo_id.split('/')[-1]} on CPU ready in {time.time() - t:.1f}s", flush=True)

    def transcribe(self, audio: np.ndarray) -> str:
        import ctypes
        x = np.ascontiguousarray(audio, dtype=np.float32)
        if x.size < 1600:  # less than 0.1 s
            return ""
        lang = (self.language or "").encode("utf-8")
        # no initial prompt: with the vocabulary as prompt Whisper skipped the first sentence of a real clip;
        # the vocabulary is used by Haiku when it reviews the text, as with Parakeet
        r = self.lib.tw_transcribe(self.h, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(x.size), lang, b"")
        if r is None:
            raise RuntimeError("Whisper: transcription failed")
        text = r.decode("utf-8", "replace").strip()
        return "" if _HALLU.match(text) else text

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.tw_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


# Typical phrases Whisper hallucinates on silence/noise (Italian and English)
_HALLU = re.compile(r"^(sottotitoli.*|sottotitolato.*|grazie (a tutti )?per (la visione|l'attenzione).*|"
                    r"thank you\.?|thanks for watching.*|[.…\s]*|♪+|you\.?)$", re.I)


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


class Diarizer:
    def __init__(self, num_speakers=-1, threshold=0.6):
        import sherpa_onnx
        seg, emb = ensure_diarization_models()
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg), num_threads=4),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=4),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers, threshold=threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        if not cfg.validate():
            raise RuntimeError("invalid diarization configuration")
        self.sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)

    def __call__(self, x: np.ndarray) -> list[Turn]:
        res = self.sd.process(np.ascontiguousarray(x, dtype=np.float32)).sort_by_start_time()
        return [Turn(r.start, r.end, r.speaker) for r in res]
