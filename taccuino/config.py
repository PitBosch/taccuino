"""Settings and paths.

ASR profiles:
  - "parakeet"   : Parakeet on whisper.cpp, CPU, encoder weights streamed from disk (~200–300 MB of RAM; the default)
  - "xe"         : Whisper via OpenVINO on an Intel Iris Xe / Arc iGPU (~1-2 GB of RAM; the alternative)
  - "whisper-cpu": Whisper large-v3-turbo on whisper.cpp, CPU, encoder weights streamed from disk (~500 MB of RAM);
                   accurate but slow on a laptop CPU (17-60 s per 30 s window measured on an i5-1145G7)
  - "npu"     : Whisper on an Intel Core Ultra NPU: transcription does not use the GPU
  - "cpu"     : Whisper small on the CPU
Diarization always runs on the CPU (sherpa-onnx, lightweight).
Summaries are written by a coding-agent harness (`llm`): Claude Code with Haiku by default, see llm.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import platforms

DATA_DIR = Path(os.environ.get("TACCUINO_HOME", platforms.data_dir()))
MODELS_DIR = DATA_DIR / "models"
MEETINGS_DIR = DATA_DIR / "meetings"
CONFIG_PATH = DATA_DIR / "config.json"
STATE_PATH = DATA_DIR / "state.json"
CONTROL_PATH = DATA_DIR / "control"
PAUSE_PATH = DATA_DIR / "pause.json"
WAKE_PATH = DATA_DIR / "wake.json"  # last wake-word event (read by the tray)

ASR_PROFILES = {
    "parakeet": ("ggml-org/parakeet-tdt-0.6b-v3-q4_0", "CPU"),  # whisper.cpp, weights read from disk: ~200–300 MB of RAM
    "whisper-cpu": ("ggerganov/whisper-large-v3-turbo-q8_0", "CPU"),  # whisper.cpp, weights read from disk: ~500 MB
    "xe": ("OpenVINO/whisper-large-v3-turbo-int8-ov", "GPU"),
    "npu": ("OpenVINO/whisper-large-v3-turbo-int8-ov", "NPU"),
    "cpu": ("OpenVINO/whisper-small-int8-ov", "CPU"),
}

# Models picked by `taccuino setup --model` (real Hugging Face repos). Whisper ones from most accurate to lightest.
# RAM was not measured for all of them: only parakeet-q4 (~200–300 MB) and turbo-int8 (~1-2 GB with the model loaded).
ASR_MODELS = {
    "parakeet-q4": "ggml-org/parakeet-tdt-0.6b-v3-q4_0",  # not Whisper: Parakeet on whisper.cpp (CPU)
    "turbo-q8-cpu": "ggerganov/whisper-large-v3-turbo-q8_0",  # Whisper on whisper.cpp (CPU), not OpenVINO
    "turbo-int8": "OpenVINO/whisper-large-v3-turbo-int8-ov",
    "turbo-int4": "OpenVINO/whisper-large-v3-turbo-int4-ov",
    "small-int8": "OpenVINO/whisper-small-int8-ov",
    "small-int4": "OpenVINO/whisper-small-int4-ov",
    "base-int8": "OpenVINO/whisper-base-int8-ov",
}

SEGMENTATION_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
                    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMBEDDING_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
                 "wespeaker_en_voxceleb_resnet34_LM.onnx")


def _default_output_dir() -> str:
    for home in platforms.documents_roots():
        for name in ("Documenti", "Documents"):
            if (home / name).is_dir():
                return str(home / name / "Taccuino")
    return str(Path.home() / "Taccuino")


@dataclass
class Settings:
    profile: str = "parakeet"
    # None = automatic detection; "it" / "en" to force the language
    language: str | None = "it"
    mic_source: str = "default"
    system_source: str = "@DEFAULT_MONITOR@"
    output_dir: str = field(default_factory=_default_output_dir)
    # archive subfolders where Claude must never file notes (e.g. a vault's service folders)
    exclude_folders: list = field(default_factory=list)

    # --- automatic meeting detection ---
    auto_detect: bool = True
    # tray icon started by the daemon (listening/recording/paused, Pause/Skip/Resume menu): Windows, and Linux desktops
    # with a StatusNotifierItem host (KDE, XFCE, GNOME with the AppIndicator extension)
    tray: bool = True
    # apps that keep the microphone open but are not meetings (binary name or application.name)
    ignore_apps: list = field(default_factory=lambda: ["ffmpeg", "pw-record", "parecord", "arecord",
                                                       "easyeffects", "obs", "speech-dispatcher"])
    start_delay: float = 5.0    # seconds of microphone in use before starting
    stop_delay: float = 20.0    # seconds of free microphone before closing
    min_meeting_seconds: float = 60.0  # shorter recordings are discarded

    # --- diarization ---
    num_speakers: int = -1        # -1 = automatic
    cluster_threshold: float = 0.6  # higher = fewer speakers

    # --- the coding-agent harness that writes notes (see llm.py and docs/reference.md#harness) ---
    summarize: bool = True
    llm: str = "claude"              # claude | codex | gemini | opencode | custom
    llm_command: list = field(default_factory=list)  # llm=custom: argv, prompt on stdin, answer on stdout
    llm_model: str = ""              # overrides the preset's model ("" = Haiku for Claude, the harness's own otherwise)
    llm_bin: str = ""                # path of the codex/gemini/opencode executable ("" = found on PATH)
    llm_extra_prompt: str = ""       # extra instructions (e.g. "always write in English"); falls back to claude_extra_prompt
    claude_bin: str = field(default_factory=lambda: shutil.which("claude") or str(
        Path.home() / ".local/bin" / platforms.claude_exe_name))
    claude_extra_prompt: str = ""    # older name of llm_extra_prompt, still read

    # --- during the call ---
    live_transcribe: bool = True     # streaming transcription during the call (separate process)
    live_clean_seconds: float = 900.0  # how often Haiku corrects the transcribed lines (0 = only at the end)
    live_notes_minutes: float = 15.0  # every how many minutes Claude adds notes to the meeting note (0 = never)
    # at the end of the call: False = note from the live transcript (fast, no GPU); True = re-transcribe everything
    # with diarization (separate speakers, more accurate, a few minutes of GPU)
    final_transcribe: bool = False
    # distinct voices on the Call channel in the live view ("Call A", "Call B", …; Haiku names them when the text says)
    live_speakers: bool = True
    # minimum cosine similarity to call two lines "the same voice" (higher = more voices); calibrate on real calls
    speaker_threshold: float = 0.55
    # wake words: a silent notification when a remote participant says one of them (your name, a project…);
    # case, accents and punctuation are ignored. Empty = off. Same word again only after the cooldown.
    wake_words: list = field(default_factory=list)
    wake_cooldown_seconds: float = 120.0

    # --- Jira (through Claude Code's Atlassian connector) ---
    jira_project: str = ""          # project key (empty = your personal project)
    jira_issue_type: str = "Task"
    jira_mcp: str = ""              # connector name in `claude mcp list` (empty = found automatically)
    jira_url: str = ""              # Atlassian site, only if you have more than one

    keep_audio_days: int = 14  # 0 = delete the audio after processing

    # --- several meetings in one recording (back-to-back calls, microphone never released) ---
    auto_split: bool = True        # at the end of a recording Haiku checks whether it holds several meetings and splits it
    split_min_minutes: float = 40.0  # below this length no check is made (it costs a Haiku call)

    # --- transcription ---
    asr_model: str | None = None  # overrides the profile's model (Hugging Face repo)
    vocabulary: str = ""  # recurring names/terms written by hand, e.g. "Kubernetes, Grafana"; added to the vault ones
    vault_path: str = ""  # Obsidian vault used for the vocabulary (empty = found automatically)
    vocab_refresh_days: float = 7.0  # every how many days the daemon rebuilds the vocabulary (0 = never)

    # --- updates and diagnostics (see docs/reference.md#updates-and-diagnostics) ---
    # once a day the console asks GitHub for the latest release (a plain read: nothing about you is sent)
    check_updates: bool = True
    # where `taccuino send-diagnostic` sends a report, only when you run it and confirm ("" = the project's default;
    # "off" = never send, only save the zip)
    diagnostics_dsn: str = ""

    @property
    def asr(self) -> tuple[str, str]:
        model, device = ASR_PROFILES[self.profile]
        return self.asr_model or model, device


def load_settings() -> Settings:
    s = Settings()
    if CONFIG_PATH.exists():
        for k, v in json.loads(CONFIG_PATH.read_text()).items():
            if hasattr(s, k):
                setattr(s, k, v)
    if env := os.environ.get("TACCUINO_PROFILE"):
        s.profile = env
    if s.profile not in ASR_PROFILES:
        raise SystemExit(f"Unknown profile {s.profile!r}. Available: {', '.join(ASR_PROFILES)}")
    return s


def save_settings(s: Settings) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(asdict(s), indent=2))


def is_parakeet(repo_id: str) -> bool:
    return repo_id.split("/")[-1].startswith("parakeet")


def is_whisper_cpp(repo_id: str) -> bool:
    """Whisper in ggml format, run by our whisper.cpp library (not by OpenVINO)."""
    return repo_id.startswith("ggerganov/whisper")


def is_native(repo_id: str) -> bool:
    """Models run by the native library built with `taccuino parakeet-build` (Parakeet or Whisper on the CPU)."""
    return is_parakeet(repo_id) or is_whisper_cpp(repo_id)


INSTALL_URL = "https://raw.githubusercontent.com/PitBosch/taccuino/master/install"


def whisper_available() -> bool:
    """True if the optional `whisper` extra (OpenVINO GenAI) is installed."""
    import importlib.util
    try:
        return all(importlib.util.find_spec(m) for m in ("openvino", "openvino_genai"))
    except (ImportError, ValueError):
        return False


def whisper_install_hint() -> str:
    """The exact command that installs the `whisper` extra in the way Taccuino itself was installed."""
    if (Path(sys.prefix) / "uv-receipt.toml").exists():  # installed by install.sh / install.ps1 (uv tool)
        if platforms.IS_WIN:
            return (f'$env:TACCUINO_WHISPER = 1; powershell -ExecutionPolicy ByPass -c '
                    f'"irm {INSTALL_URL}.ps1 | iex"')
        return f"curl -LsSf {INSTALL_URL}.sh | TACCUINO_WHISPER=1 sh"
    return 'pip install "taccuino[whisper]"  (from a checkout: pip install -e ".[whisper]")'


def require_whisper(what: str = "This") -> None:
    """Exits with a clear message when the `whisper` extra is missing."""
    if not whisper_available():
        raise SystemExit(f"{what} needs OpenVINO (Whisper on Intel GPU/NPU/CPU), which is not installed by default "
                         f"(it is several hundred MB).\nInstall the whisper extra: {whisper_install_hint()}")


def model_path(repo_id: str) -> Path:
    return MODELS_DIR / repo_id.split("/")[-1]
