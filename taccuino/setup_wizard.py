"""Diagnostics and guided configuration, identical on Linux and Windows.

  taccuino doctor                    checks everything read-only (ASR engine, RAM, ffmpeg, LLM harness, models, audio…)
  taccuino setup [options]           proposes profile and model for this machine and writes the configuration

`setup` changes nothing you already set, except what you ask for with the options. Without a terminal
(e.g. launched by a coding agent) `--yes` is required.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from . import llm, platforms
from .config import (ASR_MODELS, ASR_PROFILES, CONFIG_PATH, DATA_DIR, is_native, is_whisper_cpp, load_settings,
                     model_path, require_whisper, save_settings, whisper_available, whisper_install_hint)

# Heuristic thresholds for Whisper, NOT measured: the only measured figure is turbo-int8 ≈ 1-2 GB of resident RAM.
# Check with `python scripts/bench_asr.py` before trusting a smaller model.
RAM_FOR_TURBO_INT8 = 12.0
RAM_FOR_TURBO_INT4 = 8.0


def ov_devices() -> list[str]:
    try:
        import openvino as ov
        return list(ov.Core().available_devices)
    except Exception:  # noqa: BLE001
        return []


def recommend(ram_gb: float) -> tuple[str, str, str]:
    """(profile, model key, reason). Parakeet is the default on every machine: ~200–300 MB of RAM, faster than Whisper on
    the GPU, and on real calls (Windows, after the capture fix) its transcript is as good. It also leaves the GPU to
    the call app (Teams uses it).

    `recommend_whisper` is the choice for `--profile xe|cpu`. The NPU is never picked automatically: it is unstable
    in long calls (ZE_RESULT_ERROR_DEVICE_LOST seen twice on a Core Ultra 7 155H, cause not confirmed)."""
    return ("parakeet", "parakeet-q4",
            f"Parakeet on the CPU: ~200–300 MB of RAM ({ram_gb:.0f} GB of RAM on this machine)")


def recommend_whisper(ram_gb: float, devices: list[str]) -> tuple[str, str, str]:
    """(profile, model key, reason) when Whisper is asked for (`--profile xe|cpu`)."""
    if not any(d.startswith("GPU") for d in devices):
        return "cpu", "small-int8", "no Intel GPU found: the CPU with a small model"
    if ram_gb >= RAM_FOR_TURBO_INT8:
        return "xe", "turbo-int8", f"GPU found and {ram_gb:.0f} GB of RAM: most accurate model"
    if ram_gb >= RAM_FOR_TURBO_INT4:
        return "xe", "turbo-int4", f"GPU found and only {ram_gb:.0f} GB of RAM: int4 version (to be checked with the benchmark)"
    return "xe", "small-int8", f"GPU found and only {ram_gb:.0f} GB of RAM: small model"


def doctor() -> int:
    """Prints the state of every requirement; returns the number of blocking problems."""
    from .vocab import find_vault
    s = load_settings()
    bad = 0

    def line(ok: bool | None, what: str, detail: str = ""):
        nonlocal bad
        bad += ok is False
        print(f"{'✓' if ok else ('✗' if ok is False else '·')} {what}" + (f": {detail}" if detail else ""))

    line(sys.version_info >= (3, 10), "Python ≥ 3.10", sys.version.split()[0])
    line(True, "system", "Windows" if platforms.IS_WIN else "Linux")
    model, device = s.asr
    devs = ov_devices()
    # OpenVINO is required only by Whisper; with Parakeet it is just informative
    if devs:
        line(True, "OpenVINO", ", ".join(devs))
    else:
        line(None if is_native(model) else False, "OpenVINO (optional, only for Whisper on Intel GPU/NPU)",
             "installed, no device found" if whisper_available() else
             f"not installed: install the whisper extra: {whisper_install_hint()}")
    ram = platforms.total_ram_gb()
    line(ram > 0 or None, "RAM", f"{ram:.1f} GB")
    for exe in ("ffmpeg", "ffprobe"):
        line(bool(shutil.which(exe)), exe, shutil.which(exe) or platforms.ffmpeg_hint or "to be installed")
    try:
        ver, exe = llm.version(s), llm.executable(s)
    except RuntimeError as e:
        ver, exe = "", str(e)
    what = f"{llm.LABELS.get(s.llm, s.llm)} (notes, titles, folders)"
    if (s.llm or "claude") == "custom":
        line(bool(s.llm_command and shutil.which(s.llm_command[0])), what, " ".join(s.llm_command) or exe)
    elif ver:
        line(True, what, f"{ver} [llm = {s.llm}]")
    else:
        others = llm.detect()
        hint = (f"; found instead: {', '.join(others)} (taccuino setup --llm NAME)" if others else
                "; no harness is installed: transcription still works, but there will be no notes")
        line(False, what, f"not found ({exe}){hint}")
    if s.llm != "claude" and (s.llm or "") in llm.PRESETS and not llm.can_read_dir(s):
        line(None, "folder choice", "no file access for this harness: it picks from the folder list in the prompt; Jira is Claude-only")
    have = (model_path(model) / ".taccuino-complete").exists()
    line(have, f"model {model.split('/')[-1]} on {device}", "downloaded" if have else "to download: taccuino download")
    if is_native(model):
        from .native import lib_path, lib_status
        problem = lib_status()
        line(not problem, "native library (whisper.cpp)", str(lib_path()) if not problem else
             f"{problem} (needs {platforms.build_hint})")
    if device != "CPU" and devs:
        line(any(d.startswith(device) for d in devs), f"device {device} present")
    out = Path(s.output_dir).expanduser()
    line(out.is_dir() or None, "notes folder", f"{out}{'' if out.is_dir() else ' (will be created)'}")
    vault = find_vault(s)
    line(None, "Obsidian vault for the vocabulary", str(vault) if vault else "not found (optional)")
    if platforms.IS_WIN and not sys.flags.utf8_mode:
        line(None, "PYTHONUTF8", "not set in this shell: `setx PYTHONUTF8 1` and reopen the terminal")
    from .cli import _state
    st = _state()
    line(None, "daemon", "running" if st else "not running (taccuino install-service)")
    print()
    print(platforms.list_audio_devices().strip()[:1500])
    return bad


WHISPER_CPU_NOTE = """
Note on the whisper-cpu profile: every call encodes a 30 s window on the CPU (17-60 s on a 4-core laptop,
measured). If the live transcript falls behind during a call, transcribe only at the end:
  taccuino config live_transcribe false
  taccuino config final_transcribe true"""


CONSENT_REMINDER = (
    "Reminder: Taccuino records the other participants too: tell them and follow local law (consent, GDPR) and your\n"
    "employer's rules. Audio stays on this PC; transcript text goes to the provider of your LLM harness (Anthropic for Claude Code). See README.md."
)


def setup(yes: bool = False, output_dir: str = "", model: str = "", profile: str = "", download: bool = False,
          service: bool = False, with_diarization: bool = False, language: str = "", llm_name: str = "") -> None:
    from .vocab import find_vault
    s = load_settings()
    raw = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    devs, ram = ov_devices(), platforms.total_ram_gb()
    rec_profile, rec_model, why = recommend(ram)
    if profile and profile != "parakeet" and not model:  # Whisper asked for: pick the model for this machine
        if profile in ("xe", "cpu"):
            _, rec_model, why = recommend_whisper(ram, devs)
            rec_profile = profile
        else:
            rec_model = ASR_PROFILES.get(profile, ("",))[0]
        rec_model = rec_model if rec_model in ASR_MODELS else None
    new_profile = profile or (None if "profile" in raw else rec_profile)
    new_model_key = model or (None if "asr_model" in raw or ("profile" in raw and not profile) else rec_model)
    if model and model not in ASR_MODELS:
        sys.exit(f"Unknown model {model!r}. Available: {', '.join(ASR_MODELS)}")
    if new_profile and new_profile not in ASR_PROFILES:
        sys.exit(f"Unknown profile {new_profile!r}. Available: {', '.join(ASR_PROFILES)}")
    asked = ASR_MODELS.get(model) if model else ASR_PROFILES.get(profile, ("",))[0] if profile else ""
    if asked and not is_native(asked):  # an OpenVINO model was asked for explicitly
        require_whisper(f"The {profile or model} profile/model")

    changes: dict = {}
    if new_profile:
        changes["profile"] = new_profile
    if new_model_key:
        repo = ASR_MODELS[new_model_key]
        default_for_profile = ASR_PROFILES[new_profile or s.profile][0]
        changes["asr_model"] = None if repo == default_for_profile else repo
    if output_dir:
        changes["output_dir"] = output_dir
    if language:
        changes["language"] = None if language == "auto" else language
    elif not raw and (lang := platforms.system_language()) and lang != s.language:
        changes["language"] = lang  # first install: the language of the system, not the built-in "it"
    found = llm.detect()
    if llm_name:
        if llm_name not in llm.CHOICES:
            sys.exit(f"Unknown harness {llm_name!r}. Available: {', '.join(llm.CHOICES)}")
        changes["llm"] = llm_name
    elif "llm" not in raw and (best := llm.pick(found)) and best != s.llm:
        changes["llm"] = best  # Claude Code if installed, else the first harness found
    vault = find_vault(s)
    if vault and "vault_path" not in raw:
        changes["vault_path"] = str(vault)  # only for the vocabulary; notes go where you say (--output-dir)

    print(f"Machine: {'Windows' if platforms.IS_WIN else 'Linux'}, {ram:.1f} GB of RAM, OpenVINO devices: "
          f"{', '.join(devs) or 'none'}")
    print(f"Recommended: profile {rec_profile}, model {rec_model} — {why}")
    print("LLM harnesses found: " + (", ".join(f"{n} ({p})" for n, p in found.items()) or
          "none (transcription still works, but there will be no notes until you install one)"))
    print("Configuration changes:" if changes else "No configuration changes.")
    for k, v in changes.items():
        print(f"  {k} = {v!r}")
    if changes and not yes:
        try:
            answer = input("Apply? [Y/n] ") if sys.stdin.isatty() else None
        except EOFError:  # on Windows NUL looks like a "tty" but cannot be read
            answer = None
        if answer is None:
            sys.exit("\nWithout a terminal --yes is required to apply.")
        if answer.strip().lower() in ("n", "no"):
            sys.exit("Cancelled.")
    if changes:
        for k, v in changes.items():
            setattr(s, k, v)
        save_settings(s)
        print(f"Configuration saved in {CONFIG_PATH}")

    s = load_settings()
    if download:
        from .engines import ensure_diarization_models, ensure_whisper
        if is_native(s.asr[0]):
            from .native import install, lib_status
            if lib_status():  # missing or older than this version of Taccuino
                install()
        print(ensure_whisper(s.asr[0]))
        if with_diarization:
            print(*ensure_diarization_models(), sep="\n")
    if service:
        platforms.install_service()
    if is_whisper_cpp(s.asr[0]):
        print(WHISPER_CPU_NOTE)
    print(f"\nData in {DATA_DIR}. Final check: taccuino doctor")
    print(CONSENT_REMINDER)
