"""Parakeet on whisper.cpp: building the native library (`taccuino parakeet-build`) and loading it with ctypes.

The library is built from the official whisper.cpp sources, at the commit pinned in `native/whisper.cpp.commit`,
with the patch `native/whisper.cpp-parakeet-stream.patch`, which adds:
  - encoder weight streaming: the large matrices of each layer are read from the file while the previous layer
    is being computed (2 slots of ~14 MB in RAM instead of ~330 MB);
  - `taccuino-asr`, a library with a few C functions (tq_open, tq_transcribe, tq_close, tq_set_languages,
    tq_set_hotwords) called from Python;
  - language restriction and hotword boosting in the decoder (the model cannot be told the language).
Requires git, cmake and a C++ compiler (g++ on Linux, Visual Studio Build Tools on Windows). CPU with AVX2/AVX512.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import platforms
from .config import MODELS_DIR

WHISPER_CPP_URL = "https://github.com/ggml-org/whisper.cpp"
NATIVE_SRC = Path(__file__).resolve().parent.parent / "native"
BUILD_ROOT = MODELS_DIR.parent / "native"


def lib_path() -> Path:
    if env := os.environ.get("TACCUINO_ASR_LIB"):
        return Path(env)
    return BUILD_ROOT / platforms.native_lib_name


def _run(*cmd: str, cwd: Path | None = None) -> None:
    print("[taccuino] $", " ".join(cmd), flush=True)
    subprocess.run(list(cmd), cwd=cwd, check=True)


def build(jobs: int = 0) -> Path:
    """Fetches whisper.cpp at the pinned commit, applies the patch and builds the library. Returns its path."""
    for exe in ("git", "cmake"):
        if not shutil.which(exe):
            sys.exit(f"{exe} is missing. Install: {platforms.build_hint}")
    commit = (NATIVE_SRC / "whisper.cpp.commit").read_text().strip()
    patch = NATIVE_SRC / "whisper.cpp-parakeet-stream.patch"
    src = BUILD_ROOT / "whisper.cpp"
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").exists():
        _run("git", "init", "-q", str(src))
        _run("git", "remote", "add", "origin", WHISPER_CPP_URL, cwd=src)
    _run("git", "fetch", "-q", "--depth", "1", "origin", commit, cwd=src)
    _run("git", "checkout", "-q", "-f", commit, cwd=src)
    _run("git", "clean", "-q", "-fdx", "-e", "build", cwd=src)
    _run("git", "apply", "--whitespace=nowarn", str(patch), cwd=src)
    bdir = src / "build"
    # single library: ggml and parakeet linked statically into taccuino-asr; no GPU (the CPU is used)
    _run("cmake", "-S", str(src), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
         "-DGGML_VULKAN=OFF", "-DGGML_CUDA=OFF", "-DGGML_CCACHE=OFF", "-DWHISPER_BUILD_TESTS=OFF",
         "-DWHISPER_BUILD_SERVER=OFF", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON")
    _run("cmake", "--build", str(bdir), "--config", "Release", "--target", "taccuino-asr",
         "-j", str(jobs or os.cpu_count() or 4))
    found = sorted(bdir.rglob(platforms.native_lib_name), key=lambda p: p.stat().st_mtime)
    if not found:
        sys.exit(f"Build finished but {platforms.native_lib_name} was not found in {bdir}")
    out = BUILD_ROOT / platforms.native_lib_name
    shutil.copy2(found[-1], out)
    print(f"[taccuino] Parakeet library ready: {out}", flush=True)
    return out


def load(path: Path | None = None) -> ctypes.CDLL:
    p = path or lib_path()
    if not p.exists():
        raise RuntimeError(f"Parakeet library not found ({p}): run `taccuino parakeet-build`")
    lib = ctypes.CDLL(str(p))
    lib.tq_open.restype = ctypes.c_void_p
    lib.tq_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.tq_transcribe.restype = ctypes.c_char_p
    lib.tq_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.tq_close.restype = None
    lib.tq_close.argtypes = [ctypes.c_void_p]
    # language restriction and hotwords: absent in libraries built before they existed (taccuino parakeet-build)
    if hasattr(lib, "tq_set_languages"):
        lib.tq_set_languages.restype = ctypes.c_int
        lib.tq_set_languages.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.tq_set_hotwords.restype = ctypes.c_int
        lib.tq_set_hotwords.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
    return lib
