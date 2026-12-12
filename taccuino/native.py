"""Parakeet and Whisper on whisper.cpp: installing the native library and loading it with ctypes.

`install()` downloads the prebuilt library from the GitHub release that matches these sources (built by
`.github/workflows/native.yml`, one per OS and SIMD level) and falls back to building it (`taccuino parakeet-build`).

The library is built from the official whisper.cpp sources, at the commit pinned in `native/whisper.cpp.commit`,
with the patch `native/whisper.cpp-taccuino.patch`, which adds:
  - encoder weight streaming for Parakeet and Whisper: the large matrices of each layer are read from the file while
    the previous layer is being computed (2 slots of one layer in RAM instead of the whole encoder);
  - `taccuino-asr`, a library of plain C functions called from Python: tq_* (Parakeet), tw_* (Whisper),
    tq_version;
  - language restriction and hotword boosting in the Parakeet decoder (the model cannot be told the language).
Building requires git, cmake and a C++ compiler (g++ on Linux, Visual Studio Build Tools on Windows). CPU with
AVX2/AVX512.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import platforms
from .config import MODELS_DIR

WHISPER_CPP_URL = "https://github.com/ggml-org/whisper.cpp"
RELEASES_URL = "https://github.com/PitBosch/taccuino/releases/download"
# a checkout (editable install) has native/ next to the package; a wheel carries a copy (setup.py)
NATIVE_SRC = next((p for p in (Path(__file__).resolve().parent.parent / "native",
                               Path(__file__).resolve().parent / "native_src") if (p / "whisper.cpp.commit").exists()),
                  Path(__file__).resolve().parent / "native_src")
BUILD_ROOT = MODELS_DIR.parent / "native"


def lib_path() -> Path:
    if env := os.environ.get("TACCUINO_ASR_LIB"):
        return Path(env)
    return BUILD_ROOT / platforms.native_lib_name


def _run(*cmd: str, cwd: Path | None = None) -> None:
    print("[taccuino] $", " ".join(cmd), flush=True)
    subprocess.run(list(cmd), cwd=cwd, check=True)


def _replace(new: Path, out: Path) -> None:
    """Copies the built library over the installed one. On Windows a DLL loaded by a running process (daemon,
    live worker, console) cannot be overwritten, but it can be renamed: the old file is moved aside and the running
    processes keep using it until they restart."""
    for old in out.parent.glob(out.name + ".old*"):
        try:
            old.unlink()
        except OSError:
            pass  # still loaded by some process: removed at a later build
    try:
        shutil.copy2(new, out)
    except PermissionError:
        aside = out.with_name(f"{out.name}.old{int(time.time())}")
        out.rename(aside)
        shutil.copy2(new, out)
        print("[taccuino] the old library is still in use: restart Taccuino (taccuino quit, then "
              "taccuino install-service) to load the new one", flush=True)


def source_id() -> str:
    """Identifies the library's sources (pinned commit + patch, line endings normalised): the prebuilt library is
    published in the release `native-<source_id>`, so a checkout only downloads a library built from its own sources.
    The portable build flags are part of it, so changing them publishes a new release."""
    h = hashlib.sha256(repr((PORTABLE_FLAGS, PORTABLE_OS_FLAGS, SIMD_FLAGS)).encode())  # new flags, new release
    for name in ("whisper.cpp.commit", "whisper.cpp-taccuino.patch"):
        h.update((NATIVE_SRC / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def asset_name(simd: str) -> str:
    """File name of a prebuilt library in the release, e.g. taccuino-asr-linux-x64-avx2.so."""
    return f"taccuino-asr-{platforms.native_platform}-{simd}{Path(platforms.native_lib_name).suffix}"


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def download() -> str:
    """Installs the prebuilt library for this OS and CPU. Returns "" on success, otherwise why it was not possible."""
    simd = platforms.cpu_simd()
    if not simd:
        return "no prebuilt library for this CPU (x86-64 with AVX2 needed)"
    base = f"{RELEASES_URL}/native-{source_id()}"
    name = asset_name(simd)
    try:
        sums = dict(reversed(line.split()) for line in _fetch(f"{base}/SHA256SUMS").decode().splitlines() if line)
        data = _fetch(f"{base}/{name}")
    except OSError as e:  # urllib errors are OSErrors: offline, or no release for these sources yet
        return f"cannot download {name} ({e})"
    if sums.get(name) != hashlib.sha256(data).hexdigest():
        return f"{name}: checksum mismatch, not installed"
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    out = BUILD_ROOT / platforms.native_lib_name
    # never load the library from a temporary file: on Windows a loaded DLL cannot be deleted, so cleaning up the
    # temporary copy would fail; the checksum vouches for the bytes, the version check runs on the installed file
    tmp = BUILD_ROOT / f"{name}.download"
    tmp.write_bytes(data)
    try:
        _replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    if (problem := lib_status(out)):
        return f"the downloaded library is {problem}"
    print(f"[taccuino] native library downloaded ({name})", flush=True)
    return ""


def install() -> Path:
    """Downloads the prebuilt library or, when that is not possible, builds it."""
    if not (why := download()):
        return lib_path()
    print(f"[taccuino] {why}: building the library instead", flush=True)
    return build()


# portable builds for the releases: no -march=native, no OpenMP (libgomp/vcomp would be one more DLL to ship), C/C++
# runtime linked statically
PORTABLE_FLAGS = ["-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON",
                  "-DGGML_F16C=ON"]
PORTABLE_OS_FLAGS = {"win": ["-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"],
                     "linux": ["-DCMAKE_SHARED_LINKER_FLAGS=-static-libstdc++ -static-libgcc"]}
SIMD_FLAGS = {"avx2": [], "avx512": ["-DGGML_AVX512=ON"]}


def build(jobs: int = 0, portable: str = "") -> Path:
    """Fetches whisper.cpp at the pinned commit, applies the patch and builds the library. Returns its path.
    `portable` ("avx2" or "avx512") builds for any CPU with that SIMD level instead of this machine's CPU."""
    for exe in ("git", "cmake"):
        if not shutil.which(exe):
            sys.exit(f"{exe} is missing. Install: {platforms.build_hint}")
    commit = (NATIVE_SRC / "whisper.cpp.commit").read_text().strip()
    patch = NATIVE_SRC / "whisper.cpp-taccuino.patch"
    src = BUILD_ROOT / "whisper.cpp"
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").exists():
        _run("git", "init", "-q", str(src))
        _run("git", "remote", "add", "origin", WHISPER_CPP_URL, cwd=src)
    _run("git", "fetch", "-q", "--depth", "1", "origin", commit, cwd=src)
    _run("git", "checkout", "-q", "-f", commit, cwd=src)
    _run("git", "clean", "-q", "-fdx", "-e", "build*", cwd=src)
    _run("git", "apply", "--whitespace=nowarn", str(patch), cwd=src)
    bdir = src / (f"build-{portable}" if portable else "build")  # own CMake cache: the flags differ
    # single library: ggml and parakeet linked statically into taccuino-asr; no GPU (the CPU is used)
    _run("cmake", "-S", str(src), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
         "-DGGML_VULKAN=OFF", "-DGGML_CUDA=OFF", "-DGGML_CCACHE=OFF", "-DWHISPER_BUILD_TESTS=OFF",
         "-DWHISPER_BUILD_SERVER=OFF", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
         *(PORTABLE_FLAGS + PORTABLE_OS_FLAGS["win" if platforms.IS_WIN else "linux"] + SIMD_FLAGS[portable]
           if portable else []))
    _run("cmake", "--build", str(bdir), "--config", "Release", "--target", "taccuino-asr",
         "-j", str(jobs or os.cpu_count() or 4))
    found = sorted(bdir.rglob(platforms.native_lib_name), key=lambda p: p.stat().st_mtime)
    if not found:
        sys.exit(f"Build finished but {platforms.native_lib_name} was not found in {bdir}")
    out = BUILD_ROOT / platforms.native_lib_name
    _replace(found[-1], out)
    print(f"[taccuino] native library (Parakeet + Whisper on CPU) ready: {out}", flush=True)
    return out


LIB_VERSION = 3  # must match tq_version() in the patch: 2 = Parakeet + Whisper, 3 = + Parakeet languages and hotwords


def lib_status(path: Path | None = None) -> str:
    """"" if the library is there and up to date, otherwise what to do."""
    p = path or lib_path()
    if not p.exists():
        return f"not found ({p}): run `taccuino download`"
    try:
        lib = ctypes.CDLL(str(p))
        version = lib.tq_version() if hasattr(lib, "tq_version") else 1
    except OSError as e:
        return f"cannot be loaded ({e}): run `taccuino download`"
    if version < LIB_VERSION:
        return f"outdated (version {version}, needed {LIB_VERSION}): run `taccuino download`"
    return ""


def load(path: Path | None = None) -> ctypes.CDLL:
    p = path or lib_path()
    if (problem := lib_status(p)):
        raise RuntimeError(f"Native library {problem}")
    lib = ctypes.CDLL(str(p))
    lib.tq_open.restype = ctypes.c_void_p
    lib.tq_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.tq_transcribe.restype = ctypes.c_char_p
    lib.tq_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.tq_close.restype = None
    lib.tq_close.argtypes = [ctypes.c_void_p]
    lib.tq_set_languages.restype = ctypes.c_int
    lib.tq_set_languages.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.tq_set_hotwords.restype = ctypes.c_int
    lib.tq_set_hotwords.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
    lib.tw_open.restype = ctypes.c_void_p
    lib.tw_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.tw_transcribe.restype = ctypes.c_char_p
    lib.tw_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                  ctypes.c_char_p, ctypes.c_char_p]
    lib.tw_close.restype = None
    lib.tw_close.argtypes = [ctypes.c_void_p]
    return lib
