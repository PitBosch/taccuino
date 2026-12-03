#!/bin/bash
# Rebuild the E-canary-1b-v2 exhibition candidate's runtime and fetch the model.
# Download steps need no lock; run the build step under the lock:
#   bash build_transcribe.sh fetch
#   flock ~/.cache/taccuino-bench/arena/heavy.lock bash build_transcribe.sh build
# transcribe.cpp (MIT) @ 9284cbb874e54a1672724e45836bbd86962d4c01, CPU only, GGML_NATIVE (AVX-512 on the i5-1145G7).
# Model: handy-computer/canary-1b-v2-gguf @ 692af661 (CC-BY-4.0, port of nvidia/canary-1b-v2 @ 87bc526).
set -euo pipefail
ARENA=~/.cache/taccuino-bench/arena
E=$ARENA/candidates/E-work
SHA=9284cbb874e54a1672724e45836bbd86962d4c01
case "${1:-}" in
fetch)
    mkdir -p $E/transcribe.cpp
    curl -sL https://github.com/handy-computer/transcribe.cpp/archive/$SHA.tar.gz | tar xz -C $E/transcribe.cpp --strip-components=1
    $ARENA/.venv/bin/python -I -c "from huggingface_hub import hf_hub_download as d; print(d('handy-computer/canary-1b-v2-gguf', '${QUANT:-canary-1b-v2-Q4_K_M.gguf}', revision='692af661b140183b60e44f55ad03c59e1e77d078'))"
    ;;
build)
    cmake -S $E/transcribe.cpp -B $E/build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_SHARED=ON \
        -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=ON -DGGML_NATIVE=ON
    cmake --build $E/build -j4
    ;;
*) echo "usage: $0 fetch|build"; exit 2 ;;
esac
