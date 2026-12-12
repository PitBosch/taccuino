# Third-party notices

Taccuino itself is released under the [MIT license](LICENSE). It uses, builds or downloads the third-party software
and models listed below. **None of them is redistributed in this repository**: the Python packages are installed by
`pip`, and the models are downloaded by the user at setup time (`taccuino setup --download`, `taccuino download`) from the
sources listed here. The only binaries we distribute are the prebuilt native libraries in the GitHub releases named
`native-…` (whisper.cpp + ggml + our patch, built by `.github/workflows/native.yml`), with whisper.cpp's license file
next to them; `taccuino parakeet-build` builds the same library from source instead. Each one stays under its own license; if you redistribute any of them (for example a bundle
with the models inside), you must follow that license.

Licenses were checked on 2026-11-29 against the primary source (the project's LICENSE file on GitHub, the Hugging
Face model card, or the package metadata on PyPI, as linked). Licenses can change: check the source before
redistributing.

## Source code built into the native library (prebuilt in the releases, or built on the user's machine)

| component | license | source |
|---|---|---|
| whisper.cpp (pinned commit in `native/whisper.cpp.commit`), including the bundled ggml library | MIT, "Copyright (c) 2023-2026 The ggml authors" | [github.com/ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp/blob/master/LICENSE), [github.com/ggml-org/ggml](https://github.com/ggml-org/ggml/blob/master/LICENSE) |

`native/whisper.cpp-taccuino.patch` (including the `examples/taccuino-asr/` library it adds) is a derivative
work of whisper.cpp. It is distributed under the MIT license, and the whisper.cpp copyright notice above applies to
the parts derived from it.

## Python packages (installed by pip, see `pyproject.toml`)

| package | license | source |
|---|---|---|
| openvino-genai (optional extra `whisper`) | Apache-2.0 | [github.com/openvinotoolkit/openvino.genai](https://github.com/openvinotoolkit/openvino.genai/blob/master/LICENSE) |
| openvino (dependency of openvino-genai) | Apache-2.0 (ships its own third-party list, `licensing/runtime-third-party-programs.txt`) | [github.com/openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE) |
| openvino-tokenizers, openvino-telemetry (dependencies of openvino-genai) | Apache-2.0 | [github.com/openvinotoolkit/openvino_tokenizers](https://github.com/openvinotoolkit/openvino_tokenizers), PyPI metadata |
| sherpa-onnx (and sherpa-onnx-core) | Apache-2.0 | [github.com/k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE) |
| ONNX Runtime (shared library inside the sherpa-onnx wheel) | MIT (PyPI metadata of `onnxruntime`) | [pypi.org/project/onnxruntime](https://pypi.org/project/onnxruntime/), [onnxruntime.ai](https://onnxruntime.ai) |
| huggingface_hub | Apache-2.0 | [github.com/huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |
| numpy | BSD-3-Clause (plus 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) | [github.com/numpy/numpy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| prompt_toolkit | BSD-3-Clause | [github.com/prompt-toolkit/python-prompt-toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit/blob/main/LICENSE) |
| soundcard (Windows only) | BSD-3-Clause | [github.com/bastibe/SoundCard](https://github.com/bastibe/SoundCard/blob/master/LICENSE) |

## ffmpeg (downloaded on the user's machine by the Windows installer)

Taccuino calls `ffmpeg` and `ffprobe` as external programs. `install.ps1` downloads, on the user's machine and only if
there is no ffmpeg in PATH, a portable **LGPL** build from the [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds)
releases into `%LOCALAPPDATA%\taccuino\ffmpeg`, after checking its SHA-256 against the `checksums.sha256` published
next to it, together with the license file of the archive. FFmpeg is licensed under the LGPL 2.1 or later
([ffmpeg.org/legal.html](https://ffmpeg.org/legal.html)); it is not part of this repository or of our releases. On Linux
`install.sh` does not download it: it tells the user to install it with the distribution's package manager.

## Models (downloaded by the user at setup time)

| model | used for | license | source |
|---|---|---|---|
| Parakeet TDT 0.6B v3 (NVIDIA) | original model of the default ASR engine | **CC-BY-4.0** | [huggingface.co/nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) |
| ggml-org/parakeet-GGUF (`ggml-parakeet-tdt-0.6b-v3-q4_0.bin`) | GGUF/ggml conversion of the model above, the file Taccuino downloads | MIT (as stated on its model card) | [huggingface.co/ggml-org/parakeet-GGUF](https://huggingface.co/ggml-org/parakeet-GGUF) |
| OpenVINO/whisper-large-v3-turbo-int8-ov, -int4-ov | Whisper profiles (`turbo-int8`, `turbo-int4`) | MIT | [huggingface.co/OpenVINO/whisper-large-v3-turbo-int8-ov](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-int8-ov), [-int4-ov](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-int4-ov) |
| OpenVINO/whisper-small-int8-ov, -int4-ov, OpenVINO/whisper-base-int8-ov | lighter Whisper models (`small-int8`, `small-int4`, `base-int8`, profile `cpu`) | Apache-2.0 | [whisper-small-int8-ov](https://huggingface.co/OpenVINO/whisper-small-int8-ov), [whisper-small-int4-ov](https://huggingface.co/OpenVINO/whisper-small-int4-ov), [whisper-base-int8-ov](https://huggingface.co/OpenVINO/whisper-base-int8-ov) |
| OpenAI Whisper (original models of the OpenVINO conversions) | — | large-v3-turbo: MIT; small, base: Apache-2.0 | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), [openai/whisper-small](https://huggingface.co/openai/whisper-small), [openai/whisper-base](https://huggingface.co/openai/whisper-base) |
| sherpa-onnx-pyannote-segmentation-3-0 (sherpa-onnx release `speaker-segmentation-models`) | speaker segmentation (diarization, only with `final_transcribe`) | conversion of pyannote/segmentation-3.0, which is **MIT** | [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models), [huggingface.co/pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) |
| wespeaker_en_voxceleb_resnet34_LM.onnx (sherpa-onnx release `speaker-recongition-models`) | speaker embeddings ("Call A/B…" voices, diarization) | **CC-BY-4.0** (the WeSpeaker VoxCeleb models follow the VoxCeleb dataset license) | [huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM), [WeSpeaker pretrained models](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md), [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |

The sherpa-onnx release of the speaker models says that each model keeps the license of its original repository,
hence the licenses above are those of pyannote/segmentation-3.0 and of the WeSpeaker model. pyannote/segmentation-3.0
on Hugging Face is gated (its conditions must be accepted to download it from there); Taccuino downloads the
sherpa-onnx conversion from GitHub instead.

### Attribution

CC-BY-4.0 requires credit to the authors, a link to the license and an indication of changes when the model is
shared or adapted. Taccuino does not redistribute the models, but if you do:

- **Parakeet TDT 0.6B v3** by NVIDIA, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
  converted to ggml/GGUF and quantized (q4_0) by ggml-org. The ggml-org conversion's card states MIT, but it is
  derived from a CC-BY-4.0 model: keep the NVIDIA attribution.
- **WeSpeaker ResNet34 VoxCeleb (LM)** by the WeSpeaker project, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); exported to ONNX by the sherpa-onnx project.

The MIT and Apache-2.0 licenses ask that the copyright and license notices be kept with copies of the software or
models; Apache-2.0 also asks to keep the NOTICE file, if any.

## External programs and services (not bundled, installed by the user)

| program | license | source |
|---|---|---|
| FFmpeg (`ffmpeg`, `ffprobe`) | LGPL-2.1-or-later; GPL-2.0-or-later when built with `--enable-gpl` (many distribution builds are) | [github.com/FFmpeg/FFmpeg](https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md), [ffmpeg.org/legal.html](https://ffmpeg.org/legal.html) |
| Claude Code (`claude`) | proprietary, Anthropic's terms of service; needs a Claude account | [claude.com/claude-code](https://claude.com/claude-code) |

Taccuino only runs these as separate programs; it does not link them or ship them.
