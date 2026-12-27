# Vulkan transcription

SpeechScribe can transcribe locally on CPU, CUDA, or Vulkan. CPU/CUDA use
faster-whisper by default. Selecting Vulkan uses the optional **whisper.cpp**
backend with a local GGML model. Models stay on your machine; SpeechScribe does
not download a model when running this backend.

## Install the runtime

Install CMake, a C/C++ compiler, Vulkan development headers/loader and `glslc`
(from your Vulkan SDK or distribution packages), plus your GPU's Vulkan driver.
Use [whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6),
the version used to validate this adapter:

```bash
git clone --branch v1.9.6 --depth 1 https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target whisper-cli -j 2 --config Release
bash models/download-ggml-model.sh tiny.en
```

The last step downloads model weights and requires internet access. Choose a
multilingual model such as `tiny` or `base` for non-English recordings or Whisper's
translation to English. The `.en` models only support English. On Windows the
executable may be under `build/bin/Release/whisper-cli.exe`.

## Transcribe

Install SpeechScribe normally, then supply the runtime and GGML model paths:

```bash
speechscribe transcribe recording.wav --device vulkan \
  --whisper-cpp-binary /path/to/whisper.cpp/build/bin/whisper-cli \
  --whisper-cpp-model /path/to/whisper.cpp/models/ggml-tiny.en.bin
```

The same options work with `speechscribe batch`. Device and model/runtime paths
are saved in the CLI configuration. `--device cpu` selects the usual CPU backend;
`--asr-engine whisper_cpp --device cpu` explicitly runs whisper.cpp on CPU.
Existing TXT, SRT, VTT, JSON, CSV, Markdown, summary and translated exports remain
available. `--translate` uses a multilingual Whisper model to produce English.

For chunked live captions, explicitly select the backend on the live profile:

```bash
speechscribe-platform process local_live_captions teams \
  --audio-device YOUR_MONITOR_SOURCE --capture-format pulse --duration 60 \
  --asr-engine whisper_cpp --device vulkan \
  --whisper-cpp-binary /path/to/whisper-cli \
  --whisper-cpp-model /path/to/ggml-base.bin --output-dir ./captions
```

Each live chunk starts a CLI process and reloads the model; latency depends on
model and hardware. Words can be split at chunk boundaries. Azure continuous ASR
remains available where continuous recognition is needed.

In the desktop **Transcribe** page, choose `vulkan` in **Compute**, then select
**GGML Whisper model** and **whisper-cli executable**. The GGML file determines
model size. In the web console, open the Whisper plugin settings, choose Vulkan,
and set the GGML model path on the API server's machine. The API uses
`whisper-cli` on its PATH, or the server administrator can set
`SPEECHSCRIBE_WHISPER_CPP_BINARY` before starting the API. Executable paths
are not accepted through web plugin settings.

## Backend boundaries

Vulkan here accelerates **Whisper transcription**, including Whisper's optional
translation to English. It does not provide VibeVoice speaker labels, voice
synthesis, voice cloning, FreeVC conversion, Tacotron2 training or Marian
translation acceleration. Marian uses CPU when the transcription device is
Vulkan. `--diarize` requires VibeVoice with a compatible device instead.

A Vulkan request fails if the runtime does not report initializing a Vulkan
backend. A CPU-only whisper.cpp build or missing driver cannot silently report
Vulkan success. Upstream's Vulkan diagnostics identify the selected GPU. To
select one among several GPUs, use whisper.cpp's `GGML_VK_VISIBLE_DEVICES`
environment variable before launching SpeechScribe.

The adapter was exercised with a generated speech recording on an NVIDIA RTX
4090 and Intel UHD Graphics 770 through Vulkan. Automated tests cover command
arguments, offsets, output
validation, failure cleanup, CPU fallback rejection, CLI/plugin routing and
streaming. Other drivers and platforms require validation on their target GPUs.
