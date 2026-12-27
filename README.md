# SpeechScribe

An MIT-licensed Python toolkit for local transcription, speaker-aware transcripts,
caption exports, text translation, live capture, and voice workflows.

Project site: [SpeechScribe on GitHub Pages](https://codedriverepeat.github.io/SpeechScribe/).

**Development preview.** The local workflows below are implemented on this branch.
See [review and validation](docs/REVIEW.md) for the original defects, test evidence,
and qualification boundaries. The Python CLI/package is accompanied by an optional
[Rust/egui desktop application](desktop/README.md).

## What is available

- File transcription with faster-whisper on CPU or CUDA, language detection, and
  Whisper's translation of speech into English.
- Batch processing of audio/video files supported by FFmpeg.
- TXT, SRT, VTT, JSON, CSV and Markdown exports through `speechscribe`.
- Native VibeVoice ASR speaker IDs and timestamps, exposed with `--diarize`.
- Local Marian text translation for available language-pair models. Each target
  gets separate caption/transcript exports; JSON preserves source translations.
- Coqui TTS, reference-based YourTTS cloning, and FreeVC speaker conversion.
- Reusable reference voice profiles, plus real single-speaker Tacotron2 fine-tuning
  from labeled recordings through a separate training command.
- Local Teams/Zoom audio-device capture, chunked Whisper captions, Azure continuous
  conversation transcription, and an acknowledged WebSocket caption viewer.
- Extractive summaries and enforced pipeline-plan validation before opening sources.
- A profile-based platform CLI with JSON, TXT, SRT and VTT file delivery.

Models and runtimes must be downloaded before offline operation. Cloud voice
engines require their own connectivity and credentials. Backend availability is
not a guarantee of transcript accuracy, voice likeness, latency or studio quality.

## Install

Use Python **3.10+** and FFmpeg/FFprobe on your PATH. Some Coqui models also require
`espeak-ng`. Install the native tools using your operating system's package manager.

```bash
git clone https://github.com/CodeDriveRepeat/SpeechScribe.git
cd SpeechScribe
python -m venv .venv
```

Activate the environment:

- Linux/macOS: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Then install the core transcription tools:

```bash
pip install -e .
```

Add only the backends you need:

```bash
# Marian translation and VibeVoice ASR
pip install -e ".[local]"

# Coqui synthesis, YourTTS cloning and FreeVC conversion
pip install -e ".[voice]"
```

The voice extra uses maintained `coqui-tts`, which provides the `TTS` import.
Do not install the old `TTS` distribution in the same environment. Install the
appropriate PyTorch/torchaudio runtime for your hardware before adding heavy extras.
VibeVoice ASR uses `microsoft/VibeVoice-ASR-HF` and needs a compatible Transformers
release and sufficient memory. GPU performance and platform compatibility must be
qualified separately. Model licenses are separate from this project's MIT license.

## Transcribe and export

```bash
speechscribe transcribe recording.mp3
speechscribe transcribe recording.mp4 --model small --device cpu
speechscribe transcribe recording.mp3 --formats txt --formats srt --formats json
speechscribe batch ./recordings --recursive --output-dir ./transcripts

# Whisper speech translation into English
speechscribe transcribe recording.mp3 --translate

# Text translation into French; uses a supported Marian language-pair model
speechscribe transcribe recording.mp3 --target-language fr --formats srt --formats json

# Speaker-aware VibeVoice transcription and optional translation
speechscribe transcribe meeting.wav --diarize --language en --target-language fr --formats json --formats srt
speechscribe batch ./meetings --diarize --language en --formats json

# Cache-only mode, after an online run has prepared the selected models
speechscribe transcribe recording.mp3 --local-files-only
```

For GPU transcription without CUDA, select `--device vulkan` with a local
whisper.cpp executable and GGML model. See [Vulkan setup and backend limits](docs/VULKAN.md).


For VibeVoice translation, supply `--language` because its parsed output does not
provide a per-segment source language. `--translate` is Whisper-specific; use
`--target-language en` for VibeVoice instead. `--diarize` selects VibeVoice rather
than inventing speaker labels for Whisper. Speaker IDs do not identify real people.

Marian only supports published language pairs. Unknown codes, unavailable models,
and segments exceeding the model's length limit fail explicitly. First online use
prepares safetensors weights in the Hugging Face cache for later cache-only use.
No pickle fallback is enabled. Set `HF_HOME` before starting if you need to relocate
that cache. Translation models can require hundreds of megabytes per pair.

Translated exports use a language suffix, for example `recording_transcript.fr.srt`.
Repeat `--target-language` for multiple targets. `--formats` must also be repeated.
JSON retains speaker IDs and translation maps. Legacy text/subtitle exports do not
add speaker names to the displayed text.

## Voice workflows

```bash
speechscribe speak "The meeting starts at nine." --output speech.wav
speechscribe clone-voice reference.wav "A new sentence." --output cloned.wav
speechscribe convert-voice source.wav reference.wav --engine freevc --output converted.wav

# Prepare reusable reference audio, not a fine-tuned neural model
speechscribe prepare-voice ./samples --output voice_models/my_voice --quality high
speechscribe speak "A new sentence." --voice my_voice --output reused.wav
```

Use recordings you have permission to use. Cloning never falls back to an unrelated
speaker if its backend fails. FreeVC requires WAV output and preserves existing
output if inference fails. The legacy `so_vits_svc` and `rvc` options are retained
but report unavailable; neither is implemented. The `train-voice`,
`train-voice-enhanced` and `trained-voices` names remain for compatibility with
reference-profile workflows. Emotion/prosody flags are backend-dependent and are
not a guarantee of emotional expression or naturalness.

## Fine-tune model weights

`prepare-voice` continues to prepare reference profiles. To actually update neural
model weights, supply a compatible **single-speaker Tacotron2** config/checkpoint
and a transcribed LJSpeech-style dataset:

```text
my_dataset/
  metadata.csv
  wavs/
    sample001.wav
    sample002.wav
```

Each metadata row is `sample001|original text|normalized text`. WAVs must be mono,
16-bit PCM at the pretrained model's sample rate. Two samples are sufficient for
a smoke test, not a useful voice model. Use a representative labeled dataset for
quality evaluation. Keep output separate from your dataset and pretrained files.

```bash
speechscribe fine-tune-voice ./my_dataset --config-path /path/to/config.json --checkpoint /path/to/model.pth --output ./my_trained_model --epochs 10
speechscribe speak-model ./my_trained_model "A sentence to synthesize." --output trained.wav
```

The trainer restores matching weights strictly, runs optimizer steps, and registers
`model.json` only after a checkpoint is saved. Reference profiles and trained-model
artifacts remain distinct. Training uses local TensorBoard logging. Only load
checkpoints you trust. Other architectures are not accepted by this training path.

## Live meetings and captions

Live Teams/Zoom support captures an **explicitly selected audio device** while you
participate in the normal meeting app. It does not join meetings as an SDK bot or
call Teams/Zoom service APIs. Choose a loopback/mixed device that includes the
participants you intend to capture; a microphone alone usually misses remote
participants. Capture only meetings you are permitted to record.

```bash
pip install -e ".[live]"

# Start a local viewer, then open http://127.0.0.1:8765
speechscribe-platform caption-server

# In a second terminal, on Linux with PulseAudio/PipeWire-Pulse:
# use `pactl list short sources` to find the actual device name.
speechscribe-platform process local_live_captions teams --audio-device "YOUR_MONITOR_SOURCE" --capture-format pulse --duration 60 --output-dir ./captions --live-captions ws://127.0.0.1:8765
```

Use source type `zoom` for a Zoom meeting, `microphone` for another local capture,
or `broadcast` with `--capture-format url` for a supported FFmpeg network audio
URL. Windows uses `dshow`; macOS uses `avfoundation`. Device names and loopback
availability depend on the host. The app does not install or configure audio drivers.
Duration is bounded (default 60 seconds). Ctrl+C saves collected transcript segments
with `interrupted: true`, then exits with an interrupt status.

Whisper produces **chunked** live output with a three-second input window plus
inference time. Chunk boundaries can split words; this is not a subsecond streaming
model and does not provide stable cross-chunk speaker identities. The caption
viewer is loopback-only and keeps recent captions in memory. Its WebSocket protocol
accepts `type: transcript`, `session_id`, and a `segments` array, and acknowledges
accepted packets. Final file exports contain the complete collected transcript.

For Azure's native continuous conversation transcription:

```bash
pip install -e ".[azure,live]"
# Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in your environment.
speechscribe-platform process enterprise_meeting_live teams --environment azure --asr-engine azure_speech --azure-language en-US --audio-device "YOUR_MONITOR_SOURCE" --capture-format pulse --duration 60 --output-dir ./captions --live-captions ws://127.0.0.1:8765
```

Azure receives audio when this cloud backend is explicitly selected and may incur
provider charges. Cloud speech is rejected in offline/local pipeline plans. Azure
recognition locales (e.g. `en-US`) are separate from two-letter translation language
codes. Service cancellation, unknown required speaker IDs, feed failures and final
result timeouts are surfaced as errors. Live Azure acceptance requires your own
Speech resource; no subscription was provisioned by this project.

## Summaries and desktop review

```bash
speechscribe transcribe meeting.wav --summarize --formats json --formats md
cargo run --manifest-path desktop/Cargo.toml
```

Summaries select original sentences; they do not invent action items or decisions.
They are exported as a separate `_summary.md` artifact. The desktop app provides
transcription, voice tasks, fine-tuning, live captions, and JSON transcript review.
You can edit per-segment speaker labels, inspect translations, and save a new copy.
It starts the installed CLI as your ordinary user and shows processing activity.

## Platform API and CLI

```bash
speechscribe-platform list-profiles
speechscribe-platform recommend local_analyst_workbench
speechscribe-platform process local_analyst_workbench file --file-path meeting.wav --output-dir ./analysis --language en --target-language fr
```

The local/offline analysis profiles require native diarization and select VibeVoice.
The original `speechscribe transcribe` command remains the smaller Whisper path.
Platform delivery failures raise an error; ingestion/ASR failures do not produce a
successful empty job. Legitimately silent audio may produce an empty transcript.

```python
from speechscribe import transcribe_audio, batch_transcribe

segments, metadata = transcribe_audio("recording.wav", model="small", device="cpu")
results = batch_transcribe(["first.wav", "second.wav"], model="small")
```

## Validation and integration boundaries

Pipeline plans are validated before source connection/model loading. Required
stages, execution mode, engine/profile compatibility, stage ordering, resource
limits and environment restrictions are checked. These software checks do not
establish organizational compliance, latency guarantees, or air-gap certification.

Local capture and the caption transport are implemented. Direct Teams bots, Zoom
RTMS service deployments, SIP call setup, and WebRTC signaling are separate
integrations and are not implemented by the local-device adapters. Broadcast
support is limited to audio sources FFmpeg can open. Real Windows/macOS loopback
capture, live Azure service behavior, GPU acceleration, long recordings and voice
quality still require target-environment qualification. The test suite uses SDK
callback doubles for cloud behavior; no live Azure credentials are bundled.

Publishing queues, thumbnails, cloud-folder watching and social-platform uploads
are outside this project's scope. See [scope](docs/SCOPE.md).

## Web console and plugins

The optional React console provides streaming Ollama chat, microphone transcription,
chat export, plugin discovery, health checks, and per-plugin settings. The API and
plugins live in the same `src/speechscribe` package as the speech engine.

```bash
pip install -e .
uvicorn speechscribe.api.main:app --host 127.0.0.1 --port 8000

# In another terminal:
cd web
npm ci
npm run dev
```

Open `http://localhost:5173`. API documentation is at `http://127.0.0.1:8000/docs`.
Ollama must be running and have the selected chat model available. Settings are
validated against each plugin's schema. Install `.[local]` for SpeechT5's optional
local dependencies. Heavy models load only when their backend is used.

See [Quick Start](QUICKSTART.md), [plugin documentation](src/speechscribe/plugins/builtin/README.md),
and the [Docker guide](DOCKER_DEPLOYMENT.md) for the console-specific workflows.

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

The regular suite uses test doubles for heavy models and real FFmpeg checks where
available. Run loopback integration tests with `SPEECHSCRIBE_NETWORK_TESTS=1 pytest tests/`
after installing the `live` extra. The Rust app has separate `cargo test` checks. It does not download models or require cloud credentials. See the
[review](docs/REVIEW.md) for separately recorded real CPU smoke tests.

## License and acknowledgments

[MIT License](LICENSE). Built on OpenAI Whisper/faster-whisper, Microsoft VibeVoice,
Coqui TTS/YourTTS/FreeVC, Hugging Face Transformers/Marian, and FFmpeg. Their licenses
and model terms apply independently.
