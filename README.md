# SpeechScribe

An MIT-licensed Python toolkit for local transcription, speaker-aware transcripts,
caption exports, text translation, and voice workflows.

**Development preview.** The local workflows below are implemented on this branch.
See [review and validation](docs/REVIEW.md) for the original defects, test evidence,
and remaining work. This is a CLI/package project; it does not include a desktop GUI.

## What is available

- File transcription with faster-whisper on CPU or CUDA, language detection, and
  Whisper's translation of speech into English.
- Batch processing of audio/video files supported by FFmpeg.
- TXT, SRT, VTT, JSON, CSV and Markdown exports through `speechscribe`.
- Native VibeVoice ASR speaker IDs and timestamps, exposed with `--diarize`.
- Local Marian text translation for available language-pair models. Each target
  gets separate caption/transcript exports; JSON preserves source translations.
- Coqui TTS, reference-based YourTTS cloning, and FreeVC speaker conversion.
- Reusable reference voice profiles. These **do not fine-tune model weights**.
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

## Remaining work

Teams/Zoom capture, live-caption transport, SIP/WebRTC/broadcast ingestion, Azure
ASR, summarization, a desktop GUI, and model-weight fine-tuning are unfinished.
The registry includes planned Azure capabilities; listing them does not make an
Azure ASR adapter executable. Plan validation is a separate API and is not yet an
enforced policy gate in the orchestrator. Do not treat the platform as a validated
enterprise governance or air-gap solution.

Publishing queues, thumbnails, cloud-folder watching and social-platform uploads
are outside this project's scope. See [scope](docs/SCOPE.md).

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

The regular suite uses test doubles for heavy models and real FFmpeg checks where
available. It does not download models or require cloud credentials. See the
[review](docs/REVIEW.md) for separately recorded real CPU smoke tests.

## License and acknowledgments

[MIT License](LICENSE). Built on OpenAI Whisper/faster-whisper, Microsoft VibeVoice,
Coqui TTS/YourTTS/FreeVC, Hugging Face Transformers/Marian, and FFmpeg. Their licenses
and model terms apply independently.
