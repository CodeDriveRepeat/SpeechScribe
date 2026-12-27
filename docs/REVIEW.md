# SpeechScribe review and local-workflow repairs

This document records the initial repair. See [the follow-up implementation and
acceptance](REMAINING-FEATURES.md) for the current feature status.

Reviewed 2026-12-27 against main commit
`98f5503959ad6d64066fa9d63c73268f232af43e`.

## Verdict before repair

The README overstated readiness. Both CLI entry points and normal package imports
were blocked before inference. Conversion could report success without converting
speaker identity, and several platform stages were placeholders.

## Findings and disposition

| Priority | Finding on reviewed main | Local-workflow repair |
| --- | --- | --- |
| P0 | `core.py` collided with `core/`; `__init__.py` imported missing public functions. `pytest` failed collection and `python -m speechscribe --help` failed. | Move legacy implementation to `transcription.py`; re-export public classes/functions through the compatibility package. |
| P1 | Platform passed `Config.__dict__` while audio conversion expected Config methods. Settings were nested incorrectly and MP3 conversion failed. | Pass actual settings and use the common `get` interface in the audio processor. |
| P1 | `voice_synthesis.py` So-VITS-SVC/RVC branches copied the source and ignored the target voice. | Replace with a FreeVC adapter; unsupported legacy backends remain unavailable. Conversion preserves existing output on failure. |
| P1 | Translation inserted the original text with a placeholder prefix; diarization assigned all unlabeled speech to one speaker. | Marian runs real local text translation. Native VibeVoice labels are required instead of fabricated identities. Export translated artifacts separately. |
| P1 | Cloning could silently switch to a stock speaker when YourTTS failed. | Fail on cloning errors and preserve the reference-based YourTTS path. Reuse this path for saved reference profiles. |
| P1 | ASR/ingestion/delivery errors could be logged while the caller still reported completion. | Propagate failures; always disconnect adapters; retain legitimate empty results for silence. Export failures are errors. Batch exits nonzero when any file fails. |
| P1 | WAV input bypassed normalization; converted files used sibling paths and FFmpeg overwrite mode, risking existing recordings. | Normalize noncanonical WAVs into owned temporary files; prevent source overwrite; only clean up owned files. |
| P2 | Voice "training" prepared samples and JSON without training weights. | Label artifacts as reference profiles and expose `prepare-voice` aliases. Fine-tuning remains unimplemented. |
| P2 | All providers/heavy runtimes were mandatory; CI targeted the deleted top-level `speechscribe/` path. | Split optional local/voice/cloud extras and run core tests from the installed src-layout package on Python 3.10–3.12. |
| P2 | New PyAV 19 broke faster-whisper 1.2.1's `metadata_errors` argument during actual inference. | Constrain PyAV to `<17`; smoke-tested with 16.1.0. |
| P2 | Marian's original checkpoint format was not loadable under current safe PyTorch defaults; Hub-converted weights were not resolved offline. | Require safetensors and prepare a local standard model snapshot atomically for offline reuse. No unsafe pickle fallback. |

## Validation

- Original main: test collection and CLI startup failed with `ImportError` for
  `batch_transcribe` from `speechscribe.core`.
- Five isolated reproduction checks confirmed the import collision, dict-config
  failure, copied-source conversion, missing Azure ASR implementation, and fake
  translation before editing.
- Core regression suite: 22 tests passed on Python 3.12.14. Checks include package/CLI compatibility, native speaker preservation,
  translated exports, error propagation, source preservation, atomic FreeVC output,
  and cloning failure behavior. Heavy-model adapter checks use test doubles.
- Real FFmpeg: a 44.1 kHz stereo WAV normalized to 16 kHz mono PCM; the source
  remained byte-for-byte unchanged and only generated temporary audio was removed.
- Real Whisper tiny CPU inference: generated one-second silence produced all six
  export formats. This verifies execution and exports, **not speech accuracy**.
- Real Marian CPU inference: `Hello, how are you?` produced
  `Bonjour, comment allez-vous ?` with `Helsinki-NLP/opus-mt-en-fr`. A second process
  using `HF_HUB_OFFLINE=1` and `local_files_only=True` also succeeded after snapshot
  preparation. Other language pairs require independent qualification.

- Real Coqui CPU synthesis with `tts_models/en/ljspeech/tacotron2-DDC` produced
  a WAV for an original test sentence. Whisper tiny then transcribed it as
  `the meeting starts at 9. Please bring your notes.` and Marian translated it
  into French in cache-only mode. This is one synthetic-speech smoke case, not an
  accuracy benchmark.
- Real FreeVC CPU inference and YourTTS reference synthesis produced nonempty WAVs
  using that generated recording. FreeVC used the same synthetic source as its
  target reference; this verifies backend execution, not transfer to another
  person's voice. No speaker-likeness claim is established.
- Flake8 with repository settings, dependency compatibility, and JavaScript syntax
  checks passed locally. Hosted CI results are separate.
- Site: desktop/mobile layout and output tabs, keyboard navigation, copy commands,
  and FAQ behavior were checked in the browser. The site processes no recordings.

## Remaining boundaries

Teams/Zoom capture and live-caption transport are explicit stubs. Azure ASR is in
the registry but has no executable adapter. Summarization, SIP/WebRTC/broadcast
sources, desktop GUI and neural model fine-tuning are not implemented. The
PlanValidator API is not wired into orchestration; its README example also passed
a recommendation dict where a PipelinePlan was expected. The revised README does
not claim policy enforcement.

No production, air-gap, end-user Windows/macOS, GPU, multi-hour recording, model
quality benchmark, or cloud-provider acceptance is established by these checks.
VibeVoice native diarization and voice likeness require real model/audio acceptance
beyond adapter tests. Provider APIs outside the selected local scope were not
modernized. Emotion and naturalness claims were narrowed rather than asserted.
