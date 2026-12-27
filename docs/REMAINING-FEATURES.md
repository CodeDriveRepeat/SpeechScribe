# Follow-up implementation and acceptance

This follow-up starts at `e541e49`, the merge of the first local-workflow repair.

## Implemented

- Azure conversation transcription over signed 16-bit, 16 kHz mono PCM, with native
  continuous callbacks, speaker IDs, timestamps, cancellation propagation and final
  result timeouts. SDK callbacks are tested without live provider credentials.
- Teams/Zoom **local audio-device capture**, selected to match the local workflow.
  This does not join as a meeting bot. FFmpeg capture also handles a microphone or
  a supported network broadcast URL. Inputs and duration are explicit and bounded.
- A loopback caption viewer and WebSocket delivery with acknowledgments, bounded
  history, origin checks, text-only rendering and HTML response validation.
- Streaming orchestration that delivers each recognized segment, then writes final
  transcript artifacts. Interrupted local captures preserve collected results.
- Extractive summaries and execution-plan enforcement before source connection.
- Real single-speaker Tacotron2 fine-tuning with labeled recordings, strict matching
  pretrained weights, local logs, optimizer steps, saved checkpoints and a separate
  trained-model manifest/inference command. Existing reference-profile APIs remain.
- A Rust/egui desktop interface with file dialogs, processing/cancellation, voice
  tasks, fine-tuning, live captions and editable transcript speaker labels.
- Public GitHub Pages hosting from the dedicated `gh-pages` branch. Editable site
  source is retained in `website/`; the static site processes no recordings.

## Evidence

- 39 Python tests pass with loopback integration enabled. Regressions include native SDK event/timestamp handling, failed cloud and
  offline cases, capture validation, required-plan rejection, extractive-summary
  semantics, transcript preservation on interruption, atomic trained-model output,
  and CLI argument routing.
- Real loopback tests verify browser HTML content type, WebSocket broadcast and
  acknowledgments, and contiguous PCM from FFmpeg capture.
- Generated speech was streamed through the capture adapter, cached Whisper tiny,
  the WebSocket viewer, summaries and final JSON/TXT/SRT/VTT outputs. The browser
  visibly displayed `the meeting starts at 9.` and `Bring your notes.` This is a
  synthetic input acceptance check, not a real Teams/Zoom device session.
- A real CPU fine-tuning run on two duplicated synthetic examples completed one
  optimizer step. Saved model tensors differed from the pretrained checkpoint,
  and the trained artifact generated a WAV through `speak-model`. This demonstrates
  actual weight updates and inference, not useful adaptation quality.
- The Rust app compiles and its two argument safety/validation tests pass. No native
  desktop visual acceptance or cross-platform runtime qualification is claimed.
- GitHub Pages reported a successful build and its public URL was opened in the
  browser. The static page's navigation/assets work under `/SpeechScribe/`.

## Remaining acceptance and scope limits

Live Azure testing requires a configured Speech resource. No Azure account or
resource was created, and no real user audio was sent to Azure. Real local meeting
capture requires a host audio device containing the desired participants. Direct
Teams bots/Zoom RTMS deployments, SIP call establishment and WebRTC signaling are
not provided by local capture. GPU, voice likeness, long recordings and real
cross-platform audio-device acceptance remain unverified.

The earlier CI coverage job failed because overall coverage was below the existing
80% threshold while all unit tests passed. That threshold is retained. The new
regressions improve coverage, but this change does not claim that legacy CLI/voice
coverage debt or the aggregate gate has been resolved.
