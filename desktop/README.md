# SpeechScribe Desktop

An ordinary-user Rust/egui interface with dark surfaces, blue accents and a sidebar.
The Python engine remains the shared implementation for CLI and desktop workflows.

Activate the Python virtual environment and install SpeechScribe with the backends
you need before launching:

```bash
pip install -e ".[local,voice,live]"
cargo run --manifest-path desktop/Cargo.toml
```

The app needs a current Rust toolchain and the platform libraries required by
`eframe`/`rfd`. Linux supports X11 and Wayland, with native file dialogs through the
platform portal. It does not run as root or request privilege escalation.

The toolkit executable defaults to `speechscribe` on PATH. You may select an
absolute executable path when launching outside an activated virtual environment.
Live captions use `speechscribe-platform`, which has a separate executable field.
No command is passed through a shell. Stop requests interrupt the process group on
Unix; Windows uses `taskkill /T` to stop the selected job and its child processes.
Closing the app stops its processing job and caption-viewer process.

- **Transcribe:** choose a recording/output folder, model/device, native speaker
  labels, a translation target, and an optional extractive summary. Vulkan uses a
  separate whisper.cpp executable and GGML model; see [Vulkan setup](../docs/VULKAN.md).
- **Voice:** synthesize text, clone a permitted reference, or convert speaker identity.
- **Fine-tune:** choose a labeled dataset and matching single-speaker Tacotron2
  config/checkpoint. Training is distinct from preparing reference profiles.
- **Review transcript:** load SpeechScribe JSON, edit per-segment speaker labels,
  inspect translations, and save a new file. Existing files are not overwritten.
- **Live captions:** start a loopback viewer, open its URL, choose a device containing
  meeting audio, and start a bounded capture while using Teams or Zoom normally.

The desktop app was compiled and its argument-validation tests passed on Linux.
Native visual/accessibility acceptance and Windows/macOS execution remain to be
qualified on their target environments.
