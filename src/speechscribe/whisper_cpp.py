"""Optional local whisper.cpp CLI backend (tested with v1.9.6)."""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .engines import write_frames_to_wav
from .models import TranscriptSegment


class WhisperCppASREngine:
    name = "whisper_cpp"

    def __init__(self, config):
        self.config = config
        self.device = config.get("device", "cpu")
        if self.device not in {"cpu", "vulkan"}:
            raise ValueError("whisper_cpp supports device cpu or vulkan")
        binary = str(
            Path(config.get("whisper_cpp_binary") or "whisper-cli").expanduser()
        )
        executable = shutil.which(binary)
        if not executable:
            raise RuntimeError(
                "Install whisper.cpp and set --whisper-cpp-binary to whisper-cli"
            )
        self.binary = str(Path(executable).resolve())
        model = config.get("whisper_cpp_model")
        if not model or not Path(model).expanduser().is_file():
            raise ValueError("Set --whisper-cpp-model to an existing GGML model file")
        self.model = Path(model).expanduser().resolve()

    def transcribe(self, frames):
        if not frames:
            return []
        if any(frame.sample_rate != 16000 or frame.channels != 1 for frame in frames):
            raise ValueError("whisper_cpp requires 16 kHz mono PCM")
        with tempfile.TemporaryDirectory(prefix="speechscribe-whisper-") as directory:
            source = write_frames_to_wav(frames, Path(directory) / "audio.wav")
            output = Path(directory) / "result"
            command = [
                self.binary,
                "--model",
                str(self.model),
                "--file",
                str(source),
                "--output-json",
                "--output-file",
                str(output),
                "--language",
                self.config.get("language") or "auto",
            ]
            if self.device == "cpu":
                command.append("--no-gpu")
            if self.config.get("translate"):
                command.append("--translate")
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, check=True
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"whisper.cpp failed: {exc.stderr}") from exc
            # A Vulkan request must not silently succeed on a CPU-only build.
            if self.device == "vulkan" and (
                not re.search(r"using Vulkan\d+ backend", result.stderr)
                or re.search(r"failed to initialize Vulkan\d+ backend", result.stderr)
            ):
                raise RuntimeError(
                    "Vulkan was not initialized; use a GGML_VULKAN build and a working Vulkan driver"
                )
            try:
                payload = json.loads(
                    output.with_suffix(".json").read_text(encoding="utf-8")
                )
                language = (
                    "en"
                    if self.config.get("translate")
                    else payload["result"]["language"]
                )
                if (
                    not isinstance(language, str)
                    or not language
                    or not isinstance(payload["transcription"], list)
                ):
                    raise ValueError("Invalid language or transcription list")
                segments = []
                for item in payload["transcription"]:
                    start, end = item["offsets"]["from"], item["offsets"]["to"]
                    text = item["text"]
                    if (
                        not isinstance(text, str)
                        or type(start) is not int
                        or type(end) is not int
                        or not 0 <= start <= end
                    ):
                        raise ValueError("Invalid transcript text or offsets")
                    if text.strip():
                        segments.append(
                            TranscriptSegment(
                                session_id=frames[0].session_id,
                                start_ms=frames[0].timestamp_ms + start,
                                end_ms=frames[0].timestamp_ms + end,
                                text=text.strip(),
                                language=language,
                                metadata={
                                    "engine": self.name,
                                    "device": self.device,
                                    "model": str(self.model),
                                },
                            )
                        )
                return segments
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(
                    "whisper.cpp returned invalid or missing JSON output"
                ) from exc

    def transcribe_stream(self, frames):
        # shortcut: separate chunks can split words; use continuous ASR when boundaries matter.
        for frame in frames:
            yield from self.transcribe([frame])
