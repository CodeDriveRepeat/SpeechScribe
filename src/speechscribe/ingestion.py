"""
Ingestion Layer - Audio Source Adapters

This layer handles audio ingestion from various sources
(files, Teams, Zoom, etc.) and normalizes them to AudioFrame
objects for the speech pipeline.

Adapters are responsible for:
- Connecting to audio sources
- Normalizing audio to PCM format
- Providing speaker hints when available
- Streaming or batch delivery of AudioFrames
"""

import abc
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .audio import AudioProcessor
from .models import AudioFrame

logger = logging.getLogger(__name__)


class AudioAdapter(abc.ABC):
    """
    Base class for audio ingestion adapters.

    Adapters convert various audio sources into normalized AudioFrame streams
    that can be consumed by the speech processing pipeline.
    """

    def __init__(self, session_id: str, config: Dict[str, Any]):
        self.session_id = session_id
        self.config = config
        self.audio_processor = AudioProcessor(config)
        self.stream_id = str(uuid.uuid4())

    @abc.abstractmethod
    def connect(self) -> bool:
        """Establish connection to audio source."""
        pass

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Clean up connections and resources."""
        pass

    @abc.abstractmethod
    def get_audio_stream(self) -> Iterator[AudioFrame]:
        """Return iterator of normalized AudioFrames."""
        pass

    @abc.abstractmethod
    def is_real_time(self) -> bool:
        """Return True if adapter provides real-time streaming."""
        pass

    def create_frame(
        self,
        data: bytes,
        timestamp_ms: int,
        sample_rate: int = 16000,
        channels: int = 1,
        speaker_hint: Optional[str] = None,
    ) -> AudioFrame:
        """Create a normalized AudioFrame."""
        return AudioFrame(
            session_id=self.session_id,
            stream_id=self.stream_id,
            timestamp_ms=timestamp_ms,
            data=data,
            sample_rate=sample_rate,
            channels=channels,
            speaker_hint=speaker_hint,
        )


class FileAdapter(AudioAdapter):
    """
    Adapter for file-based audio ingestion.

    Supports batch processing of audio files from disk.
    """

    def __init__(self, session_id: str, config: Dict[str, Any], file_paths: List[Path]):
        super().__init__(session_id, config)
        self.file_paths = file_paths
        self.current_file_index = 0

    def connect(self) -> bool:
        """Validate files exist and are readable."""
        for file_path in self.file_paths:
            is_valid, error = self.audio_processor.validate_audio_file(file_path)
            if not is_valid:
                logger.error(f"Invalid audio file {file_path}: {error}")
                return False
        logger.info(f"File adapter connected for {len(self.file_paths)} files")
        return True

    def disconnect(self) -> None:
        """No cleanup needed for files."""
        pass

    def get_audio_stream(self) -> Iterator[AudioFrame]:
        """Yield AudioFrames for each file."""
        for file_path in self.file_paths:
            logger.info(f"Processing file: {file_path}")

            # Convert to WAV if needed
            try:
                prepared_file = self.audio_processor.prepare_audio(file_path)
            except Exception as e:
                raise RuntimeError(f"Failed to prepare audio file {file_path}") from e

            # Read audio data
            import wave

            try:
                with wave.open(str(prepared_file), "rb") as wf:
                    sample_rate = wf.getframerate()
                    channels = wf.getnchannels()
                    frames_data = wf.readframes(wf.getnframes())

                # Create single frame for entire file
                # In a real implementation, this might be chunked
                # for large files
                frame = self.create_frame(
                    data=frames_data,
                    timestamp_ms=0,
                    sample_rate=sample_rate,
                    channels=channels,
                )
                yield frame

            except Exception as e:
                raise RuntimeError(f"Failed to read audio file {file_path}") from e
            finally:
                self.audio_processor.cleanup_temp_files([prepared_file])

    def is_real_time(self) -> bool:
        return False


class FFmpegCaptureAdapter(AudioAdapter):
    """Capture an explicitly selected local device or network audio stream."""

    def __init__(
        self, session_id, config, audio_device, capture_format="pulse", duration=60
    ):
        super().__init__(session_id, config)
        if not audio_device:
            raise ValueError(
                "Select an audio device explicitly; meetings are opened in Teams/Zoom separately"
            )
        if capture_format not in {
            "pulse",
            "alsa",
            "dshow",
            "avfoundation",
            "lavfi",
            "url",
        }:
            raise ValueError("Unsupported capture format")
        if not 1 <= duration <= 86400:
            raise ValueError("Capture duration must be between 1 and 86400 seconds")
        if capture_format == "url":
            from urllib.parse import urlsplit

            if urlsplit(audio_device).scheme not in {
                "http",
                "https",
                "rtsp",
                "rtmp",
                "rtp",
                "udp",
                "srt",
            }:
                raise ValueError("Unsupported network audio protocol")
        self.audio_device, self.capture_format, self.duration = (
            audio_device,
            capture_format,
            duration,
        )
        self.process = None
        self.errors = None
        self.chunk_seconds = config.get("capture_chunk_seconds", 3)
        if not 0.1 <= self.chunk_seconds <= 30:
            raise ValueError("Capture chunks must be between 0.1 and 30 seconds")

    def connect(self):
        import subprocess
        import tempfile

        self.errors = tempfile.TemporaryFile()
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-thread_queue_size",
            "512",
        ]
        if self.capture_format != "url":
            command += ["-f", self.capture_format]
        command += [
            "-i",
            self.audio_device,
            "-t",
            str(self.duration),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=self.errors,
            )
        except Exception:
            self.errors.close()
            self.errors = None
            raise
        return True

    def get_audio_stream(self):
        if self.process is None:
            raise RuntimeError("Connect the capture adapter before reading audio")
        offset = 0
        while True:
            data = self.process.stdout.read(int(16000 * self.chunk_seconds) * 2)
            if not data:
                break
            if len(data) % 2:
                raise RuntimeError("Capture returned incomplete PCM samples")
            yield self.create_frame(data, offset * 1000 // 16000)
            offset += len(data) // 2
        if self.process.wait() != 0:
            raise RuntimeError(
                "FFmpeg capture failed; check the selected device, format and network source"
            )

    def disconnect(self):
        import subprocess

        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            self.process = None
        if self.errors is not None:
            self.errors.close()
            self.errors = None

    def is_real_time(self):
        return True


class TeamsAdapter(FFmpegCaptureAdapter):
    """Capture the selected device while the user participates in a Teams meeting."""


class ZoomAdapter(FFmpegCaptureAdapter):
    """Capture the selected device while the user participates in a Zoom meeting."""


class AdapterFactory:
    """
    Factory for creating audio adapters based on source type.
    """

    @staticmethod
    def create_adapter(
        source_type: str, session_id: str, config: Dict[str, Any], **kwargs
    ) -> AudioAdapter:
        """Create appropriate adapter for the source type."""

        if source_type == "file":
            file_paths = kwargs.get("file_paths", [])
            return FileAdapter(session_id, config, file_paths)

        elif source_type in {"teams", "zoom", "microphone", "broadcast"}:
            adapter = {"teams": TeamsAdapter, "zoom": ZoomAdapter}.get(
                source_type, FFmpegCaptureAdapter
            )
            return adapter(
                session_id,
                config,
                kwargs.get("audio_device", ""),
                kwargs.get("capture_format", "pulse"),
                kwargs.get("duration", 60),
            )

        else:
            raise ValueError(f"Unsupported source type: {source_type}")
