import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speechscribe import transcription
from speechscribe.config import Config
from speechscribe.output import OutputFormatter
from speechscribe.transcription import TranscriptionError, TranscriptionManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    audio = Mock()
    audio.get_audio_info.return_value = {"duration": 2.0}
    audio._temporary_files = set()
    monkeypatch.setattr(transcription, "AudioProcessor", lambda config: audio)
    return TranscriptionManager(Config(str(tmp_path / "config.yaml")))


def test_whisper_transcription_caches_model_and_cleans_input(
    manager, install_modules, tmp_path
):
    backend = Mock()
    backend.transcribe.return_value = (
        [SimpleNamespace(start=0, end=1.5, text=" Hello ")],
        SimpleNamespace(language="fr", language_probability=0.9),
    )
    factory = Mock(return_value=backend)
    install_modules({"faster_whisper": {"WhisperModel": factory}})
    path = tmp_path / "in.wav"
    segments, metadata = manager.transcribe_audio(
        path, no_convert=True, translate=True, local_files_only=True
    )
    assert segments == [{"start": 0, "end": 1.5, "text": " Hello "}]
    assert metadata == {
        "language": "fr",
        "language_probability": 0.9,
        "duration": 2,
        "segments_count": 1,
        "model": "small",
        "device": "cpu",
        "task": "translate",
    }
    assert backend.transcribe.call_args.kwargs["task"] == "translate"
    assert factory.call_args.kwargs["local_files_only"]
    manager.transcribe_audio(path, no_convert=True)
    assert factory.call_count == 1
    manager.transcribe_audio(path, no_convert=True, model="tiny", device="cuda")
    assert (
        factory.call_count == 2
        and factory.call_args.kwargs["compute_type"] == "float16"
    )
    manager.audio_processor.cleanup_temp_files.assert_called_with([path])
    manager.cleanup()
    assert manager.model is None


def test_transcription_conversion_fallback_and_backend_errors(
    manager, install_modules, tmp_path
):
    backend = Mock()
    backend.transcribe.return_value = (
        [],
        SimpleNamespace(language=None, language_probability=0),
    )
    factory = Mock(return_value=backend)
    install_modules({"faster_whisper": {"WhisperModel": factory}})
    source, converted = tmp_path / "in.mp3", tmp_path / "converted.wav"
    manager.audio_processor.prepare_audio.return_value = converted
    manager.audio_processor.get_audio_info.return_value = None
    assert manager.transcribe_audio(source)[1]["duration"] == 0
    assert backend.transcribe.call_args.args[0] == str(converted)
    manager.audio_processor.prepare_audio.side_effect = ValueError("conversion failed")
    manager.transcribe_audio(source)
    assert backend.transcribe.call_args.args[0] == str(source)
    backend.transcribe.side_effect = RuntimeError("decode failed")
    with pytest.raises(TranscriptionError, match="decode failed"):
        manager.transcribe_audio(source)
    manager.audio_processor.cleanup_temp_files.assert_called_with([source])
    factory.side_effect = RuntimeError("model missing")
    with pytest.raises(TranscriptionError, match="Failed to load model"):
        manager._load_model("missing", "cpu")
    factory.side_effect = ImportError("not installed")
    with pytest.raises(TranscriptionError, match="not installed"):
        manager._load_model("missing", "cpu")


def test_segment_translation_and_summary(manager, monkeypatch):
    from speechscribe import translation

    translate = Mock(side_effect=lambda text, source, target: f"{target}: {text}")
    monkeypatch.setattr(translation.MarianTranslator, "translate", translate)
    segments, metadata = manager._translate_segments(
        [{"start": 0, "end": 2, "text": "Hello everyone."}],
        {"task": "translate", "language": "fr"},
        translation_languages=["de", "es"],
        summarize=True,
    )
    assert segments[0]["translations"] == {
        "de": "de: Hello everyone.",
        "es": "es: Hello everyone.",
    }
    assert translate.call_args.args[1] == "en"
    assert "Hello everyone" in metadata["summary"]


def test_process_single_and_batch_preserve_failures(manager, tmp_path, monkeypatch):
    source = tmp_path / "in.wav"
    segments = [{"start": 0, "end": 1, "text": "Hello"}]
    transcribe = Mock(return_value=(segments, {"language": "en"}))
    monkeypatch.setattr(manager, "transcribe_audio", transcribe)
    outputs = manager.process_single_file(source)
    assert all(path.exists() for path in outputs)
    assert any(path.name == "in_transcript.txt" for path in outputs)
    assert manager.batch_transcribe([]) == {}
    transcribe.side_effect = [(segments, {}), RuntimeError("bad file")]
    second = tmp_path / "broken.wav"
    results = manager.batch_transcribe([source, second], tmp_path / "out")
    assert results[source] and results[second] == []


@pytest.mark.parametrize(
    "function,argument,method",
    [
        ("transcribe_audio", "in.wav", "transcribe_audio"),
        ("batch_transcribe", ["in.wav"], "batch_transcribe"),
    ],
)
def test_convenience_helpers_always_cleanup(monkeypatch, function, argument, method):
    from speechscribe import config

    monkeypatch.setattr(config, "Config", lambda: {})
    instance = Mock()
    monkeypatch.setattr(transcription, "TranscriptionManager", lambda config: instance)
    entrypoint = getattr(transcription, function)
    assert (
        entrypoint(argument, local_files_only=True)
        == getattr(instance, method).return_value
    )
    assert getattr(instance, method).call_args.kwargs["local_files_only"]
    getattr(instance, method).side_effect = ValueError("failed")
    with pytest.raises(ValueError):
        entrypoint(argument)
    assert instance.cleanup.call_count == 2


def test_all_exports_roundtrip_unicode_timestamps_and_translations(tmp_path):
    formatter = OutputFormatter({})
    segments = [
        {
            "start": 1.25,
            "end": 2.75,
            "text": ' Hello, "world"! ',
            "translations": {"fr": "Bonjour à tous"},
        }
    ]
    files = formatter.write_all_formats(
        segments,
        tmp_path / "recording",
        ["txt", "srt", "vtt", "json", "csv", "md"],
        {"language": "en", "summary": "A greeting."},
    )
    assert len(files) == 13 and all(path.is_file() for path in files)
    assert (tmp_path / "recording.txt").read_text() == 'Hello, "world"! '
    assert "00:00:01,250 --> 00:00:02,750" in (tmp_path / "recording.srt").read_text()
    assert (tmp_path / "recording.vtt").read_text().startswith("WEBVTT\n\n00:00:01.250")
    assert (tmp_path / "recording_summary.md").read_text() == "A greeting.\n"
    translated = json.loads((tmp_path / "recording.fr.json").read_text())
    assert translated["metadata"]["language"] == "fr"
    assert translated["segments"][0]["text"] == "Bonjour à tous"
    with (tmp_path / "recording.csv").open() as handle:
        assert list(csv.reader(handle))[1] == [
            "00:00:01,250",
            "00:00:02,750",
            "1.50s",
            'Hello, "world"!',
        ]
    assert "**Language**: en" in (tmp_path / "recording.md").read_text()
    assert formatter.format_timestamp(3723.004) == "01:02:03,004"
    formatter.write_json([], tmp_path / "empty.json")
    assert (
        json.loads((tmp_path / "empty.json").read_text())["summary"]["total_duration"]
        == 0
    )
    with pytest.raises(ValueError, match="Unknown output format"):
        formatter.write_all_formats([], tmp_path / "invalid", ["bad"])


@pytest.mark.parametrize(
    "method",
    [
        "write_plain_text",
        "write_srt",
        "write_vtt",
        "write_json",
        "write_csv",
        "write_markdown",
    ],
)
def test_export_io_errors_reach_caller(tmp_path, method):
    with pytest.raises(OSError):
        getattr(OutputFormatter({}), method)([], tmp_path / "missing/out.txt")
