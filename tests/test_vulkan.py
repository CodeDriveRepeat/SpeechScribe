import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speechscribe import engines, whisper_cpp
from speechscribe.config import Config
from speechscribe.models import AudioFrame, TranscriptSegment
from speechscribe.transcription import TranscriptionManager
from speechscribe.whisper_cpp import WhisperCppASREngine


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from speechscribe.audio import AudioProcessor

    monkeypatch.setattr(AudioProcessor, "_check_ffmpeg", lambda self: False)
    model = tmp_path / "model with spaces.bin"
    model.touch()
    binary = tmp_path / "whisper-cli"
    monkeypatch.setattr(whisper_cpp.shutil, "which", lambda value: str(binary))
    config = {
        "device": "vulkan",
        "whisper_cpp_model": str(model),
        "whisper_cpp_binary": str(binary),
    }
    payload = {
        "result": {"language": "fr"},
        "transcription": [
            {"text": " Bonjour ", "offsets": {"from": 200, "to": 800}},
            {"text": " ", "offsets": {"from": 800, "to": 900}},
        ],
    }
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        source = Path(command[command.index("--file") + 1])
        assert source.is_file()
        output = Path(command[command.index("--output-file") + 1] + ".json")
        output.write_text(json.dumps(payload))
        return SimpleNamespace(
            stderr="whisper_backend_init_gpu: using Vulkan0 backend\n"
        )

    monkeypatch.setattr(subprocess, "run", run)
    return config, payload, calls


def frame():
    return AudioFrame("session", "stream", 1000, b"\0\0" * 16000, 16000, 1)


@pytest.mark.parametrize("device", ["cpu", "vulkan"])
def test_cpp_offsets_translation_and_temporary_cleanup(runtime, device):
    config, payload, calls = runtime
    engine = WhisperCppASREngine({**config, "device": device})
    assert engine.transcribe([]) == []
    segment = engine.transcribe([frame()])[0]
    assert (segment.start_ms, segment.end_ms, segment.text, segment.language) == (
        1200,
        1800,
        "Bonjour",
        "fr",
    )
    assert segment.metadata["device"] == device
    command = calls[-1]
    assert command[command.index("--model") + 1] == config["whisper_cpp_model"]
    assert ("--no-gpu" in command) == (device == "cpu")
    assert not Path(command[command.index("--file") + 1]).exists()
    translated = WhisperCppASREngine({**config, "translate": True})
    assert translated.transcribe([frame()])[0].language == "en"
    assert "--translate" in calls[-1]
    assert len(list(engine.transcribe_stream([frame(), frame()]))) == 2


@pytest.mark.parametrize(
    "logs",
    [
        "",
        "using CUDA0 backend",
        "using Vulkan0 backend\nfailed to initialize Vulkan0 backend",
    ],
)
def test_vulkan_does_not_silently_fall_back_to_cpu(runtime, monkeypatch, logs):
    config, _, _ = runtime
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=SimpleNamespace(stderr=logs))
    )
    with pytest.raises(RuntimeError, match="Vulkan was not initialized"):
        WhisperCppASREngine(config).transcribe([frame()])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"result": {"language": "en"}, "transcription": {}},
        {"result": {"language": None}, "transcription": []},
        {
            "result": {"language": "en"},
            "transcription": [{"text": "bad", "offsets": {"from": -1, "to": 2}}],
        },
        {
            "result": {"language": "en"},
            "transcription": [{"text": "bad", "offsets": {"from": 3, "to": 2}}],
        },
        {
            "result": {"language": "en"},
            "transcription": [{"text": None, "offsets": {"from": 0, "to": 2}}],
        },
    ],
)
def test_invalid_runtime_json_is_not_a_success(runtime, payload):
    config, response, calls = runtime
    response.clear()
    response.update(payload)
    with pytest.raises(RuntimeError, match="invalid or missing JSON"):
        WhisperCppASREngine(config).transcribe([frame()])
    assert not Path(calls[-1][calls[-1].index("--file") + 1]).exists()


def test_runtime_failure_and_missing_output_clean_temporary_files(runtime, monkeypatch):
    config, _, _ = runtime
    paths = []

    def fail(command, **kwargs):
        paths.append(Path(command[command.index("--file") + 1]))
        raise subprocess.CalledProcessError(1, command, stderr="GPU allocation failed")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="GPU allocation failed"):
        WhisperCppASREngine(config).transcribe([frame()])
    assert not paths[0].exists()
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(return_value=SimpleNamespace(stderr="using Vulkan0 backend")),
    )
    with pytest.raises(RuntimeError, match="invalid or missing JSON"):
        WhisperCppASREngine(config).transcribe([frame()])


def test_backend_validation_and_factory_selection(runtime, monkeypatch):
    config, _, _ = runtime
    for device in ["cuda", "mps", "auto"]:
        with pytest.raises(ValueError, match="cpu or vulkan"):
            WhisperCppASREngine({**config, "device": device})
    with pytest.raises(ValueError, match="GGML model"):
        WhisperCppASREngine({**config, "whisper_cpp_model": "missing"})
    invalid = frame()
    invalid.channels = 2
    with pytest.raises(ValueError, match="16 kHz mono"):
        WhisperCppASREngine(config).transcribe([invalid])
    assert isinstance(engines.create_asr_engine("whisper", config), WhisperCppASREngine)
    assert isinstance(
        engines.create_asr_engine("whisper_cpp", config), WhisperCppASREngine
    )
    with pytest.raises(ValueError, match="only"):
        engines.create_asr_engine("vibevoice_asr", config)
    monkeypatch.setattr(whisper_cpp.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Install whisper.cpp"):
        WhisperCppASREngine(config)


def test_vulkan_legacy_path_and_pipeline_preserve_backend_metadata(
    runtime, tmp_path, monkeypatch
):
    import wave

    from speechscribe.pipeline import SpeechPipeline

    options, _, _ = runtime
    config = Config(str(tmp_path / "config.yaml"))
    source = tmp_path / "input.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(frame().data)
    manager = TranscriptionManager(config)
    segments, metadata = manager.transcribe_audio(source, **options)
    assert metadata["engine"] == "whisper_cpp" and metadata["device"] == "vulkan"
    assert metadata["language"] == "fr" and segments[0]["text"] == "Bonjour"
    assert source.is_file()
    segments, metadata = manager.transcribe_audio(source, **options, translate=True)
    assert metadata["task"] == "translate" and metadata["language"] == "en"
    pipeline = SpeechPipeline(
        "local_live_captions", {**options, "asr_engine": "whisper"}
    )
    assert pipeline.engine_name == "whisper_cpp"
    assert len(list(pipeline.process_stream([frame()]))) == 1
    with pytest.raises(ValueError, match="does not satisfy"):
        SpeechPipeline(
            "local_analyst_workbench", {**options, "asr_engine": "whisper_cpp"}
        )


def test_web_plugin_uses_the_same_vulkan_backend(runtime, tmp_path):
    import wave

    from speechscribe.plugins.builtin.whisper.plugin import WhisperPlugin

    config, _, _ = runtime
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(frame().data)
    plugin = WhisperPlugin(**config)
    result = plugin.transcribe(str(source))
    assert result["text"] == "Bonjour"
    assert result["segments"][0] == {
        "id": 0,
        "start": 0.2,
        "end": 0.8,
        "text": "Bonjour",
    }
    assert result["language_probability"] is None
    assert plugin.translate(str(source))["language"] == "en"
    assert plugin.detect_language(str(source)) == {
        "language": "fr",
        "probability": None,
    }
    assert plugin._model is None
    with pytest.raises(FileNotFoundError):
        plugin.transcribe(str(tmp_path / "missing.wav"))


def test_platform_cli_forwards_vulkan_options(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from speechscribe import platform_cli

    config = Config(str(tmp_path / "config.yaml"))
    monkeypatch.setattr(platform_cli, "Config", lambda: config)
    manager = Mock()
    factory = Mock(return_value=manager)
    monkeypatch.setattr(platform_cli, "SpeechScribeOrchestrator", factory)
    source, model = tmp_path / "audio.wav", tmp_path / "ggml.bin"
    source.touch()
    model.touch()
    result = CliRunner().invoke(
        platform_cli.platform_cli,
        [
            "process",
            "local_live_captions",
            "file",
            "--file-path",
            str(source),
            "--asr-engine",
            "whisper_cpp",
            "--device",
            "vulkan",
            "--whisper-cpp-model",
            str(model),
            "--whisper-cpp-binary",
            "local-cli",
        ],
    )
    assert result.exit_code == 0, result.output
    options = factory.call_args.args[0]
    assert options["device"] == "vulkan" and options["whisper_cpp_model"] == str(model)
    assert options["whisper_cpp_binary"] == "local-cli"


def test_web_runtime_is_configured_by_server_environment(monkeypatch):
    from speechscribe.plugins.builtin.whisper.plugin import WhisperPlugin

    monkeypatch.setenv("SPEECHSCRIBE_WHISPER_CPP_BINARY", "/trusted/whisper-cli")
    assert WhisperPlugin(device="vulkan").whisper_cpp_binary == "/trusted/whisper-cli"
