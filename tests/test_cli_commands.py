from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from speechscribe import cli
from speechscribe.config import Config
from speechscribe.voice_synthesis import VoiceSynthesizer


@pytest.fixture
def console(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config(str(tmp_path / "config.yaml"))
    monkeypatch.setattr(cli, "Config", lambda: config)
    manager = Mock()
    manager.process_single_file.return_value = [tmp_path / "out.txt"]
    monkeypatch.setattr(cli, "TranscriptionManager", lambda config: manager)
    synth = Mock()
    synth.available_engines = dict.fromkeys(
        ["coqui_tts", "freevc", "elevenlabs", "azure_speech"], True
    )
    synth.get_available_models.return_value = [
        "vits",
        "fast_pitch",
        "your_tts",
        "tacotron2",
    ]
    synth.get_available_voices.return_value = [f"voice{i}" for i in range(21)]
    synth.list_trained_voices.return_value = [{"name": "alice", "engine": "coqui_tts"}]
    synth.get_engine_info.return_value = {
        "available_engines": synth.available_engines,
        "coqui_tts": {
            "available": True,
            "capabilities": ["tts"],
            "offline": True,
            "quality": "high",
        },
        "elevenlabs": {
            "available": False,
            "capabilities": ["tts"],
            "offline": False,
            "quality": "high",
            "requires_api_key": True,
        },
        "azure_speech": {
            "available": True,
            "capabilities": ["tts"],
            "offline": False,
            "quality": "high",
            "requires_credentials": True,
        },
    }
    synth.train_voice_model.return_value = tmp_path / "profile"
    synth.train_voice_model_enhanced.return_value = tmp_path / "profile"
    synth.test_voice_quality.return_value = {
        "quality_metrics": dict.fromkeys(
            ["overall_score", "naturalness_score", "pitch_score", "timing_score"], 0.8
        ),
        "feedback": {"timing": "good"},
        "recommendations": ["Use clean audio"],
    }
    monkeypatch.setattr(cli, "VoiceSynthesizer", lambda config: synth)
    audio = Mock(ffmpeg_available=True)
    audio.validate_audio_file.return_value = (True, "")
    audio.get_audio_info.return_value = {
        "duration": 8,
        "sample_rate": 16000,
        "channels": 1,
        "codec": "pcm_s16le",
        "bit_rate": 256000,
    }
    monkeypatch.setattr(cli, "AudioProcessor", lambda config: audio)
    source = tmp_path / "in.wav"
    source.touch()

    def invoke(*args, code=0, input=None):
        result = CliRunner().invoke(cli.cli, list(map(str, args)), input=input)
        assert result.exit_code == code, (result.output, result.exception)
        return result.output

    return invoke, synth, manager, audio, config, source


def test_transcription_options_and_cleanup(console):
    run, _, manager, _, config, source = console
    assert "completed successfully" in run(
        "--verbose",
        "transcribe",
        source,
        "--model",
        "tiny",
        "--device",
        "cpu",
        "--translate",
        "--language",
        "fr",
        "--formats",
        "json",
        "--local-files-only",
        "--target-language",
        "en",
        "--diarize",
        "--summarize",
    )
    options = manager.process_single_file.call_args.kwargs
    assert options["local_files_only"] and options["diarize"] and options["summarize"]
    assert options["translation_languages"] == ["en"]
    assert (
        config.get("model") == "tiny" and config.get("transcription.language") == "fr"
    )
    manager.cleanup.assert_called_once()
    for error in [
        cli.TranscriptionError("private details"),
        OSError("private details"),
    ]:
        manager.process_single_file.side_effect = error
        output = run("--quiet", "transcribe", source, code=1)
        assert "private details" not in output
    assert manager.cleanup.call_count == 3


def test_batch_partial_failure_and_empty_input(console, tmp_path):
    run, _, manager, _, config, source = console
    manager.batch_transcribe.return_value = {source: [Path("out.txt")]}
    output = run(
        "batch",
        source,
        "--model",
        "tiny",
        "--device",
        "cpu",
        "--translate",
        "--language",
        "en",
        "--formats",
        "txt",
        "--local-files-only",
        "--output-dir",
        tmp_path / "out",
    )
    assert "Successful: 1" in output
    assert manager.batch_transcribe.call_args.kwargs["local_files_only"]
    manager.batch_transcribe.return_value = {source: []}
    assert "Failed: 1" in run("batch", source, code=1)
    assert manager.cleanup.call_count == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "No audio files" in run("batch", empty, code=1)


def test_config_reset_and_audio_info(console):
    run, _, _, audio, config, source = console
    assert "Current settings" in run("config")
    config.set("model", "tiny")
    run("reset-config", input="n\n")
    assert config.get("model") == "tiny"
    run("reset-config", input="y\n")
    assert config.get("model") == "small"
    assert "16000 Hz" in run("info", source)
    audio.get_audio_info.return_value = None
    audio.ffmpeg_available = False
    assert "not available" in run("info", source)
    audio.validate_audio_file.return_value = (False, "private path")
    assert "private path" not in run("info", source, code=1)
    audio.validate_audio_file.side_effect = RuntimeError("private info")
    assert "private info" not in run("info", source, code=1)


@pytest.mark.parametrize("engine", ["coqui_tts", "elevenlabs", "azure_speech"])
def test_speak_engine_options_and_trained_voice(console, engine):
    run, synth, _, _, _, source = console
    run(
        "speak",
        "Hello",
        "-o",
        "out.wav",
        "--engine",
        engine,
        "--api-key",
        "key",
        "--emotion",
        "Sad",
        "--speed",
        "0.8",
        "--pitch",
        "2",
        "--emphasis",
        "strong",
        "--no-fix-speed",
    )
    kwargs = synth.text_to_speech.call_args.kwargs
    assert kwargs["fix_speed"] is False and kwargs["pitch"] == 2
    if engine != "coqui_tts":
        assert (
            kwargs["api_key" if engine == "elevenlabs" else "subscription_key"] == "key"
        )
    run("speak", "Hello", "-o", "out.wav", "--voice", "alice")
    synth.use_trained_voice.assert_called_once()
    assert "not found" in run("speak", "Hello", "-o", "out.wav", "--voice", "unknown")
    synth.available_engines[engine] = False
    assert "not available" in run(
        "speak", "Hello", "-o", "out.wav", "--engine", engine, code=1
    )


@pytest.mark.parametrize(
    "command,method",
    [("clone-voice", "clone_voice"), ("convert-voice", "convert_voice")],
)
def test_voice_reference_commands(console, command, method):
    run, synth, _, _, _, source = console
    args = [
        command,
        source,
        "Hello" if command == "clone-voice" else source,
        "-o",
        "out.wav",
        "--no-fix-speed",
    ]
    if command == "clone-voice":
        args += ["--emotion", "Happy"]
    run(*args)
    assert getattr(synth, method).call_args.kwargs["fix_speed"] is False
    synth.available_engines = {}
    assert "not available" in run(*args, code=1)


@pytest.mark.parametrize(
    "command,method,empty_message",
    [
        ("voices", "get_available_voices", "No voices"),
        ("models", "get_available_models", "No models"),
        ("trained-voices", "list_trained_voices", "No reference"),
    ],
)
def test_voice_listings(console, command, method, empty_message):
    run, synth, *_ = console
    output = run(command)
    assert (
        "voice0" in output
        if command == "voices"
        else "vits" in output if command == "models" else "alice" in output
    )
    getattr(synth, method).return_value = []
    assert empty_message in run(command)
    getattr(synth, method).side_effect = RuntimeError("private provider error")
    assert "private provider error" not in run(command, code=1)


def test_engine_list_and_expressive_commands(console):
    run, synth, *_ = console
    assert "Requires Azure credentials" in run("voice-engines")
    for command, method in [
        ("enhanced-speak", "text_to_speech"),
        ("expressive-speak", "create_expressive_speech"),
    ]:
        run(command, "Hello", "-o", "out.wav", "--emotion", "Happy", "--pitch", "1")
        assert getattr(synth, method).call_args.kwargs["pitch"] == 1
    assert "Overall Score: 0.80" in run("test-voice", "alice")


@pytest.mark.parametrize("enhanced", [False, True])
def test_prepare_reference_filters_and_orders_files(console, tmp_path, enhanced):
    run, synth, _, audio, _, source = console
    folder = tmp_path / "recordings"
    folder.mkdir()
    for name in ["valid", "longer", "short", "long", "unknown", "broken"]:
        (folder / f"{name}.wav").touch()

    def info(path):
        if path.stem == "broken":
            raise ValueError("bad data")
        return (
            None
            if path.stem == "unknown"
            else {
                "duration": {"valid": 5, "longer": 8, "short": 1, "long": 100}[
                    path.stem
                ]
            }
        )

    audio.get_audio_info.side_effect = info
    command = "prepare-voice-enhanced" if enhanced else "prepare-voice"
    args = (
        [command, folder, str(tmp_path / "profile")]
        if enhanced
        else [command, folder, "-o", str(tmp_path / "profile")]
    )
    run(*args, "--min-duration", "2", "--max-duration", "60")
    method = synth.train_voice_model_enhanced if enhanced else synth.train_voice_model
    assert [path.stem for path in method.call_args.kwargs["audio_files"]] == (
        ["valid", "longer"] if enhanced else ["longer", "valid"]
    )
    audio.get_audio_info.side_effect = lambda path: None
    assert "No valid audio" in run(*args, code=1)
    for path in folder.iterdir():
        path.unlink()
    assert "No audio files" in run(*args, code=1)
    synth.available_engines = {}
    assert "not available" in run(*args, code=1)


@pytest.mark.parametrize(
    "score,word", [(0.9, "Excellent"), (0.7, "Good"), (0.5, "Fair"), (0.2, "Poor")]
)
def test_audio_analysis_reports_and_filters(console, score, word):
    run, synth, _, _, _, source = console
    synth._analyze_audio_quality.return_value = {
        "score": score,
        "factors": ["mono_audio"],
    }
    assert word in run("analyze-audio", source)
    assert "No files meet" in run("analyze-audio", source, "--min-score", "1")
    assert "No audio files" in run("analyze-audio", source, "--pattern", "*.mp3")


@pytest.mark.parametrize(
    "command,args,method",
    [
        ("speak", ["Hello", "-o", "out.wav"], "text_to_speech"),
        ("clone-voice", ["in.wav", "Hello", "-o", "out.wav"], "clone_voice"),
        ("convert-voice", ["in.wav", "in.wav", "-o", "out.wav"], "convert_voice"),
        ("voice-engines", [], "get_engine_info"),
        ("enhanced-speak", ["Hello", "-o", "out.wav"], "text_to_speech"),
        ("expressive-speak", ["Hello", "-o", "out.wav"], "create_expressive_speech"),
        ("test-voice", ["alice"], "test_voice_quality"),
        ("prepare-voice", [".", "-o", "profile"], "train_voice_model"),
        ("prepare-voice-enhanced", [".", "profile"], "train_voice_model_enhanced"),
        ("analyze-audio", ["in.wav"], "_analyze_audio_quality"),
    ],
)
def test_provider_errors_exit_without_exposing_details(console, command, args, method):
    run, synth, *_ = console
    getattr(synth, method).side_effect = RuntimeError("secret provider token")
    assert "secret provider token" not in run(command, *args, code=1)


def test_file_discovery_is_recursive_and_deduplicated(tmp_path):
    audio = tmp_path / "a.wav"
    audio.touch()
    sub = tmp_path / "sub"
    sub.mkdir()
    nested = sub / "b.mp3"
    nested.touch()
    assert cli.find_audio_files(tmp_path, False, "*.wav,*.wav") == [audio]
    assert cli.find_audio_files(tmp_path, True, "*.wav, *.mp3") == [audio, nested]
    assert cli.find_audio_files(audio, False, "*.wav") == [audio]
    assert cli.find_audio_files(tmp_path / "missing", True, "*") == []


def test_engine_info_supports_actual_cli_schema(console, monkeypatch):
    run, synth, *_ = console
    subject = object.__new__(VoiceSynthesizer)
    subject.available_engines = dict.fromkeys(
        ["coqui_tts", "freevc", "elevenlabs", "azure_speech", "so_vits_svc", "rvc"],
        False,
    )
    synth.get_engine_info.return_value = subject.get_engine_info()
    assert "FREEVC" in run("voice-engines")


@pytest.mark.parametrize("command", ["transcribe", "batch"])
def test_vulkan_cli_forwards_local_runtime_configuration(console, tmp_path, command):
    run, _, manager, _, config, source = console
    model = tmp_path / "ggml model.bin"
    model.touch()
    manager.batch_transcribe.return_value = {source: [Path("out.txt")]}
    run(
        command,
        source,
        "--device",
        "vulkan",
        "--asr-engine",
        "whisper_cpp",
        "--whisper-cpp-model",
        model,
        "--whisper-cpp-binary",
        "my-whisper-cli",
    )
    assert config.get("device") == "vulkan"
    assert config.get("whisper_cpp_model") == str(model)
    assert config.get("whisper_cpp_binary") == "my-whisper-cli"
    method = (
        manager.process_single_file
        if command == "transcribe"
        else manager.batch_transcribe
    )
    assert method.call_args.kwargs["asr_engine"] == "whisper_cpp"
