import json
import shutil
import sys
import types
import wave
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from speechscribe import Config, batch_transcribe, transcribe_audio
from speechscribe.audio import AudioProcessor
from speechscribe.core import TranscriptionManager
from speechscribe.models import AudioFrame, SessionMetadata, TranscriptSegment
from speechscribe.output import OutputFormatter
from speechscribe.pipeline import DiarizationStage, SpeechPipeline, TranslationStage
from speechscribe.voice_synthesis import VoiceSynthesizer


def write_wave(path, rate=16000, channels=1):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"\0\0" * rate * channels)
    return path


@pytest.fixture
def config(tmp_path):
    return Config(str(tmp_path / "config.yaml"))


def test_public_api_and_cli_help(monkeypatch, config):
    from speechscribe import cli, platform_cli

    assert callable(transcribe_audio) and callable(batch_transcribe)
    for module, command, subcommand in (
        (cli, cli.cli, "transcribe"),
        (platform_cli, platform_cli.platform_cli, "process"),
    ):
        monkeypatch.setattr(module, "Config", lambda: config)
        result = CliRunner().invoke(command, [subcommand, "--help"])
        assert result.exit_code == 0, result.output
    assert "prepare-voice" in cli.cli.commands


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg integration")
def test_normalization_preserves_recordings_and_cleans_only_own_files(tmp_path):
    source = write_wave(tmp_path / "source.wav", 44100, 2)
    original = source.read_bytes()
    processor = AudioProcessor({})
    normalized = processor.prepare_audio(source)
    assert normalized != source
    with wave.open(str(normalized), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (
            16000,
            1,
            2,
        )
    processor.cleanup_temp_files([source, normalized])
    assert source.read_bytes() == original
    assert not normalized.exists()
    with pytest.raises(ValueError, match="overwrite"):
        processor.convert_to_wav(source, source)


def test_config_instances_do_not_share_nested_defaults(tmp_path):
    first = Config(str(tmp_path / "one.yaml"))
    first.set("audio_quality.sample_rate", 8000)
    second = Config(str(tmp_path / "two.yaml"))
    assert second.get("audio_quality.sample_rate") == 16000


def test_diarization_preserves_speakers_and_rejects_fake_labels():
    segment = TranscriptSegment("test", 0, 1000, "Hello", "en", speaker_id="speaker_2")
    assert DiarizationStage({}).process([segment]).segments[0].speaker_id == "speaker_2"
    segment.speaker_id = None
    with pytest.raises(RuntimeError, match="native speaker labels"):
        DiarizationStage({}).process([segment])


def test_pipeline_propagates_asr_failure_and_handles_silence(monkeypatch):
    from speechscribe import pipeline

    engine = Mock()
    monkeypatch.setattr(pipeline, "create_asr_engine", lambda *args: engine)
    subject = SpeechPipeline("local_analyst_workbench", {})
    frame = AudioFrame("test", "stream", 0, b"\0\0" * 16000, 16000, 1)
    engine.transcribe.side_effect = RuntimeError("backend failure")
    with pytest.raises(RuntimeError, match="backend failure"):
        subject.process_audio_frames([frame])
    engine.transcribe.side_effect = None
    engine.transcribe.return_value = []
    assert subject.process_audio_frames([frame]) == []
    with pytest.raises(ValueError, match="does not satisfy"):
        SpeechPipeline("local_analyst_workbench", {"asr_engine": "whisper"})


def test_translation_calls_backend_and_exports_translated_captions(
    tmp_path, monkeypatch, config
):
    stage = TranslationStage({}, ["fr"])
    translate = Mock(return_value="Bonjour")
    monkeypatch.setattr(stage.translator, "translate", translate)
    segment = TranscriptSegment("test", 0, 1000, "Hello", "en", speaker_id="speaker_0")
    stage.process([segment])
    translate.assert_called_once_with("Hello", "en", "fr")
    files = OutputFormatter(config).write_all_formats(
        [
            {
                "start": 0,
                "end": 1,
                "text": segment.text,
                "translations": segment.translations,
            }
        ],
        tmp_path / "recording",
        formats=["srt", "json"],
    )
    assert len(files) == 4
    assert "Bonjour" in (tmp_path / "recording.fr.srt").read_text()
    assert (
        json.loads((tmp_path / "recording.fr.json").read_text())["metadata"]["language"]
        == "fr"
    )


def test_platform_delivery_exports_translations(tmp_path):
    from speechscribe.delivery import FileOutputAdapter

    segment = TranscriptSegment(
        "test", 0, 1000, "Hello", "en", translations={"fr": "Bonjour"}
    )
    metadata = SessionMetadata("test", datetime.now(), "file", "test", "whisper")
    assert FileOutputAdapter({}, tmp_path).deliver([segment], metadata)
    assert "Bonjour" in (tmp_path / "test_transcript.fr.vtt").read_text()


def test_output_failure_is_not_success(tmp_path, config, monkeypatch):
    formatter = OutputFormatter(config)
    monkeypatch.setattr(formatter, "write_srt", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        formatter.write_all_formats([], tmp_path / "output", formats=["srt"])


def test_vibevoice_legacy_path_keeps_speakers(monkeypatch, tmp_path, config):
    from speechscribe import engines

    source = write_wave(tmp_path / "source.wav")
    engine = Mock()
    engine.transcribe.return_value = [
        TranscriptSegment("test", 100, 1000, "Hello", "en", speaker_id="speaker_7")
    ]
    monkeypatch.setattr(engines, "create_asr_engine", lambda name, options: engine)
    segments, metadata = TranscriptionManager(config).transcribe_audio(
        source, diarize=True, language="en"
    )
    assert segments[0]["speaker_id"] == "speaker_7"
    assert segments[0]["start"] == 0.1
    assert metadata["engine"] == "vibevoice_asr"


def test_orchestrator_delivery_failure_disconnects(monkeypatch):
    from speechscribe import orchestrator

    adapter = Mock()
    adapter.get_audio_stream.return_value = []
    adapter.is_real_time.return_value = False
    monkeypatch.setattr(
        orchestrator.AdapterFactory, "create_adapter", lambda *args, **kwargs: adapter
    )
    monkeypatch.setattr(
        orchestrator,
        "SpeechPipeline",
        lambda *args: types.SimpleNamespace(
            engine_name="vibevoice_asr", process_audio_frames=lambda frames: []
        ),
    )
    monkeypatch.setattr(
        orchestrator.DeliveryManager, "deliver_all", lambda *args: False
    )
    with pytest.raises(RuntimeError, match="deliver required outputs"):
        orchestrator.SpeechScribeOrchestrator({}).process_session(
            "local_analyst_workbench", "file", {}
        )
    adapter.disconnect.assert_called_once()


def voice_subject():
    subject = object.__new__(VoiceSynthesizer)
    subject.config = {}
    subject.available_engines = {"freevc": True, "coqui_tts": True}
    return subject


def test_freevc_uses_both_references_and_preserves_output_on_failure(
    tmp_path, monkeypatch
):
    source = write_wave(tmp_path / "source.wav")
    target = write_wave(tmp_path / "target.wav")
    output = tmp_path / "output.wav"
    api = Mock()
    api.voice_conversion_to_file.side_effect = lambda **kwargs: write_wave(
        Path(kwargs["file_path"]), rate=24000
    )
    factory = Mock(return_value=api)
    monkeypatch.setitem(sys.modules, "TTS.api", types.SimpleNamespace(TTS=factory))
    subject = voice_subject()
    subject.convert_voice(source, target, output, fix_speed=False)
    assert api.voice_conversion_to_file.call_args.kwargs["target_wav"] == str(target)
    with wave.open(str(output), "rb") as audio:
        assert audio.getframerate() == 24000
    original = output.read_bytes()
    api.voice_conversion_to_file.side_effect = RuntimeError("failed inference")
    with pytest.raises(RuntimeError):
        subject.convert_voice(source, target, output, fix_speed=False)
    assert output.read_bytes() == original
    with pytest.raises(ValueError, match="overwrite"):
        subject.convert_voice(source, target, source)
    with pytest.raises(NotImplementedError):
        subject.convert_voice(source, target, output, engine="rvc")


def test_clone_never_falls_back_to_unrelated_speaker(tmp_path, monkeypatch):
    source = write_wave(tmp_path / "reference.wav")
    factory = Mock(side_effect=RuntimeError("YourTTS unavailable"))
    monkeypatch.setitem(sys.modules, "TTS.api", types.SimpleNamespace(TTS=factory))
    with pytest.raises(RuntimeError, match="YourTTS unavailable"):
        voice_subject().clone_voice(source, "Original text", tmp_path / "output.wav")
    assert factory.call_count == 1


def test_local_translation_validates_languages_without_loading_models():
    from speechscribe.translation import MarianTranslator

    translator = MarianTranslator({})
    assert translator.translate("Hello", "en", "en") == "Hello"
    with pytest.raises(ValueError, match="explicit ISO"):
        translator.translate("Hello", "unknown", "fr")


def test_coqui_uses_requested_speaker_and_preserves_text(tmp_path, monkeypatch):
    api = types.SimpleNamespace(
        is_multi_speaker=True,
        is_multi_lingual=False,
        speakers=["p225", "p226"],
        tts_to_file=Mock(),
    )
    monkeypatch.setitem(
        sys.modules, "TTS.api", types.SimpleNamespace(TTS=Mock(return_value=api))
    )
    subject = voice_subject()
    subject.set_voice_quality("high")
    text = "This sentence stays unchanged."
    subject.text_to_speech(
        text, tmp_path / "speech.wav", voice_name="p226", fix_speed=False
    )
    assert api.tts_to_file.call_args.kwargs["speaker"] == "p226"
    assert api.tts_to_file.call_args.kwargs["text"] == text
    with pytest.raises(ValueError, match="Unknown speaker"):
        subject.text_to_speech(
            text, tmp_path / "speech.wav", voice_name="missing", fix_speed=False
        )


def test_batch_failure_exits_nonzero(tmp_path, config, monkeypatch):
    from speechscribe import cli

    source = write_wave(tmp_path / "recording.wav")
    monkeypatch.setattr(cli, "Config", lambda: config)
    manager = Mock()
    manager.batch_transcribe.return_value = {source: []}
    monkeypatch.setattr(cli, "TranscriptionManager", lambda config: manager)
    result = CliRunner().invoke(cli.cli, ["batch", str(source)])
    assert result.exit_code == 1
    manager.cleanup.assert_called_once()
