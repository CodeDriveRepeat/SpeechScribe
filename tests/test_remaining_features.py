import asyncio
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from speechscribe.azure_engine import AzureASREngine
from speechscribe.captions import validate_packet
from speechscribe.control import Environment, LatencyRequirement, Profile
from speechscribe.ingestion import AdapterFactory, FFmpegCaptureAdapter
from speechscribe.models import AudioFrame, TranscriptSegment
from speechscribe.planning import (
    ExecutionMode,
    PipelinePlan,
    PlanValidator,
    StageConfig,
)
from speechscribe.summarization import summarize
from speechscribe.training import fine_tune, validate_dataset

from .test_local_workflows import write_wave


def test_summary_is_extractive_deduplicated_and_in_original_order():
    originals = [
        "The budget review is tomorrow. Bring the budget notes.",
        "Bring the budget notes. The meeting is in room four.",
    ]
    result = summarize(originals, 2).splitlines()
    assert len(result) == 2 and len(set(result)) == 2
    complete = " ".join(originals)
    assert all(sentence in complete for sentence in result)
    assert complete.index(result[0]) < complete.index(result[1])
    assert summarize([], 2) == ""
    with pytest.raises(ValueError):
        summarize(originals, 0)


def test_caption_packets_reject_malformed_untrusted_data():
    valid = {
        "type": "transcript",
        "session_id": "test",
        "segments": [{"text": "<script>text, not markup</script>"}],
    }
    assert validate_packet(valid) == valid
    for invalid in (
        None,
        {},
        {"type": "transcript", "session_id": "test", "segments": [{"text": 4}]},
        {
            "type": "transcript",
            "session_id": "test",
            "segments": [{"text": "ok", "speaker_label": 4}],
        },
    ):
        with pytest.raises(ValueError):
            validate_packet(invalid)


def test_plan_enforces_required_features_order_environment_and_engine():
    profile = Profile(
        "test", "test", LatencyRequirement.BATCH, summarization_required=True
    )
    plan = PipelinePlan(
        profile,
        Environment.LOCAL,
        ExecutionMode.BATCH,
        [StageConfig("asr", "whisper"), StageConfig("summarization", "extractive")],
    )
    assert PlanValidator().validate_plan(plan).is_valid
    restored = PipelinePlan.from_dict(plan.to_dict())
    assert restored.to_dict() == plan.to_dict()
    plan.stages.pop()
    assert not PlanValidator().validate_plan(plan).is_valid
    plan.stages.append(StageConfig("summarization", "extractive"))
    plan.stages.insert(0, StageConfig("translation", "marian"))
    assert not PlanValidator().validate_plan(plan).is_valid
    plan.stages = [
        StageConfig("asr", "azure_speech"),
        StageConfig("summarization", "extractive"),
    ]
    assert not PlanValidator().validate_plan(plan).is_valid


def test_plan_validation_precedes_backend_loading(monkeypatch):
    from speechscribe import pipeline

    factory = Mock()
    monkeypatch.setattr(pipeline, "create_asr_engine", factory)
    with pytest.raises(ValueError):
        pipeline.SpeechPipeline(
            "local_analyst_workbench",
            {"asr_engine": "azure_speech", "environment": "offline"},
        )
    factory.assert_not_called()


def fake_azure(monkeypatch, *, speaker="Guest-1", complete=True):
    class Signal:
        def connect(self, callback):
            self.callback = callback

        def emit(self, event=None):
            self.callback(event)

    transcriber = types.SimpleNamespace(
        transcribed=Signal(),
        canceled=Signal(),
        session_stopped=Signal(),
        start_transcribing_async=Mock(return_value=Mock()),
        stop_transcribing_async=Mock(return_value=Mock()),
    )

    class Stream:
        closed = False

        def write(self, data):
            transcriber.transcribed.emit(
                types.SimpleNamespace(
                    result=types.SimpleNamespace(
                        reason="speech",
                        text="Hello world.",
                        speaker_id=speaker,
                        offset=1000000,
                        duration=2000000,
                    )
                )
            )

        def close(self):
            if not self.closed and complete:
                transcriber.session_stopped.emit()
            self.closed = True

    stream = Stream()
    sdk = types.ModuleType("azure.cognitiveservices.speech")
    sdk.SpeechConfig = Mock(return_value=types.SimpleNamespace(set_property=Mock()))
    sdk.PropertyId = types.SimpleNamespace(
        SpeechServiceResponse_DiarizeIntermediateResults="diarize"
    )
    sdk.ResultReason = types.SimpleNamespace(RecognizedSpeech="speech")
    sdk.CancellationReason = types.SimpleNamespace(Error="error")
    sdk.audio = types.SimpleNamespace(
        PushAudioInputStream=Mock(return_value=stream),
        AudioStreamFormat=Mock(),
        AudioConfig=Mock(),
    )
    sdk.transcription = types.SimpleNamespace(
        ConversationTranscriber=Mock(return_value=transcriber)
    )
    azure = types.ModuleType("azure")
    cog = types.ModuleType("azure.cognitiveservices")
    azure.cognitiveservices = cog
    cog.speech = sdk
    for name, module in [
        ("azure", azure),
        ("azure.cognitiveservices", cog),
        ("azure.cognitiveservices.speech", sdk),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "dummy-test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "test-region")
    return transcriber, stream


def test_azure_continuous_results_keep_timestamps_and_speakers(monkeypatch):
    transcriber, stream = fake_azure(monkeypatch)
    frame = AudioFrame("test", "stream", 500, b"\0\0" * 1600, 16000, 1)
    result = AzureASREngine({}).transcribe([frame])
    assert len(result) == 1 and result[0].speaker_id == "Guest-1"
    assert (result[0].start_ms, result[0].end_ms) == (600, 800)
    assert stream.closed
    transcriber.stop_transcribing_async.assert_called_once()


@pytest.mark.parametrize(
    "speaker,complete,expected",
    [("Unknown", True, RuntimeError), ("Guest-1", False, TimeoutError)],
)
def test_azure_errors_never_become_success(monkeypatch, speaker, complete, expected):
    fake_azure(monkeypatch, speaker=speaker, complete=complete)
    with pytest.raises(expected):
        AzureASREngine({"azure_result_timeout": 0.01}).transcribe(
            [AudioFrame("test", "stream", 0, b"\0\0" * 1600, 16000, 1)]
        )


def test_azure_rejects_missing_credentials_and_offline(monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    with pytest.raises(ValueError, match="AZURE_SPEECH_KEY"):
        AzureASREngine({})
    monkeypatch.setenv("AZURE_SPEECH_KEY", "dummy")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "dummy")
    with pytest.raises(ValueError, match="cache-only"):
        AzureASREngine({"local_files_only": True})


def test_capture_requires_explicit_device_and_bounded_duration():
    for device, fmt, duration in [
        ("", "pulse", 60),
        ("device", "unknown", 60),
        ("device", "pulse", 0),
        ("file:///etc/passwd", "url", 60),
    ]:
        with pytest.raises(ValueError):
            FFmpegCaptureAdapter("test", {}, device, fmt, duration)
    adapter = AdapterFactory.create_adapter(
        "teams", "test", {}, audio_device="test", capture_format="pulse"
    )
    assert adapter.is_real_time()


def make_dataset(root):
    (root / "wavs").mkdir(parents=True)
    for name in ["one", "two"]:
        write_wave(root / "wavs" / f"{name}.wav", rate=22050)
    (root / "metadata.csv").write_text(
        "one|Hello.|Hello.\ntwo|Good morning.|Good morning.\n"
    )
    return root


def test_training_dataset_validation_and_traversal(tmp_path):
    dataset = make_dataset(tmp_path / "dataset")
    assert validate_dataset(dataset, 22050) == ["one", "two"]
    (dataset / "metadata.csv").write_text("../outside|text|text\n")
    with pytest.raises(ValueError, match="Sample IDs"):
        validate_dataset(dataset, 22050)
    (dataset / "metadata.csv").write_text("one|text|text\none|text|text\n")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset(dataset, 22050)


def test_fine_tuning_never_overwrites_dataset_or_checkpoint(tmp_path):
    dataset = make_dataset(tmp_path / "dataset")
    config = tmp_path / "config.json"
    config.write_text("{}")
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="separate"):
        fine_tune(dataset, config, checkpoint, dataset / "output")
    output = tmp_path / "used"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="empty"):
        fine_tune(dataset, config, checkpoint, output)
    assert checkpoint.read_bytes() == b"checkpoint"


@pytest.mark.skipif(
    os.getenv("SPEECHSCRIBE_NETWORK_TESTS") != "1", reason="Opt-in loopback integration"
)
def test_live_caption_server_acknowledges_and_broadcasts():
    from websockets.asyncio.client import connect

    from speechscribe.captions import serve_captions

    async def scenario():
        ready = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            serve_captions(0, ready=lambda server: ready.set_result(server))
        )
        server = await ready
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        try:
            async with connect(url) as viewer, connect(url) as publisher:
                packet = {
                    "type": "transcript",
                    "session_id": "test",
                    "segments": [{"text": "Live caption acceptance"}],
                }
                await publisher.send(json.dumps(packet))
                assert json.loads(await asyncio.wait_for(viewer.recv(), 2)) == packet
                assert (
                    json.loads(await asyncio.wait_for(publisher.recv(), 2))["type"]
                    == "ack"
                )
                import urllib.request

                def get_viewer():
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/"
                    ) as response:
                        return response.headers["Content-Type"], response.read()

                content_type, body = await asyncio.to_thread(get_viewer)
                assert (
                    content_type.startswith("text/html")
                    and b"SpeechScribe live captions" in body
                )
                from datetime import datetime

                from speechscribe.delivery import LiveCaptionAdapter
                from speechscribe.models import SessionMetadata

                delivered = await asyncio.to_thread(
                    LiveCaptionAdapter({}, url).deliver,
                    [TranscriptSegment("next", 0, 100, "Acknowledged caption", "en")],
                    SessionMetadata("next", datetime.now(), "file", "test", "whisper"),
                )
                assert delivered
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    asyncio.run(scenario())


@pytest.mark.skipif(
    os.getenv("SPEECHSCRIBE_NETWORK_TESTS") != "1",
    reason="Opt-in FFmpeg capture integration",
)
def test_live_ffmpeg_capture_has_contiguous_pcm():
    adapter = FFmpegCaptureAdapter(
        "test",
        {"capture_chunk_seconds": 0.25},
        "anullsrc=channel_layout=mono:sample_rate=16000",
        "lavfi",
        1,
    )
    try:
        assert adapter.connect()
        frames = list(adapter.get_audio_stream())
        assert [frame.timestamp_ms for frame in frames] == [0, 250, 500, 750]
        assert sum(len(frame.data) for frame in frames) == 32000
    finally:
        adapter.disconnect()


def test_stream_interruption_saves_partial_transcript(monkeypatch):
    from speechscribe import orchestrator

    adapter = Mock()
    adapter.is_real_time.return_value = True
    monkeypatch.setattr(
        orchestrator.AdapterFactory, "create_adapter", lambda *args, **kwargs: adapter
    )
    segment = TranscriptSegment("test", 0, 1000, "Preserve this caption.", "en")

    def stream(frames):
        yield segment
        raise KeyboardInterrupt

    pipeline = types.SimpleNamespace(
        engine_name="whisper",
        process_stream=stream,
        summarize=lambda segments: "Preserve this caption.",
    )
    monkeypatch.setattr(orchestrator, "SpeechPipeline", lambda *args: pipeline)
    delivered = []

    def deliver(manager, segments, metadata):
        delivered.append((list(segments), metadata.interrupted))
        return True

    monkeypatch.setattr(orchestrator.DeliveryManager, "deliver_all", deliver)
    with pytest.raises(KeyboardInterrupt):
        orchestrator.SpeechScribeOrchestrator({}).process_session(
            "local_live_captions", "teams", {"output_dir": "unused"}
        )
    assert delivered[-1] == ([segment], True)
    adapter.disconnect.assert_called_once()


def test_fine_tuned_synthesis_preserves_outputs_on_failure(tmp_path, monkeypatch):
    from speechscribe.training import speak_model

    root = tmp_path / "model"
    root.mkdir()
    (root / "model.json").write_text(
        json.dumps(
            {
                "artifact_type": "fine_tuned_model",
                "weights_trained": True,
                "checkpoint": "checkpoint.pth",
                "config": "config.json",
            }
        )
    )
    (root / "checkpoint.pth").write_bytes(b"model")
    (root / "config.json").write_text("{}")
    api = Mock()
    api.tts_to_file.side_effect = RuntimeError("inference failed")
    monkeypatch.setitem(
        sys.modules, "TTS.api", types.SimpleNamespace(TTS=Mock(return_value=api))
    )
    output = tmp_path / "output.wav"
    output.write_bytes(b"keep this")
    with pytest.raises(RuntimeError):
        speak_model(root, "Hello", output)
    assert output.read_bytes() == b"keep this"
    with pytest.raises(ValueError, match="outside"):
        speak_model(root, "Hello", root / "overwrite.wav")
    api.tts_to_file.side_effect = lambda **kwargs: write_wave(Path(kwargs["file_path"]))
    assert speak_model(root, "Hello", output) == output
    assert output.stat().st_size > 1000


def test_summary_is_exported_as_an_artifact(tmp_path):
    from speechscribe.output import OutputFormatter

    output = OutputFormatter({}).write_all_formats(
        [{"start": 0, "end": 1, "text": "Keep the original text."}],
        tmp_path / "notes",
        formats=["json"],
        metadata={"summary": "Keep the original text."},
    )
    assert len(output) == 2
    assert (tmp_path / "notes_summary.md").read_text() == "Keep the original text.\n"


def test_live_cli_uses_explicit_device_and_environment(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from speechscribe import platform_cli
    from speechscribe.config import Config

    monkeypatch.setattr(
        platform_cli, "Config", lambda: Config(str(tmp_path / "config.yaml"))
    )
    manager = Mock()
    constructor = Mock(return_value=manager)
    monkeypatch.setattr(platform_cli, "SpeechScribeOrchestrator", constructor)
    result = CliRunner().invoke(
        platform_cli.platform_cli,
        [
            "process",
            "local_live_captions",
            "teams",
            "--audio-device",
            "My device; no shell",
            "--capture-format",
            "pulse",
            "--model",
            "tiny",
            "--duration",
            "10",
            "--output-dir",
            str(tmp_path / "output"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert constructor.call_args.args[0]["model"] == "tiny"
    assert (
        manager.process_session.call_args.kwargs["audio_device"]
        == "My device; no shell"
    )
    missing = CliRunner().invoke(
        platform_cli.platform_cli, ["process", "local_live_captions", "teams"]
    )
    assert missing.exit_code != 0
