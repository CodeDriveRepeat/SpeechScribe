import sys
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from speechscribe.api import main as api
from speechscribe.delivery import DeliveryManager
from speechscribe.models import AudioFrame, TranscriptSegment
from speechscribe.plugins.settings import PluginSettingsStore


def test_chat_context_streaming_and_errors(monkeypatch):
    plugin = Mock()
    plugin.chat.return_value = "Hello there"
    plugin.stream_chat.return_value = iter(["Hello", " there"])
    monkeypatch.setattr(api, "get_plugin_by_type", lambda *args: plugin)
    client = TestClient(api.app)
    payload = {"messages": [{"role": "user", "content": " Hello "}]}
    assert client.post("/chat", json=payload).json()["response"] == "Hello there"
    plugin.chat.assert_called_once_with([{"role": "user", "content": "Hello"}])
    stream = client.post("/chat/stream", json=payload)
    assert 'event: token\ndata: {"content": "Hello"}' in stream.text
    assert 'event: token\ndata: {"content": " there"}' in stream.text
    assert "event: done" in stream.text
    plugin.stream_chat.side_effect = RuntimeError("backend unavailable")
    stream = client.post("/chat/stream", json=payload)
    assert "event: error" in stream.text and "backend unavailable" in stream.text
    assert "event: done" not in stream.text
    assert client.post("/chat", json={"message": " "}).status_code == 400


def test_plugin_discovery_and_validated_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(api, "settings_store", PluginSettingsStore(path))
    client = TestClient(api.app)
    plugins = client.get("/plugins?type=llm").json()
    plugin = next(item for item in plugins if item["name"] == "ollama_llm")
    route = f"/plugins/{plugin['plugin_id']}/settings"
    response = client.put(route, json={"settings": {"timeout": "42"}})
    assert response.status_code == 200
    assert response.json()["settings"]["timeout"] == 42
    assert PluginSettingsStore(path).get(plugin["plugin_id"])["timeout"] == 42
    assert (
        client.put(route, json={"settings": {"timeout": "invalid"}}).status_code == 400
    )
    assert client.delete(route).json()["settings"]["timeout"] == 120


def test_custom_outputs_survive_current_orchestrator(monkeypatch):
    from speechscribe import orchestrator, pipeline

    segment = TranscriptSegment("test", 0, 1000, "Hello", "en", speaker_id="speaker_1")
    engine = Mock()
    engine.transcribe.return_value = [segment]
    monkeypatch.setattr(pipeline, "create_asr_engine", lambda *args: engine)
    source = Mock()
    source.get_audio_stream.return_value = [
        AudioFrame("test", "stream", 0, b"\0\0" * 16000, 16000, 1)
    ]
    source.is_real_time.return_value = False
    monkeypatch.setattr(
        orchestrator.AdapterFactory, "create_adapter", lambda *a, **k: source
    )
    manager = DeliveryManager({})
    existing, additional = Mock(), Mock()
    manager.add_adapter(existing)
    session_id = orchestrator.SpeechScribeOrchestrator({}).process_session(
        "local_analyst_workbench",
        "file",
        {},
        delivery_manager=manager,
        additional_adapters=[additional],
    )
    for output in (existing, additional):
        output.deliver.assert_called_once()
        segments, metadata = output.deliver.call_args.args
        assert segments == [segment]
        assert metadata.session_id == session_id
        assert metadata.speakers_identified == ["speaker_1"]
    source.disconnect.assert_called_once()


def test_failed_normalization_stops_before_asr(monkeypatch):
    from speechscribe import pipeline

    engine = Mock()
    monkeypatch.setattr(pipeline, "create_asr_engine", lambda *args: engine)
    monkeypatch.setitem(sys.modules, "librosa", None)
    subject = pipeline.SpeechPipeline("local_analyst_workbench", {})
    frame = AudioFrame("test", "stream", 0, b"\0\0" * 8000, 8000, 1)
    with pytest.raises(RuntimeError, match="librosa is not installed"):
        subject.process_audio_frames([frame])
    engine.transcribe.assert_not_called()
