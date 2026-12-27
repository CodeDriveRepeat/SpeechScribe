from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from speechscribe.api import main as api
from speechscribe.plugins.settings import PluginSettingsStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api, "settings_store", PluginSettingsStore(tmp_path / "settings.json")
    )
    return TestClient(api.app)


@pytest.mark.parametrize("response", [" Hello ", {"text": " Hello "}])
def test_uploaded_audio_is_transcribed_and_tempfile_removed(
    client, monkeypatch, response
):
    paths = []

    def transcribe(path):
        paths.append(Path(path))
        assert paths[-1].read_bytes() == b"audio"
        return response

    monkeypatch.setattr(
        api, "get_plugin_by_type", lambda *args: SimpleNamespace(transcribe=transcribe)
    )
    result = client.post(
        "/transcribe", files={"file": ("test.wav", b"audio", "audio/wav")}
    )
    assert result.status_code == 200 and result.json() == {"transcript": "Hello"}
    assert not paths[0].exists()


@pytest.mark.parametrize(
    "outcome,status",
    [
        (None, 500),
        ({}, 500),
        (FileNotFoundError("bad audio"), 400),
        (RuntimeError("backend failure"), 500),
    ],
)
def test_transcription_failure_cleans_uploaded_file(
    client, monkeypatch, outcome, status
):
    paths = []

    def transcribe(path):
        paths.append(Path(path))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(
        api, "get_plugin_by_type", lambda *args: SimpleNamespace(transcribe=transcribe)
    )
    result = client.post("/transcribe", files={"file": ("test.wav", b"audio")})
    assert result.status_code == status
    assert not paths[0].exists()


def test_plugin_selection_applies_settings_without_unknown_kwargs(client, monkeypatch):
    descriptor = next(
        item for item in api.loader.plugins() if item.name == "ollama_llm"
    )
    instance = api.get_plugin_by_type("llm", descriptor.plugin_id)
    assert instance.model == "qwen2.5"
    api.settings_store.set(
        descriptor.plugin_id, {"model": "local-model", "stale": "ignored"}
    )
    assert api.get_plugin_by_type("llm", descriptor.name).model == "local-model"
    with pytest.raises(HTTPException) as error:
        api.get_plugin_by_type("llm", "missing")
    assert error.value.status_code == 404
    assert client.get("/plugins/missing").status_code == 404
    monkeypatch.setattr(api, "loader", SimpleNamespace(plugins_by_type=lambda kind: []))
    with pytest.raises(HTTPException) as error:
        api.get_plugin_by_type("unknown")
    assert error.value.status_code == 500


def test_plugin_health_and_instantiation_failures(client, monkeypatch):
    descriptor = next(
        item for item in api.loader.plugins() if item.name == "ollama_llm"
    )
    route = f"/plugins/{descriptor.plugin_id}/health"
    monkeypatch.setattr(api, "instantiate", lambda item: SimpleNamespace())
    assert client.get(route).json()["available"]
    monkeypatch.setattr(
        api,
        "instantiate",
        lambda item: SimpleNamespace(
            health=lambda: {"available": True, "version": "test"},
            list_models=lambda: ["local"],
        ),
    )
    assert client.get(route).json()["models"] == ["local"]
    monkeypatch.setattr(
        api, "instantiate", Mock(side_effect=HTTPException(500, "load failed"))
    )
    assert client.get(route).json()["available"] is False


def test_chat_empty_response_failure_and_stream_support(client, monkeypatch):
    plugin = SimpleNamespace(chat=Mock(return_value=""))
    monkeypatch.setattr(api, "get_plugin_by_type", lambda *args: plugin)
    payload = {"message": "Hello", "model": "local"}
    assert client.post("/chat", json=payload).status_code == 500
    assert client.post("/chat/stream", json=payload).status_code == 501
    plugin.chat.side_effect = RuntimeError("backend offline")
    assert client.post("/chat", json=payload).status_code == 500
    plugin.stream_chat = lambda *args, **kwargs: iter([])
    response = client.post("/chat/stream", json=payload)
    assert "event: error" in response.text and "No response produced" in response.text
    assert client.get("/").json()["version"] == "1.0.0"
    assert client.get("/favicon.ico").status_code == 204


def test_web_vulkan_settings_cannot_select_an_executable(client):
    response = client.put(
        "/plugins/whisper/settings",
        json={
            "settings": {"device": "vulkan", "whisper_cpp_model": "/models/ggml.bin"}
        },
    )
    assert response.status_code == 200
    assert response.json()["settings"]["device"] == "vulkan"
    response = client.put(
        "/plugins/whisper/settings",
        json={"settings": {"whisper_cpp_binary": "/untrusted/executable"}},
    )
    assert response.status_code == 400
