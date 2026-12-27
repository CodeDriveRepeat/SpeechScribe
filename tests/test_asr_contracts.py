from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from speechscribe import engines
from speechscribe.models import AudioFrame


def frame():
    return AudioFrame("session", "stream", 5000, b"\0\0" * 160, 16000, 1)


@pytest.mark.parametrize(
    "gpu,device,compute", [(False, "cpu", "int8"), (True, "cuda", "float16")]
)
def test_whisper_model_selection_and_output_offsets(
    install_modules, gpu, device, compute
):
    backend = Mock()
    backend.transcribe.return_value = (
        [SimpleNamespace(start=0.2, end=0.8, text=" Hello ", confidence=0.7)],
        SimpleNamespace(language="fr"),
    )
    paths = []

    def transcribe(path, **kwargs):
        paths.append(Path(path))
        assert paths[-1].is_file()
        return backend.transcribe.return_value

    backend.transcribe.side_effect = transcribe
    factory = Mock(return_value=backend)
    install_modules(
        {
            "ctranslate2": {"get_cuda_device_count": lambda: int(gpu)},
            "faster_whisper": {"WhisperModel": factory},
        }
    )
    engine = engines.WhisperASREngine(
        {"model": "tiny", "local_files_only": True, "translate": True}
    )
    assert factory.call_args.kwargs == {
        "device": device,
        "compute_type": compute,
        "local_files_only": True,
    }
    result = engine.transcribe([frame()])[0]
    assert (
        result.start_ms,
        result.end_ms,
        result.text,
        result.language,
        result.confidence,
    ) == (5200, 5800, "Hello", "fr", 0.7)
    assert backend.transcribe.call_args.kwargs["task"] == "translate"
    assert not paths[-1].exists()
    assert engine.transcribe([]) == []
    assert len(list(engine.transcribe_stream([frame(), frame()]))) == 2
    backend.transcribe.side_effect = RuntimeError("backend failed")
    with pytest.raises(RuntimeError, match="backend failed"):
        engine.transcribe([frame()])
    assert not paths[-1].exists()
    explicit = engines.WhisperASREngine({"device": "cpu", "compute_type": "float32"})
    assert factory.call_args.kwargs["compute_type"] == "float32"


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps", "explicit"])
def test_vibevoice_model_selection_and_native_diarization(install_modules, device):
    processor = Mock()
    # Tensor doubles implement only the operations the provider boundary requires.
    inputs = {"input_ids": SimpleNamespace(shape=(1, 3))}

    class Inputs(dict):
        def to(self, *args):
            return self

    processor.apply_transcription_request.return_value = Inputs(inputs)
    processor.decode.return_value = [
        [
            {"Start": 0.25, "End": 1, "Speaker": 2, "Content": " Hello "},
            {"Content": " "},
            {"Content": "Bye", "Start": 2},
        ]
    ]
    backend = Mock(device=device, dtype="float32")
    output = MagicMock()
    backend.generate.return_value = output
    model_factory, processor_factory = Mock(return_value=backend), Mock(
        return_value=processor
    )
    install_modules(
        {
            "torch": {
                "cuda": SimpleNamespace(is_available=lambda: device == "cuda"),
                "backends": SimpleNamespace(
                    mps=SimpleNamespace(is_available=lambda: device == "mps")
                ),
            },
            "transformers": {
                "AutoProcessor": SimpleNamespace(from_pretrained=processor_factory),
                "VibeVoiceAsrForConditionalGeneration": SimpleNamespace(
                    from_pretrained=model_factory
                ),
            },
        }
    )
    engine = engines.VibeVoiceASREngine(
        {
            "device": device if device == "explicit" else "auto",
            "hotwords": "SpeechScribe",
            "language": "en",
            "local_files_only": True,
        }
    )
    assert model_factory.call_args.kwargs["device_map"] == device
    results = engine.transcribe([frame()])
    assert [(item.text, item.start_ms, item.speaker_id) for item in results] == [
        ("Hello", 5250, "speaker_2"),
        ("Bye", 7000, None),
    ]
    assert results[0].metadata["native_diarization"]
    request = processor.apply_transcription_request.call_args.kwargs
    assert request["prompt"] == "SpeechScribe" and not Path(request["audio"]).exists()
    assert engine.transcribe([]) == []
    processor.decode.return_value = ["invalid"]
    with pytest.raises(RuntimeError, match="unparseable"):
        engine.transcribe([frame()])


@pytest.mark.parametrize(
    "class_name,dependency",
    [("WhisperASREngine", "faster_whisper"), ("VibeVoiceASREngine", "transformers")],
)
def test_missing_asr_dependencies_are_actionable(monkeypatch, class_name, dependency):
    import sys

    monkeypatch.setitem(sys.modules, dependency, None)
    with pytest.raises(RuntimeError, match="requires"):
        getattr(engines, class_name)({})


def test_asr_factory_and_invalid_pcm(monkeypatch, tmp_path):
    for name, cls in [
        ("whisper", "WhisperASREngine"),
        ("vibevoice", "VibeVoiceASREngine"),
        ("vibevoice_asr", "VibeVoiceASREngine"),
    ]:
        factory = Mock()
        monkeypatch.setattr(engines, cls, factory)
        assert engines.create_asr_engine(name, {}) == factory.return_value
    with pytest.raises(NotImplementedError):
        engines.create_asr_engine("missing", {})
    with pytest.raises(ValueError, match="At least one"):
        engines.write_frames_to_wav([], tmp_path / "bad.wav")
    invalid = frame()
    invalid.sample_rate = 0
    assert engines.audio_frames_duration_ms([invalid]) == 0
    with pytest.raises(ValueError, match="invalid sample rate"):
        engines.write_frames_to_wav([invalid], tmp_path / "bad.wav")
