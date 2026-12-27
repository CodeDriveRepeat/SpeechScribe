from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speechscribe.translation import MarianTranslator


@pytest.mark.parametrize(
    "source,target", [(None, "en"), ("unknown", "fr"), ("en", "../fr"), ("EN", "fr")]
)
def test_translation_rejects_invalid_language_codes(source, target):
    with pytest.raises(ValueError, match="ISO language codes"):
        MarianTranslator({}).translate("Hello", source, target)


def test_identity_and_empty_text_need_no_model():
    subject = MarianTranslator({})
    assert subject.translate("Hello", "en", "en") == "Hello"
    assert subject.translate(" ", "en", "fr") == " "
    assert subject.models == {}


@pytest.fixture
def backend(install_modules, tmp_path):
    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    inputs = Inputs(input_ids=SimpleNamespace(shape=(1, 4)))
    tokenizer = Mock(model_max_length=10, return_value=inputs)
    tokenizer.decode.return_value = "Bonjour"
    model = Mock(device="cpu", config=SimpleNamespace(eos_token_id=2))
    model.generate.return_value = [[SimpleNamespace(item=lambda: 2)]]

    def save(directory, **kwargs):
        (Path(directory) / "saved.json").write_text("{}")

    tokenizer.save_pretrained.side_effect = save
    model.save_pretrained.side_effect = save
    factory = Mock(return_value=model)
    token_factory = Mock(return_value=tokenizer)
    install_modules(
        {
            "torch": {
                "inference_mode": nullcontext,
                "cuda": SimpleNamespace(is_available=lambda: False),
            },
            "transformers": {
                "AutoTokenizer": SimpleNamespace(from_pretrained=token_factory),
                "AutoModelForSeq2SeqLM": SimpleNamespace(from_pretrained=factory),
            },
            "huggingface_hub.constants": {"HF_HUB_CACHE": str(tmp_path)},
        }
    )
    return model, tokenizer, inputs, factory, token_factory


def test_translation_caches_safe_weights_and_reuses_model(backend, tmp_path):
    model, tokenizer, inputs, factory, token_factory = backend
    translator = MarianTranslator({"device": "auto", "local_files_only": True})
    assert translator.translate("Hello", "en", "fr") == "Bonjour"
    factory.assert_called_once_with(
        "Helsinki-NLP/opus-mt-en-fr", use_safetensors=True, local_files_only=True
    )
    prepared = tmp_path / "speechscribe-marian/en-fr"
    assert (prepared / "saved.json").is_file()
    assert translator.translate("Hello again", "en", "fr") == "Bonjour"
    assert factory.call_count == 1
    MarianTranslator({"local_files_only": True}).translate("Hello", "en", "fr")
    assert factory.call_args.args[0] == str(prepared)
    assert tokenizer.call_args.kwargs["truncation"] is False
    assert model.generate.call_args.kwargs["max_new_tokens"] == 512


def test_translation_reports_missing_models_and_length_limits(backend):
    model, tokenizer, inputs, factory, token_factory = backend
    translator = MarianTranslator({})
    inputs["input_ids"].shape = (1, 11)
    with pytest.raises(ValueError, match="input limit"):
        translator.translate("long text", "en", "fr")
    model.generate.assert_not_called()
    inputs["input_ids"].shape = (1, 4)
    model.generate.return_value = [[SimpleNamespace(item=lambda: 3)]]
    with pytest.raises(RuntimeError, match="output limit"):
        translator.translate("Hello", "en", "fr")
    factory.side_effect = OSError("not cached")
    with pytest.raises(RuntimeError, match="unavailable"):
        MarianTranslator({}).translate("Hello", "en", "de")


def test_missing_translation_runtime_is_actionable(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="local extra"):
        MarianTranslator({}).translate("Hello", "en", "fr")


def test_vulkan_asr_keeps_marian_on_cpu(backend):
    model, _, _, _, _ = backend
    assert (
        MarianTranslator({"device": "vulkan"}).translate("Hello", "en", "fr")
        == "Bonjour"
    )
    model.to.assert_called_once_with("cpu")
