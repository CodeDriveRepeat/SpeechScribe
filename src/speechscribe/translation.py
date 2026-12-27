"""Local text translation using Marian language-pair models."""

import re
import tempfile
from pathlib import Path


class MarianTranslator:
    def __init__(self, config):
        self.config = config
        self.models = {}

    def translate(self, text, source_language, target_language):
        if not all(
            isinstance(code, str) and re.fullmatch(r"[a-z]{2,3}", code)
            for code in (source_language, target_language)
        ):
            raise ValueError(
                "Translation requires explicit ISO language codes, e.g. en and fr"
            )
        if source_language == target_language or not text.strip():
            return text
        pair = (source_language, target_language)
        if pair not in self.models:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Install SpeechScribe's local extra for translation"
                ) from exc
            model_id = f"Helsinki-NLP/opus-mt-{source_language}-{target_language}"
            from huggingface_hub.constants import HF_HUB_CACHE

            prepared = (
                Path(HF_HUB_CACHE)
                / "speechscribe-marian"
                / f"{source_language}-{target_language}"
            )
            source = str(prepared) if prepared.is_dir() else model_id
            options = {"local_files_only": self.config.get("local_files_only", False)}
            try:
                tokenizer = AutoTokenizer.from_pretrained(source, **options)
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    source, use_safetensors=True, **options
                )
            except OSError as exc:
                raise RuntimeError(
                    f"Translation model {model_id} is unavailable; cache a supported pair before offline use"
                ) from exc
            if not prepared.is_dir():
                # Hub-converted Marian weights may live on a PR ref unavailable to offline resolution.
                prepared.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=prepared.parent) as temporary:
                    tokenizer.save_pretrained(temporary)
                    model.save_pretrained(temporary, safe_serialization=True)
                    try:
                        Path(temporary).rename(prepared)
                    except FileExistsError:
                        pass
            device = self.config.get("device", "cpu")
            if device == "vulkan":
                device = "cpu"  # Vulkan applies to whisper.cpp; Marian uses PyTorch.
            if device == "auto":
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            model.eval()
            self.models[pair] = (tokenizer, model)
        tokenizer, model = self.models[pair]
        inputs = tokenizer(text, return_tensors="pt", truncation=False)
        if inputs["input_ids"].shape[-1] > tokenizer.model_max_length:
            raise ValueError(
                "Transcript segment exceeds the translation model's input limit"
            )
        inputs = inputs.to(model.device)
        import torch

        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=512)
        if len(output[0]) > 512 or output[0][-1].item() != model.config.eos_token_id:
            raise RuntimeError(
                "Translation reached its output limit; split the transcript segment"
            )
        return tokenizer.decode(output[0], skip_special_tokens=True)
