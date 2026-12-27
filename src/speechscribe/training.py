"""Fine-tune a Coqui Tacotron2 model from transcribed LJSpeech-style recordings."""

import csv
import json
import wave
from pathlib import Path


def validate_dataset(dataset, sample_rate):
    dataset = Path(dataset).resolve()
    records = []
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="|"):
            if len(row) != 3 or not row[1].strip() or not row[2].strip():
                raise ValueError(
                    "metadata.csv rows must contain id|text|normalized_text"
                )
            identifier = row[0]
            if (
                not identifier
                or Path(identifier).name != identifier
                or identifier in {".", ".."}
            ):
                raise ValueError(
                    "Sample IDs must be simple filenames without extensions or directories"
                )
            audio = (dataset / "wavs" / f"{identifier}.wav").resolve()
            if not audio.is_relative_to(dataset) or not audio.is_file():
                raise ValueError(f"Missing or unsafe dataset audio: {identifier}")
            if identifier in records:
                raise ValueError(f"Duplicate sample ID: {identifier}")
            with wave.open(str(audio), "rb") as source:
                if (
                    source.getnchannels(),
                    source.getsampwidth(),
                    source.getframerate(),
                ) != (1, 2, sample_rate) or source.getnframes() == 0:
                    raise ValueError(
                        f"{identifier} must be nonempty mono 16-bit PCM at {sample_rate} Hz"
                    )
            records.append(identifier)
    if len(records) < 2:
        raise ValueError("Provide at least two transcribed recordings for fine-tuning")
    return records


def fine_tune(dataset, config_path, checkpoint, output_dir, epochs=1, batch_size=2):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    dataset, config_path, checkpoint, output_dir = [
        Path(path).resolve() for path in (dataset, config_path, checkpoint, output_dir)
    ]
    if not config_path.is_file() or not checkpoint.is_file():
        raise ValueError("A pretrained config and matching checkpoint are required")
    if (
        output_dir == dataset
        or dataset.is_relative_to(output_dir)
        or output_dir.is_relative_to(dataset)
    ):
        raise ValueError("Training output must be separate from the input dataset")
    if checkpoint.is_relative_to(output_dir) or config_path.is_relative_to(output_dir):
        raise ValueError("Training output must not contain pretrained inputs")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Training output directory must be empty")
    try:
        from trainer import Trainer, TrainerArgs
        from TTS.config import load_config
        from TTS.config.shared_configs import BaseDatasetConfig
        from TTS.tts.datasets import load_tts_samples
        from TTS.tts.models import setup_model
    except ImportError as exc:
        raise RuntimeError("Install SpeechScribe's voice extra for training") from exc
    config = load_config(str(config_path))
    if config.model.lower() != "tacotron2" or getattr(
        config, "use_speaker_embedding", False
    ):
        raise ValueError(
            "Fine-tuning currently supports single-speaker Tacotron2 checkpoints"
        )
    records = validate_dataset(dataset, config.audio.sample_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.datasets = [
        BaseDatasetConfig(
            formatter="ljspeech",
            dataset_name="speechscribe",
            path=str(dataset),
            meta_file_train="metadata.csv",
            language="en",
        )
    ]
    config.epochs = epochs
    config.batch_size = min(batch_size, len(records))
    config.num_loader_workers = 0
    config.num_eval_loader_workers = 0
    config.run_eval = False
    config.test_sentences = []
    config.test_delay_epochs = epochs + 1
    config.output_path = str(output_dir)
    config.run_name = "speechscribe_finetune"
    config.dashboard_logger = "tensorboard"
    config.logger_uri = None
    config.phoneme_cache_path = str(output_dir / "phoneme_cache")
    config.audio.resample = False
    samples, _ = load_tts_samples(config, eval_split=False)
    model = setup_model(config)
    from trainer.io import load_fsspec

    pretrained = load_fsspec(str(checkpoint), map_location="cpu")
    model.load_state_dict(pretrained["model"], strict=True)
    del pretrained
    trainer = Trainer(
        TrainerArgs(restore_path=str(checkpoint)),
        config,
        str(output_dir),
        model=model,
        train_samples=samples,
        parse_command_line_args=False,
    )
    trainer.fit()
    if trainer.total_steps_done < 1:
        raise RuntimeError(
            "No optimizer steps completed; no trained model will be registered"
        )
    trainer.save_checkpoint(log_artifact=False)
    run_dir = Path(trainer.output_path)
    candidates = list(run_dir.glob("checkpoint_*.pth"))
    if not candidates:
        raise RuntimeError("Trainer produced no checkpoint")
    trained_checkpoint = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    manifest = {
        "artifact_type": "fine_tuned_model",
        "weights_trained": True,
        "engine": "coqui_tts",
        "model": config.model,
        "optimizer_steps": trainer.total_steps_done,
        "checkpoint": str(trained_checkpoint.relative_to(output_dir)),
        "config": str((run_dir / "config.json").relative_to(output_dir)),
        "training_samples": len(records),
        "epochs": epochs,
    }
    (output_dir / "model.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return output_dir


def speak_model(model_dir, text, output_path):
    model_dir = Path(model_dir).resolve()
    manifest = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    if manifest.get("artifact_type") != "fine_tuned_model" or not manifest.get(
        "weights_trained"
    ):
        raise ValueError("Select a fine-tuned model, not a reference voice profile")
    paths = [(model_dir / manifest[key]).resolve() for key in ("checkpoint", "config")]
    if any(not path.is_relative_to(model_dir) or not path.is_file() for path in paths):
        raise ValueError("Trained model files must exist inside its directory")
    output_path = Path(output_path).resolve()
    if output_path.is_relative_to(model_dir):
        raise ValueError("Write synthesized audio outside the trained model directory")
    if output_path.suffix.lower() != ".wav":
        raise ValueError("Synthesized model output must be a WAV file")
    import tempfile

    from TTS.api import TTS

    tts = TTS(model_path=str(paths[0]), config_path=str(paths[1]), progress_bar=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        suffix=".wav", dir=output_path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        tts.tts_to_file(text=text, file_path=str(temporary))
        with wave.open(str(temporary), "rb") as audio:
            if audio.getnframes() == 0:
                raise RuntimeError("Trained model produced empty audio")
        temporary.replace(output_path)
        return output_path
    finally:
        temporary.unlink(missing_ok=True)
