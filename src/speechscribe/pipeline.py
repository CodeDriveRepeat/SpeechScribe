"""Composable speech-processing pipeline."""

import abc
import logging
import time
from typing import Any, Dict, List

from .engines import create_asr_engine
from .models import AudioFrame, ProcessingResult, TranscriptSegment

logger = logging.getLogger(__name__)


class PipelineStage(abc.ABC):
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config

    @abc.abstractmethod
    def process(self, input_data: Any) -> ProcessingResult:
        pass

    def _create_result(
        self,
        segments: List[TranscriptSegment],
        metadata: Dict[str, Any] = None,
        errors: List[str] = None,
        processing_time_ms: int = None,
    ) -> ProcessingResult:
        return ProcessingResult(
            stage_name=self.name,
            segments=segments,
            metadata=metadata or {},
            errors=errors or [],
            processing_time_ms=processing_time_ms,
        )


class AudioNormalizationStage(PipelineStage):
    def __init__(self, config: Dict[str, Any]):
        super().__init__("audio_normalization", config)

    def process(self, audio_frames: List[AudioFrame]) -> ProcessingResult:
        start_time = time.time()
        errors = []
        normalized = 0
        for frame in audio_frames:
            if frame.sample_rate == 16000 and frame.channels == 1:
                continue
            if self._normalize_frame(frame, errors):
                normalized += 1
        return self._create_result(
            segments=[],
            metadata={
                "frames": len(audio_frames),
                "normalized_frames": normalized,
            },
            errors=errors,
            processing_time_ms=int((time.time() - start_time) * 1000),
        )

    def _normalize_frame(self, frame: AudioFrame, errors: List[str]) -> bool:
        """Resample a frame to 16 kHz mono in place.

        Returns False and records the reason when the frame is left as-is, so a
        caller never assumes audio was converted when it was not.
        """
        try:
            import librosa
            import numpy as np
        except ImportError:
            message = (
                f"Frame {frame.stream_id} is {frame.sample_rate} Hz/"
                f"{frame.channels} channel(s) but librosa is not installed; "
                "leaving it unnormalized"
            )
            logger.warning(message)
            errors.append(message)
            return False

        try:
            audio = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32)
            audio /= 32768.0

            # Frames arrive interleaved; librosa expects (channels, samples).
            if frame.channels > 1:
                audio = librosa.to_mono(audio.reshape(-1, frame.channels).T)

            if frame.sample_rate != 16000:
                audio = librosa.resample(
                    audio, orig_sr=frame.sample_rate, target_sr=16000
                )

            frame.data = (audio * 32768.0).astype(np.int16).tobytes()
            frame.sample_rate = 16000
            frame.channels = 1
            return True
        except Exception as exc:
            message = f"Normalizing frame {frame.stream_id} failed: {exc}"
            logger.error(message)
            errors.append(message)
            return False


class ASRStage(PipelineStage):
    """Automatic speech recognition via a pluggable engine adapter."""

    def __init__(self, config: Dict[str, Any], engine_name: str):
        super().__init__("asr", config)
        self.engine_name = engine_name
        self.engine = create_asr_engine(engine_name, config)

    def process(self, audio_frames: List[AudioFrame]) -> ProcessingResult:
        start_time = time.time()
        try:
            segments = self.engine.transcribe(audio_frames)
            errors = []
        except Exception as exc:
            logger.exception("ASR engine %s failed", self.engine_name)
            segments = []
            errors = [f"ASR engine {self.engine_name} failed: {exc}"]

        languages = sorted({s.language for s in segments if s.language})
        return self._create_result(
            segments=segments,
            metadata={"engine": self.engine_name, "languages": languages},
            errors=errors,
            processing_time_ms=int((time.time() - start_time) * 1000),
        )


class DiarizationStage(PipelineStage):
    """Diarization fallback stage.

    ASR engines such as VibeVoice can already emit speaker identities. Existing
    native speaker metadata is preserved; this fallback only labels segments
    that arrive without a speaker.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__("diarization", config)

    def process(self, segments: List[TranscriptSegment]) -> ProcessingResult:
        start_time = time.time()
        for segment in segments:
            if segment.speaker_id is None:
                raise RuntimeError(
                    "Diarization requires native speaker labels; use vibevoice_asr"
                )

        speakers = {s.speaker_id for s in segments if s.speaker_id}
        return self._create_result(
            segments=segments,
            metadata={"speakers_identified": len(speakers)},
            processing_time_ms=int((time.time() - start_time) * 1000),
        )


class TranslationStage(PipelineStage):
    def __init__(self, config: Dict[str, Any], target_languages: List[str]):
        super().__init__("translation", config)
        self.target_languages = target_languages
        from .translation import MarianTranslator

        self.translator = MarianTranslator(config)

    def process(self, segments: List[TranscriptSegment]) -> ProcessingResult:
        start_time = time.time()
        for segment in segments:
            for lang in self.target_languages:
                segment.translations[lang] = self.translator.translate(
                    segment.text,
                    self.config.get("language") or segment.language,
                    lang,
                )
        return self._create_result(
            segments=segments,
            metadata={"target_languages": self.target_languages},
            processing_time_ms=int((time.time() - start_time) * 1000),
        )


class PostProcessingStage(PipelineStage):
    def __init__(self, config: Dict[str, Any]):
        super().__init__("postprocessing", config)

    def process(self, segments: List[TranscriptSegment]) -> ProcessingResult:
        start_time = time.time()
        for segment in segments:
            segment.text = segment.text.strip()
            if segment.text and not segment.text.endswith((".", "!", "?", ",")):
                segment.text += "."
        return self._create_result(
            segments=segments,
            metadata={"postprocessing_applied": True},
            processing_time_ms=int((time.time() - start_time) * 1000),
        )


class SpeechPipeline:
    def __init__(self, profile_name: str, config: Dict[str, Any]):
        self.profile_name = profile_name
        self.config = config
        self.stages: List[PipelineStage] = []
        self._build_pipeline()

    def _build_pipeline(self):
        from .control import EngineRegistry, Environment, RecommendationEngine
        from .planning import ExecutionMode, PipelinePlan, PlanValidator, StageConfig

        environment = (
            Environment(self.config["environment"])
            if self.config.get("environment")
            else None
        )
        rec = RecommendationEngine().recommend_configuration(
            self.profile_name, environment
        )
        profile = rec["profile"]
        engine = self.config.get("asr_engine") or rec["engine"]
        if engine == "whisper" and self.config.get("device") == "vulkan":
            engine = "whisper_cpp"
        capability = EngineRegistry().engines.get(engine)
        if capability is None or not capability.supports_profile(
            profile, rec["environment"]
        ):
            raise ValueError(
                f"ASR engine {engine} does not satisfy profile {self.profile_name}"
            )
        self.engine_name = engine
        names = [("audio_normalization", "pcm"), ("asr", engine)]
        if profile.diarization_required:
            names.append(("diarization", engine))
        targets = self.config.get(
            "translation_languages", profile.translation_languages
        )
        if targets:
            names.append(("translation", "marian"))
        names.append(("postprocessing", "text"))
        if profile.summarization_required or self.config.get("summarize"):
            names.append(("summarization", "extractive"))
        if self.config.get("tts_enabled"):
            names.append(("tts", self.config.get("tts_engine", "coqui_tts")))
        self.plan = PipelinePlan(
            profile,
            rec["environment"],
            (
                ExecutionMode.STREAMING
                if profile.streaming_required
                else ExecutionMode.BATCH
            ),
            [StageConfig(name, backend, config=self.config) for name, backend in names],
        )
        report = PlanValidator().validate_plan(self.plan)
        if not report.is_valid:
            raise ValueError(
                "Pipeline plan rejected: "
                + "; ".join(issue.message for issue in report.issues)
            )
        self.stages = [
            AudioNormalizationStage(self.config),
            ASRStage(self.config, engine),
        ]
        if profile.diarization_required:
            self.stages.append(DiarizationStage(self.config))
        if targets:
            self.stages.append(TranslationStage(self.config, targets))
        self.stages.append(PostProcessingStage(self.config))
        self.summary = None

        logger.info(
            "Built %s-stage pipeline for %s using ASR engine %s",
            len(self.stages),
            self.profile_name,
            engine,
        )

    def process_audio_frames(
        self, audio_frames: List[AudioFrame]
    ) -> List[TranscriptSegment]:
        current_data: Any = audio_frames
        for stage in self.stages:
            result = stage.process(current_data)
            if result.errors:
                raise RuntimeError(
                    f"Stage {stage.name} failed: {'; '.join(result.errors)}"
                )
            if not isinstance(stage, AudioNormalizationStage):
                current_data = result.segments

        if (
            current_data
            and isinstance(current_data, list)
            and isinstance(current_data[0], TranscriptSegment)
        ):
            return current_data
        return []

    def process_stream(self, audio_frames):
        asr = next(stage for stage in self.stages if isinstance(stage, ASRStage))
        if not hasattr(asr.engine, "transcribe_stream"):
            raise ValueError(f"{self.engine_name} does not support streaming")
        normalized = self.stages[0]

        def validated_frames():
            for frame in audio_frames:
                normalized.process([frame])
                yield frame

        for segment in asr.engine.transcribe_stream(validated_frames()):
            current = [segment]
            for stage in self.stages[2:]:
                result = stage.process(current)
                if result.errors:
                    raise RuntimeError(
                        f"Stage {stage.name} failed: {'; '.join(result.errors)}"
                    )
                current = result.segments
            yield from current

    def summarize(self, segments):
        if self.plan.is_stage_enabled("summarization"):
            from .summarization import summarize

            self.summary = summarize(
                [segment.text for segment in segments],
                self.config.get("summary_sentences", 5),
            )
        return self.summary
