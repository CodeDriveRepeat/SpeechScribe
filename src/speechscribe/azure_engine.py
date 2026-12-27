"""Azure continuous conversation transcription over normalized PCM streams."""

import os
import queue
import threading

from .models import TranscriptSegment


class AzureASREngine:
    name = "azure_speech"

    def __init__(self, config):
        self.config = config
        self.key = os.getenv("AZURE_SPEECH_KEY")
        self.region = os.getenv("AZURE_SPEECH_REGION")
        if not self.key or not self.region:
            raise ValueError(
                "Azure ASR requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION"
            )
        if config.get("local_files_only"):
            raise ValueError("Azure ASR cannot run in cache-only mode")

    def transcribe(self, frames):
        return list(self.transcribe_stream(iter(frames)))

    def transcribe_stream(self, frames):
        try:
            import azure.cognitiveservices.speech as sdk
        except ImportError as exc:
            raise RuntimeError("Install SpeechScribe's azure extra") from exc
        frames = iter(frames)
        first = next(frames, None)
        if first is None:
            return
        speech_config = sdk.SpeechConfig(subscription=self.key, region=self.region)
        language = self.config.get("azure_language", "en-US")
        speech_config.speech_recognition_language = language
        speech_config.set_property(
            sdk.PropertyId.SpeechServiceResponse_DiarizeIntermediateResults, "true"
        )
        stream = sdk.audio.PushAudioInputStream(
            sdk.audio.AudioStreamFormat(
                samples_per_second=16000, bits_per_sample=16, channels=1
            )
        )
        transcriber = sdk.transcription.ConversationTranscriber(
            speech_config=speech_config,
            audio_config=sdk.audio.AudioConfig(stream=stream),
        )
        events = queue.Queue()
        finished = object()
        stopped = threading.Event()
        fed = threading.Event()

        def recognized(event):
            result = event.result
            if (
                result.reason == sdk.ResultReason.RecognizedSpeech
                and result.text.strip()
            ):
                speaker = result.speaker_id
                if not speaker or speaker.lower() == "unknown":
                    events.put(
                        RuntimeError("Azure returned speech without a speaker ID")
                    )
                    return
                events.put(
                    TranscriptSegment(
                        session_id=first.session_id,
                        start_ms=first.timestamp_ms + int(result.offset / 10000),
                        end_ms=first.timestamp_ms
                        + int((result.offset + result.duration) / 10000),
                        text=result.text.strip(),
                        language=language.split("-")[0],
                        speaker_id=speaker,
                        speaker_label=speaker,
                        metadata={"engine": self.name},
                    )
                )

        def canceled(event):
            details = event.cancellation_details
            if details.reason == sdk.CancellationReason.Error:
                # SDK diagnostics may contain credentials or media URLs; expose only the error code.
                events.put(
                    RuntimeError(f"Azure transcription canceled: {details.error_code}")
                )
            events.put(finished)

        def feed():
            try:
                import itertools

                expected_ms = first.timestamp_ms
                for frame in itertools.chain([first], frames):
                    if stopped.is_set():
                        break
                    if (frame.sample_rate, frame.channels) != (16000, 1) or len(
                        frame.data
                    ) % 2:
                        raise ValueError(
                            "Azure requires signed 16-bit, 16 kHz mono PCM"
                        )
                    if (
                        frame.session_id != first.session_id
                        or abs(frame.timestamp_ms - expected_ms) > 1
                    ):
                        raise ValueError(
                            "Azure PCM frames must be contiguous and belong to one session"
                        )
                    stream.write(frame.data)
                    expected_ms += len(frame.data) * 1000 / 32000
            except Exception as exc:
                events.put(exc)
            finally:
                stream.close()
                fed.set()

        transcriber.transcribed.connect(recognized)
        transcriber.canceled.connect(canceled)
        transcriber.session_stopped.connect(lambda event: events.put(finished))
        writer = threading.Thread(target=feed, daemon=True)
        try:
            transcriber.start_transcribing_async().get()
            writer.start()
            while True:
                try:
                    event = events.get(
                        timeout=self.config.get("azure_result_timeout", 120)
                    )
                except queue.Empty:
                    if fed.is_set():
                        raise TimeoutError(
                            "Azure did not finish transcription after the input closed"
                        )
                    continue
                if event is finished:
                    break
                if isinstance(event, BaseException):
                    raise event
                yield event
        finally:
            stopped.set()
            stream.close()
            transcriber.stop_transcribing_async().get()
            if writer.ident is not None:
                writer.join(timeout=1)
