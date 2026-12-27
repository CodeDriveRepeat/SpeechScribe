import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speechscribe.voice_synthesis import VoiceSynthesizer


@pytest.fixture
def voice(monkeypatch):
    monkeypatch.setattr(
        VoiceSynthesizer,
        "_check_available_engines",
        lambda self: dict.fromkeys(
            ["coqui_tts", "freevc", "elevenlabs", "azure_speech", "so_vits_svc", "rvc"],
            True,
        ),
    )
    return VoiceSynthesizer({})


@pytest.mark.parametrize(
    "engine,method",
    [
        ("coqui_tts", "_coqui_tts"),
        ("elevenlabs", "_elevenlabs_tts"),
        ("azure_speech", "_azure_tts"),
    ],
)
def test_synthesis_dispatch(voice, monkeypatch, tmp_path, engine, method):
    output = tmp_path / "speech.wav"
    backend = Mock(return_value=output)
    monkeypatch.setattr(voice, method, backend)
    assert (
        voice.text_to_speech(
            "Hello.", output, engine=engine, quality="low", fix_speed=False
        )
        == output
    )
    backend.assert_called_once_with(
        "Hello.", output, "default", fix_speed=False, quality="low"
    )
    voice.available_engines[engine] = False
    with pytest.raises(ValueError, match="not available"):
        voice.text_to_speech("Hello", output, engine=engine)


@pytest.mark.parametrize(
    "speakers,name,language",
    [
        ([], "default", None),
        (["alice", "bob"], "default", "fr"),
        (["alice", "bob"], "bob", "en"),
    ],
)
def test_coqui_options(
    voice, install_modules, tmp_path, monkeypatch, speakers, name, language
):
    backend = Mock(
        is_multi_speaker=bool(speakers),
        speakers=speakers,
        is_multi_lingual=bool(language),
    )
    factory = Mock(return_value=backend)
    install_modules({"TTS.api": {"TTS": factory}})
    speed = Mock()
    monkeypatch.setattr(voice, "_fix_audio_speed", speed)
    output = tmp_path / "nested" / "speech.wav"
    voice._coqui_tts("Hello", output, name, language=language)
    expected = {"text": "Hello", "file_path": str(output)}
    if speakers:
        expected["speaker"] = speakers[0] if name == "default" else name
    if language:
        expected["language"] = language
    backend.tts_to_file.assert_called_once_with(**expected)
    speed.assert_called_once_with(output)
    with pytest.raises(ValueError, match="speaker"):
        voice._coqui_tts("Hello", output, "missing")
    assert voice.get_available_voices() == (speakers or ["default"])
    factory.side_effect = RuntimeError("offline")
    assert voice.get_available_voices() == []
    assert voice.get_available_models() == []


def test_elevenlabs_credentials_and_failures(
    voice, install_modules, monkeypatch, tmp_path
):
    generate, save, key = Mock(return_value=b"audio"), Mock(), Mock()
    install_modules(
        {
            "elevenlabs": {
                "generate": generate,
                "save": save,
                "set_api_key": key,
                "voices": lambda: [SimpleNamespace(name="alice")],
            }
        }
    )
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="API key required"):
        voice._elevenlabs_tts("Hello", tmp_path / "out.wav", "alice")
    assert voice.get_available_voices("elevenlabs") == []
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    output = tmp_path / "out.wav"
    assert voice._elevenlabs_tts("Hello", output, "alice") == output
    generate.assert_called_once_with(
        text="Hello", voice="alice", model="eleven_monolingual_v1"
    )
    save.assert_called_once_with(b"audio", str(output))
    assert voice.get_available_voices("elevenlabs") == ["alice"]
    key.side_effect = RuntimeError("bad key")
    assert voice.get_available_voices("elevenlabs") == []
    assert voice.get_available_voices("unknown") == []


def test_azure_synthesis_contract(voice, install_modules, monkeypatch, tmp_path):
    result = SimpleNamespace(reason="complete")
    synth = Mock()
    synth.speak_text_async.return_value.get.return_value = result
    factory = Mock(return_value=synth)
    install_modules(
        {
            "azure.cognitiveservices.speech": {
                "SpeechConfig": Mock(),
                "SpeechSynthesizer": factory,
                "audio": SimpleNamespace(AudioOutputConfig=Mock()),
                "ResultReason": SimpleNamespace(SynthesizingAudioCompleted="complete"),
            }
        }
    )
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)
    output = tmp_path / "out.wav"
    with pytest.raises(RuntimeError, match="credentials required"):
        voice._azure_tts("Hello", output, "alice")
    assert (
        voice._azure_tts(
            "Hello", output, "alice", subscription_key="key", region="region"
        )
        == output
    )
    synth.speak_text_async.assert_called_once_with("Hello")
    result.reason = "canceled"
    with pytest.raises(RuntimeError, match="canceled"):
        voice._azure_tts(
            "Hello", output, "alice", subscription_key="key", region="region"
        )


@pytest.mark.parametrize(
    "quality,rate",
    [
        ("low", 16000),
        ("medium", 22050),
        ("high", 44100),
        ("ultra", 48000),
        ("invalid", 22050),
    ],
)
def test_quality_presets(voice, quality, rate):
    voice.set_voice_quality(quality)
    assert voice.voice_quality["sample_rate"] == rate
    assert voice._get_training_parameters(quality)["sample_rate"] > 0
    assert voice._get_enhanced_training_parameters(quality)["sample_rate"] > 0
    assert 0 < voice._get_quality_threshold(quality) < 1
    assert 0 < voice._get_naturalness_threshold(quality) < 1
    assert voice._get_enhanced_cloning_parameters()["natural_pauses"]


@pytest.mark.parametrize("score", [0.2, 0.65, 0.75, 0.9])
def test_quality_recommendations(voice, score):
    metrics = dict.fromkeys(
        ["naturalness_score", "pitch_score", "timing_score", "overall_score"], score
    )
    feedback = voice._generate_voice_quality_feedback(metrics)
    assert set(feedback) == {"naturalness", "pitch", "timing"}
    assert voice._get_voice_improvement_recommendations(metrics)
    assert voice._get_usage_recommendations({"audio_quality_score": score})
    recommendations = voice._get_naturalness_usage_recommendations(
        {"naturalness_score": score}
    )
    assert ("Excellent" in recommendations[0]) == (score >= 0.8)


@pytest.mark.parametrize(
    "rate,depth,duration,channels,codec,expected_score",
    [
        (48000, 24, 4, 1, "pcm_s24le", 0.95),
        (44100, 16, 10, 2, "mp3", 0.78),
        (22050, 8, 20, 1, "opus", 0.51),
        (16000, 16, 80, 2, "unknown", 0.43),
        (8000, 8, 0, 0, "aac", 0.08),
    ],
)
def test_audio_metadata_scoring(
    voice, monkeypatch, tmp_path, rate, depth, duration, channels, codec, expected_score
):
    payload = {
        "streams": [
            {"codec_type": "video"},
            {
                "codec_type": "audio",
                "sample_rate": str(rate),
                "bits_per_sample": depth,
                "channels": channels,
                "codec_name": codec,
            },
        ],
        "format": {"duration": str(duration)},
    }
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps(payload)))
    monkeypatch.setattr(subprocess, "run", run)
    scores = [
        voice._analyze_audio_quality(tmp_path / "in.wav"),
        voice._analyze_audio_for_naturalness(tmp_path / "in.wav"),
        voice._analyze_generated_audio_quality(tmp_path / "in.wav"),
    ]
    for data, key in zip(scores, ["score", "naturalness_score", "overall_score"]):
        assert 0 <= data[key] <= 1
        assert data["sample_rate"] == rate
        assert data["duration"] == duration
    assert scores[0]["score"] == pytest.approx(expected_score)
    run.return_value.stdout = '{"streams": []}'
    assert voice._analyze_audio_quality(tmp_path)["score"] == 0
    assert voice._analyze_audio_for_naturalness(tmp_path)["naturalness_score"] == 0
    assert voice._analyze_generated_audio_quality(tmp_path)["overall_score"] == 0
    run.side_effect = OSError("probe failed")
    assert voice._analyze_audio_quality(tmp_path)["reason"] == "Analysis failed"
    assert voice._analyze_audio_for_naturalness(tmp_path)["reason"] == "Analysis failed"
    assert "probe failed" in voice._analyze_generated_audio_quality(tmp_path)["error"]


@pytest.mark.parametrize("enhanced", [False, True])
def test_reference_profile_keeps_metadata_and_best_audio(
    voice, install_modules, monkeypatch, tmp_path, enhanced
):
    install_modules({"TTS.api": {"TTS": Mock()}})
    good, poor, degraded = [
        tmp_path / f"{name}.wav" for name in ["good", "poor", "degraded"]
    ]
    for path in [good, poor, degraded]:
        path.write_bytes(path.name.encode())

    def analysis(path):
        return {
            "score": (
                0.1
                if path == poor
                else 0.6 if path.name == "voice_sample_002.wav" else 0.9
            ),
            "naturalness_score": (
                0.1
                if path == poor
                else 0.6 if path.name == "voice_sample_002.wav" else 0.9
            ),
        }

    monkeypatch.setattr(voice, "_analyze_audio_quality", analysis)
    monkeypatch.setattr(voice, "_analyze_audio_for_naturalness", analysis)
    monkeypatch.setattr(
        voice,
        "_prepare_audio_for_training",
        lambda src, dst, quality: shutil.copyfile(src, dst),
    )
    monkeypatch.setattr(
        voice,
        "_prepare_audio_for_naturalness_training",
        lambda src, dst, quality: shutil.copyfile(src, dst),
    )
    method = voice.train_voice_model_enhanced if enhanced else voice.train_voice_model
    output = tmp_path / "profile"
    assert method([good, poor, degraded], output) == output
    metadata = json.loads((output / "voice_metadata.json").read_text())
    assert metadata["artifact_type"] == "reference_voice_profile"
    assert metadata["weights_trained"] is False
    assert metadata["training_files"] == 1
    assert metadata["rejected_files"] == [poor.name, degraded.name]
    assert (output / "voice_model/main_voice.wav").read_bytes() == good.read_bytes()
    assert (
        "good" not in (output / "voice_index.txt").read_text()
    )  # index uses normalized sample names
    with pytest.raises(RuntimeError, match="No audio files met"):
        method([poor], tmp_path / "empty")
    with pytest.raises((RuntimeError, ValueError), match="not available"):
        method([good], output, engine="missing")


@pytest.mark.parametrize(
    "method", ["_prepare_audio_for_training", "_prepare_audio_for_naturalness_training"]
)
@pytest.mark.parametrize(
    "failure",
    [None, OSError("missing ffmpeg"), subprocess.CalledProcessError(1, "ffmpeg")],
)
def test_audio_preparation_fallbacks(voice, monkeypatch, tmp_path, method, failure):
    source, target = tmp_path / "in.wav", tmp_path / "out.wav"
    source.write_bytes(b"reference")
    run = Mock(side_effect=failure)
    monkeypatch.setattr(subprocess, "run", run)
    getattr(voice, method)(source, target, "high")
    assert run.call_args.args[0][0] == "ffmpeg"
    if failure:
        assert target.read_bytes() == b"reference"
    else:
        assert "48000" in run.call_args.args[0] or "44100" in run.call_args.args[0]


def test_voice_discovery_and_use(voice, monkeypatch, tmp_path, install_modules):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    profile = tmp_path / "voices/alice"
    profile.mkdir(parents=True)
    (profile / "voice_metadata.json").write_text(
        json.dumps({"name": "alice", "engine": "coqui_tts"})
    )
    broken = tmp_path / "voices/broken"
    broken.mkdir()
    (broken / "voice_metadata.json").write_text("bad json")
    assert voice._find_voice_model("missing") is None
    assert voice._find_voice_model("broken")["engine"] == "unknown"
    clone = Mock(return_value=tmp_path / "out.wav")
    monkeypatch.setattr(voice, "_coqui_voice_cloning", clone)
    assert (
        voice.use_trained_voice("alice", "Hello", tmp_path / "out.wav")
        == tmp_path / "out.wav"
    )
    assert clone.call_args.args[0] == profile / "voice_model/main_voice.wav"
    for name in ["broken", "missing"]:
        with pytest.raises(RuntimeError):
            voice.use_trained_voice(name, "Hello", tmp_path / "out.wav")
    metrics = {
        "overall_score": 0.8,
        "naturalness_score": 0.8,
        "pitch_score": 0.8,
        "timing_score": 0.8,
    }
    monkeypatch.setattr(voice, "_analyze_generated_audio_quality", lambda path: metrics)
    result = voice.test_voice_quality("alice")
    assert result["quality_metrics"] == metrics
    assert result["output_path"] == "test_output_alice.wav"
    with pytest.raises(RuntimeError, match="not found"):
        voice.test_voice_quality("missing")
    install_modules(
        {
            "TTS.api": {
                "TTS": lambda: SimpleNamespace(
                    list_models=lambda: [
                        "vits",
                        "unrelated",
                        "your_tts",
                        "fast_pitch",
                        "tacotron2",
                    ]
                )
            }
        }
    )
    assert voice.get_available_models() == [
        "vits",
        "your_tts",
        "fast_pitch",
        "tacotron2",
    ]
    assert voice.get_engine_info()["freevc"]["offline"]


@pytest.mark.parametrize(
    "emotion",
    [
        "Happy",
        "Sad",
        "Angry",
        "Fearful",
        "Disgusted",
        "Surprised",
        "Neutral",
        "unknown",
    ],
)
def test_ssml_preserves_words_and_expression(voice, emotion):
    text = "amazing day. sad news! Are you worried? we love this wonderful great new place with 42 very very good seats today"
    ssml = voice._create_advanced_ssml(text, emotion, "strong", 0.7, -2)
    clean = voice._extract_clean_text_from_ssml(ssml)
    assert "42" in clean and "seats today" in clean
    assert ssml.startswith("<speak ") and ssml.endswith("</speak>")
    assert 'pitch="-4%"' in ssml and 'rate="0.7"' in ssml
    enhanced = voice._enhance_text_for_natural_speech(
        text, emotion=emotion, speed=1.5, pitch=2, emphasis="strong"
    )
    assert "amazing" in enhanced and "prosody" in enhanced
    assert voice._get_emphasis_level("normal") is None
    assert voice._process_sentence_for_ssml(" ", 0, emotion, 1, 0) == ""


@pytest.mark.parametrize("speed,expected", [(0.5, "slow"), (1, None), (1.5, "fast")])
def test_text_controls_and_ssml_parameters(voice, speed, expected):
    text = voice._apply_speed_enhancement("hello", speed)
    assert ("prosody" in text) == bool(expected)
    for pitch in [-3, 0, 3]:
        assert "hello" in voice._apply_pitch_enhancement("hello", pitch)
    for emphasis in ["weak", "moderate", "normal", "unknown"]:
        assert "hello" in voice._apply_emphasis_enhancement("hello", emphasis)
    for rate, value in [
        ("fast", 1.3),
        ("slow", 0.7),
        ("medium", 1),
        ("1.2", 1.2),
        ("bad", 1),
    ]:
        assert (
            voice._extract_tts_parameters_from_ssml(
                f'<prosody rate="{rate}" pitch="-5%">hello</prosody>'
            )["speed"]
            == value
        )
    assert (
        voice._extract_tts_parameters_from_ssml(
            '<prosody pitch="bad%">hello</prosody>'
        )["length_scale"]
        == 1.1
    )
    assert voice._extract_tts_parameters_from_ssml("hello")["speed"] == 1


@pytest.mark.parametrize("speakers", [["p225"], ["other"], []])
def test_advanced_tts_and_fallback(
    voice, install_modules, monkeypatch, tmp_path, speakers
):
    backend = Mock(speakers=speakers)
    factory = Mock(return_value=backend)
    install_modules({"TTS.api": {"TTS": factory}})
    monkeypatch.setattr(voice, "_fix_audio_speed", Mock())
    output = tmp_path / "out.wav"
    assert voice.create_expressive_speech("Hello", output) == output
    assert backend.tts_to_file.call_args.kwargs["text"] == "Hello"
    assert backend.tts_to_file.call_args.kwargs.get("speaker") == (
        "p225" if speakers == ["p225"] else None
    )
    factory.side_effect = RuntimeError("models unavailable")
    fallback = Mock(return_value=output)
    monkeypatch.setattr(voice, "text_to_speech", fallback)
    assert voice.create_expressive_speech("Hello", output) == output
    fallback.assert_called_once()
    assert (
        voice.create_expressive_speech("Hello", output, engine="azure_speech") == output
    )
    regular_clone = Mock(return_value=output)
    monkeypatch.setattr(voice, "_coqui_voice_cloning", regular_clone)
    assert (
        voice._enhance_voice_cloning_quality(tmp_path / "ref.wav", "Hello", output)
        == output
    )
    regular_clone.assert_called_once()


def test_ffmpeg_postprocessing_preserves_original_on_failure(
    voice, monkeypatch, tmp_path
):
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"original")

    def run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"processed")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    voice._fix_audio_speed(audio)
    assert audio.read_bytes() == b"processed"
    voice._enhance_audio_naturalness(audio, {})
    assert audio.read_bytes() == b"processed"
    for failure in [OSError("unavailable"), subprocess.CalledProcessError(1, "ffmpeg")]:
        monkeypatch.setattr(subprocess, "run", Mock(side_effect=failure))
        voice._fix_audio_speed(audio)
        voice._enhance_audio_naturalness(audio, {})
        assert audio.read_bytes() == b"processed"
