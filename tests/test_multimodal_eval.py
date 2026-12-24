"""Tests for the Phase 10 multimodal evaluation module."""

from __future__ import annotations

import json
import random
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tiny_llm.multimodal_eval import (
    DEFAULT_UTTERANCES,
    NearestCentroidClassifier,
    RuleResponder,
    TinyDigitClassifier,
    _get_font,
    generate_digit_dataset,
    generate_tone_wav,
    generate_ui_dataset,
    generate_ui_screenshot,
    ground_element,
    main,
    render_digit_image,
    render_text_template,
    resolve_query_to_label,
    run_audio_evaluation,
    run_multimodal_eval,
    run_ocr_evaluation,
    run_ui_grounding_evaluation,
    run_voice_turn,
    template_match,
    wav_duration_s,
    word_error_rate,
)


def test_render_digit_image_shape_and_determinism():
    rng_a = random.Random(7)
    rng_b = random.Random(7)
    image_a = render_digit_image(3, rng_a, image_size=28, noise=0.0)
    image_b = render_digit_image(3, rng_b, image_size=28, noise=0.0)
    assert image_a.shape == (28, 28)
    assert image_a.dtype == np.float32
    assert 0.0 <= float(image_a.min()) <= float(image_a.max()) <= 1.0
    assert float(image_a.max()) > 0.5
    assert np.array_equal(image_a, image_b)

    noisy = render_digit_image(3, random.Random(7), noise=0.2)
    assert noisy.shape == (28, 28)
    assert not np.array_equal(image_a, noisy)
    assert 0.0 <= float(noisy.min()) <= float(noisy.max()) <= 1.0

    with pytest.raises(ValueError):
        render_digit_image(10, random.Random(0))
    with pytest.raises(ValueError):
        render_digit_image(1, random.Random(0), image_size=4)


def test_digit_dataset_and_classifier_learns():
    X_train, y_train = generate_digit_dataset(120, seed=11)
    X_test, y_test = generate_digit_dataset(40, seed=12)
    assert X_train.shape == (120, 784)
    assert X_test.shape == (40, 784)
    assert set(y_train.tolist()) == set(range(10))
    assert set(y_test.tolist()) == set(range(10))

    classifier = TinyDigitClassifier(input_dim=784, hidden_dim=32, seed=11)
    assert classifier.num_params() == 784 * 32 + 32 + 32 * 10 + 10
    info = classifier.fit(
        X_train, y_train, epochs=8, batch_size=16, lr=0.01, seed=11
    )
    assert info["epochs"] == 8
    assert len(classifier.loss_history) == 8
    assert classifier.loss_history[-1] <= classifier.loss_history[0]
    accuracy = classifier.accuracy(X_test, y_test)
    assert accuracy > 0.6
    probs = classifier.predict_proba(X_test[:3])
    assert probs.shape == (3, 10)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    centroid = NearestCentroidClassifier()
    centroid.fit(X_train, y_train)
    assert centroid.accuracy(X_test, y_test) > 0.3

    with pytest.raises(ValueError):
        classifier.fit(X_train[:5], y_train[:4], epochs=1)
    with pytest.raises(ValueError):
        classifier.fit(X_train[:5, :10], y_train[:5], epochs=1)


def test_run_ocr_evaluation_schema():
    result = run_ocr_evaluation(
        num_train=100, num_test=30, epochs=5, seed=1337, noise_level=0.3
    )
    assert result["num_train"] == 100
    assert result["num_test"] == 30
    assert result["model"]["params"] > 0
    assert 0.0 <= result["mlp"]["clean_accuracy"] <= 1.0
    assert 0.0 <= result["mlp"]["noisy_accuracy"] <= 1.0
    assert 0.0 <= result["centroid"]["clean_accuracy"] <= 1.0
    assert len(result["mlp"]["confusion"]) == 10
    assert set(result["mlp"]["per_digit_accuracy"]) == {
        str(digit) for digit in range(10)
    }
    assert result["mlp"]["clean_accuracy"] > 0.6


def test_template_match_locates_rendered_text():
    image = Image.new("RGB", (320, 120), (245, 245, 248))
    draw = ImageDraw.Draw(image)
    font = _get_font(18)
    text = "Save"
    position = (60, 40)
    draw.text(position, text, font=font, fill=(20, 20, 25))
    bbox = draw.textbbox(position, text, font=font)
    template = render_text_template(text, font_size=18)
    match = template_match(image, template)
    assert match is not None
    assert match["score"] > 0.8
    pred = match["bbox"]
    assert abs(pred[0] - bbox[0]) <= 3
    assert abs(pred[1] - bbox[1]) <= 3
    assert abs((pred[2] - pred[0]) - (bbox[2] - bbox[0])) <= 4
    assert abs((pred[3] - pred[1]) - (bbox[3] - bbox[1])) <= 4

    dark = Image.new("RGB", (320, 120), (28, 30, 36))
    dark_draw = ImageDraw.Draw(dark)
    dark_draw.text(position, text, font=font, fill=(238, 240, 246))
    dark_match = template_match(dark, template)
    assert dark_match is not None
    assert dark_match["score"] > 0.8
    assert abs(dark_match["bbox"][0] - bbox[0]) <= 3

    assert template_match(Image.new("RGB", (10, 10), (0, 0, 0)), template) is None


def test_resolve_query_to_label():
    labels = [
        "Save",
        "Cancel",
        "Email",
        "Address",
        "Password",
        "Remember me",
        "Dark mode",
        "Profile",
        "Username",
        "Notifications",
        "Search",
        "Settings",
        "Delete",
        "Submit",
        "Phone",
        "Subscribe",
    ]
    assert resolve_query_to_label("Save", labels) == "Save"
    assert (
        resolve_query_to_label("the button that stores your changes", labels)
        == "Save"
    )
    assert (
        resolve_query_to_label("the button that closes without saving", labels)
        == "Cancel"
    )
    assert (
        resolve_query_to_label("the field for your mail address", labels)
        == "Email"
    )
    assert (
        resolve_query_to_label("the field for your street location", labels)
        == "Address"
    )
    assert (
        resolve_query_to_label("the field for your secret passcode", labels)
        == "Password"
    )
    assert (
        resolve_query_to_label("the checkbox to stay signed in", labels)
        == "Remember me"
    )
    assert (
        resolve_query_to_label("the checkbox for night theme", labels)
        == "Dark mode"
    )
    assert (
        resolve_query_to_label("the section for your account", labels)
        == "Profile"
    )
    assert (
        resolve_query_to_label("the field for your account name", labels)
        == "Username"
    )
    assert (
        resolve_query_to_label("the section for alerts", labels)
        == "Notifications"
    )
    assert (
        resolve_query_to_label("the box for finding content", labels)
        == "Search"
    )
    assert (
        resolve_query_to_label("the control for preferences", labels)
        == "Settings"
    )
    assert (
        resolve_query_to_label("the button that removes the selected item", labels)
        == "Delete"
    )
    assert (
        resolve_query_to_label("the button that sends the form", labels)
        == "Submit"
    )
    assert (
        resolve_query_to_label("the field for your telephone number", labels)
        == "Phone"
    )
    assert (
        resolve_query_to_label("the checkbox for newsletter updates", labels)
        == "Subscribe"
    )
    assert resolve_query_to_label("something unrelated", labels) is None
    assert resolve_query_to_label("", labels) is None


def test_generate_ui_screenshot_and_grounding():
    screenshot = generate_ui_screenshot(0, seed=1337)
    assert screenshot.width == 480
    assert screenshot.height == 320
    assert len(screenshot.elements) == 6
    labels = [element.text for element in screenshot.elements]
    assert len(set(labels)) == len(labels)
    for element in screenshot.elements:
        assert element.element_bbox[2] > element.element_bbox[0]
        assert element.element_bbox[3] > element.element_bbox[1]
        assert element.text_bbox[2] > element.text_bbox[0]
        assert element.text_bbox[3] > element.text_bbox[1]
        text_prediction = ground_element(screenshot, element.text)
        assert text_prediction["ok"] is True
        assert text_prediction["resolved_label"] == element.text
        description_prediction = ground_element(
            screenshot, element.description
        )
        assert description_prediction["ok"] is True
        assert description_prediction["resolved_label"] == element.text

    dark = generate_ui_screenshot(1, seed=1337)
    assert dark.theme == "dark"
    assert len(dark.elements) == 6
    dataset = generate_ui_dataset(3, seed=1337)
    assert len(dataset) == 3
    assert [screen.screen_id for screen in dataset] == [
        "screen_00",
        "screen_01",
        "screen_02",
    ]


def test_run_ui_grounding_evaluation_tiny():
    result = run_ui_grounding_evaluation(num_screens=2, seed=1337)
    assert result["num_screens"] == 2
    assert result["num_queries"] == 2 * 6 * 2
    assert result["overall"]["iou_hit_rate"] > 0.7
    assert result["overall"]["center_hit_rate"] > 0.8
    assert result["overall"]["label_resolution_accuracy"] > 0.9
    assert result["by_query_type"]["text"]["iou_hit_rate"] > 0.8
    assert result["by_query_type"]["description"]["iou_hit_rate"] > 0.7
    assert result["center_prior"]["center_hit_rate"] < result["overall"][
        "center_hit_rate"
    ]
    assert len(result["records"]) == result["num_queries"]
    assert len(result["screens"]) == 2


def test_generate_tone_wav_and_duration(tmp_path):
    wav_path = tmp_path / "tone.wav"
    generate_tone_wav(wav_path, duration_s=0.5, frequency_hz=440.0)
    assert wav_path.exists()
    assert wav_duration_s(wav_path) == pytest.approx(0.5, abs=0.01)
    with wave.open(str(wav_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
    with pytest.raises(ValueError):
        generate_tone_wav(tmp_path / "bad.wav", duration_s=0.0)


def test_word_error_rate():
    assert word_error_rate("hello world", "hello world") == 0.0
    assert word_error_rate("hello world", "hello there world") == pytest.approx(
        0.5
    )
    assert word_error_rate("hello world", "") == 1.0
    assert word_error_rate("", "") == 0.0


def test_run_voice_turn_with_mock_asr_and_tts(tmp_path):
    wav_path = tmp_path / "user.wav"
    generate_tone_wav(wav_path, duration_s=1.0)
    response_path = tmp_path / "response.wav"

    def fake_asr(path):
        return {
            "transcript": "what is the weather today",
            "elapsed_s": 0.2,
            "duration_s": 1.0,
        }

    def fake_tts(text, path, timeout=60):
        generate_tone_wav(path, duration_s=0.2)
        return True, ""

    turn = run_voice_turn(
        wav_path,
        "What is the weather today?",
        asr_fn=fake_asr,
        tts_fn=fake_tts,
        responder=RuleResponder(),
        vad_silence_s=0.3,
        max_response_start_s=2.0,
        response_wav_path=response_path,
    )
    assert turn["asr_latency_s"] == pytest.approx(0.2)
    assert turn["audio_duration_s"] == pytest.approx(1.0, abs=0.01)
    assert turn["real_time_factor"] == pytest.approx(0.2, abs=0.01)
    assert turn["wer"] == 0.0
    assert turn["exact_match"] is True
    assert "sunny" in turn["response_text"]
    assert turn["response_start_s"] == pytest.approx(0.5, abs=0.05)
    assert turn["turn_latency_s"] >= turn["response_start_s"]
    assert turn["tts_ok"] is True
    assert turn["turn_taking_ok"] is True
    assert response_path.exists()

    slow = run_voice_turn(
        wav_path,
        "What is the weather today?",
        asr_fn=fake_asr,
        tts_fn=fake_tts,
        vad_silence_s=0.3,
        max_response_start_s=0.1,
    )
    assert slow["turn_taking_ok"] is False


def test_run_audio_evaluation_blocked_and_skipped(tmp_path):
    def fake_tts(text, path, timeout=60):
        generate_tone_wav(path, duration_s=0.2)
        return True, ""

    def failing_factory(**kwargs):
        raise ImportError("faster_whisper not installed")

    blocked = run_audio_evaluation(
        utterances=DEFAULT_UTTERANCES[:1],
        tts_fn=fake_tts,
        transcriber_factory=failing_factory,
    )
    assert blocked["status"] == "blocked"
    assert blocked["blocked"] is True
    assert "faster-whisper unavailable" in blocked["blocker"]
    assert blocked["turns"] == []

    skipped = run_audio_evaluation(skip=True)
    assert skipped["status"] == "skipped"
    assert skipped["blocked"] is False
    assert skipped["reason"] == "disabled by --skip-audio"


def test_run_audio_evaluation_mock_ok():
    def fake_tts(text, path, timeout=60):
        generate_tone_wav(path, duration_s=0.3)
        return True, ""

    class _FakeTranscriber:
        load_s = 0.1
        model_path = "fake-whisper"

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def transcribe(self, wav_path):
            return {
                "transcript": "what is the weather today",
                "elapsed_s": 0.05,
                "duration_s": 0.3,
            }

    result = run_audio_evaluation(
        utterances=DEFAULT_UTTERANCES[:2],
        tts_fn=fake_tts,
        transcriber_factory=_FakeTranscriber,
    )
    assert result["status"] == "ok"
    assert result["blocked"] is False
    assert result["num_utterances"] == 2
    assert result["model_load_s"] == pytest.approx(0.1)
    assert result["model_path"] == "fake-whisper"
    assert result["asr_mean_latency_s"] == pytest.approx(0.05)
    assert result["asr_mean_rtf"] == pytest.approx(0.05 / 0.3, abs=0.01)
    assert result["mean_wer"] > 0.0
    assert result["turn_taking_success_rate"] == 1.0
    assert result["turn_taking_success_rate_at_5s"] == 1.0
    assert len(result["turns"]) == 2
    assert result["turns"][0]["user_tts_ok"] is True


def test_run_multimodal_eval_tiny_skip_audio(tmp_path):
    results_path = tmp_path / "multimodal.json"
    results = run_multimodal_eval(
        results_path=results_path,
        seed=1337,
        num_train_digits=100,
        num_test_digits=30,
        ocr_epochs=6,
        num_ui_screens=2,
        skip_audio=True,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    summary = results["summary"]
    assert summary["ocr_mlp_clean_accuracy"] > 0.6
    assert summary["ui_iou_hit_rate"] > 0.7
    assert summary["ui_center_hit_rate"] > 0.8
    assert summary["audio_status"] == "skipped"
    assert summary["audio_blocked"] is False
    assert results["audio"]["status"] == "skipped"
    assert results["ocr"]["num_train"] == 100
    assert results["ui_grounding"]["num_screens"] == 2
    assert results["caveats"]


def test_main_cli_tiny(tmp_path):
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--results", str(results_path),
            "--num-train-digits", "80",
            "--num-test-digits", "20",
            "--ocr-epochs", "5",
            "--num-ui-screens", "1",
            "--skip-audio",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["audio_status"] == "skipped"
    assert loaded["summary"]["ui_num_screens"] == 1
