"""Tests for the Phase 11 real multimodal evaluation module.

Heavy dependencies (rapidocr_onnxruntime, playwright, win32com, faster_whisper)
are never imported here; every evaluation is exercised through injected fakes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tiny_llm.multimodal_eval import generate_tone_wav, word_error_rate
from tiny_llm.multimodal_real import (
    DEFAULT_VOICE_SENTENCES,
    UI_PAGES,
    OllamaClient,
    _grounding_metrics,
    _ocr_metrics,
    boxes_to_text,
    build_ui_html,
    character_error_rate,
    exact_match,
    ground_ui_query,
    main,
    match_ocr_boxes,
    normalize_ocr_text,
    normalize_text,
    parse_digit_from_boxes,
    parse_llm_index,
    polygon_to_bbox,
    render_digit_28,
    render_digit_crop,
    render_text_line,
    response_relevance,
    run_digit_comparison,
    run_llm_box_chooser,
    run_multimodal_real_eval,
    run_real_ocr_evaluation,
    run_ui_grounding_evaluation,
    run_voice_evaluation,
    sort_boxes_reading_order,
)


def _fake_screen() -> dict:
    return {
        "screen_id": "fake_screen",
        "page_id": "fake_page",
        "viewport": "desktop",
        "width": 640,
        "height": 480,
        "theme": "light",
        "image": Image.new("RGB", (640, 480), (245, 246, 250)),
        "elements": [
            {
                "element_id": "btn_save",
                "kind": "button",
                "text": "Save changes",
                "description": "the button that saves your changes",
                "paraphrase": "the button that stores your edits",
                "element_bbox": [20.0, 20.0, 160.0, 60.0],
                "text_bbox": [40.0, 30.0, 140.0, 50.0],
            },
            {
                "element_id": "field_email",
                "kind": "field",
                "text": "Email address",
                "description": "the field for your email address",
                "paraphrase": "the box where you type your mail",
                "element_bbox": [20.0, 80.0, 300.0, 120.0],
                "text_bbox": [24.0, 90.0, 130.0, 110.0],
            },
        ],
    }


def _fake_ocr_boxes() -> list[dict]:
    return [
        {"bbox": [40.0, 30.0, 140.0, 50.0], "text": "Save changes", "score": 0.9},
        {"bbox": [24.0, 90.0, 70.0, 110.0], "text": "Email", "score": 0.85},
        {"bbox": [76.0, 90.0, 130.0, 110.0], "text": "address", "score": 0.85},
        {"bbox": [40.0, 200.0, 120.0, 220.0], "text": "Help center", "score": 0.8},
    ]


def _fake_renderer(pages, viewports, themes):
    return [_fake_screen()]


def _fake_ui_ocr(image):
    return _fake_ocr_boxes(), 0.05


def _fake_tts(text, wav_path, voice_index=0, rate=0):
    generate_tone_wav(wav_path, duration_s=0.5)
    return {
        "ok": True,
        "elapsed_s": 0.01,
        "size_bytes": Path(wav_path).stat().st_size,
        "error": None,
    }


class _FakeTranscriber:
    load_s = 0.1
    model_path = "fake-whisper"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def transcribe(self, wav_path):
        return {
            "transcript": "What is the weather today?",
            "elapsed_s": 0.25,
            "duration_s": 0.5,
        }


class _FakeMLP:
    def predict(self, X):
        return np.zeros(len(X), dtype=np.int64)


def test_normalize_and_error_rates():
    assert normalize_text("  Save CHANGES!! ") == "save changes"
    assert normalize_ocr_text("  Save   changes ") == "Save changes"
    assert exact_match("Invoice #4821 total: $129", "invoice 4821 total 129")
    assert not exact_match("Save changes", "Save change")
    assert character_error_rate("hello world", "hello world") == 0.0
    assert character_error_rate("hello world", "hello") == pytest.approx(
        len(" world") / len("hello world")
    )
    assert character_error_rate("abc", "axc") == pytest.approx(1.0 / 3.0)
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "x") == 1.0
    assert word_error_rate("hello world", "hello there world") == pytest.approx(0.5)


def test_polygon_to_bbox_and_reading_order():
    polygon = [[10, 20], [110, 22], [108, 50], [12, 48]]
    assert polygon_to_bbox(polygon) == [10.0, 20.0, 110.0, 50.0]
    with pytest.raises(ValueError):
        polygon_to_bbox([[1, 2]])

    boxes = [
        {"bbox": [200.0, 10.0, 260.0, 30.0], "text": "world", "score": 0.9},
        {"bbox": [10.0, 12.0, 80.0, 32.0], "text": "hello", "score": 0.9},
        {"bbox": [10.0, 60.0, 90.0, 80.0], "text": "next", "score": 0.9},
    ]
    line = sort_boxes_reading_order(boxes[:2], mode="line")
    assert [b["text"] for b in line] == ["hello", "world"]
    page = sort_boxes_reading_order(boxes, mode="page")
    assert [b["text"] for b in page] == ["hello", "world", "next"]
    assert boxes_to_text(boxes[:2], mode="line") == "hello world"
    with pytest.raises(ValueError):
        sort_boxes_reading_order(boxes, mode="bad")


def test_render_text_line_and_perturbations():
    clean_a = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="light",
        perturbation="clean",
        seed=1,
    )
    clean_b = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="light",
        perturbation="clean",
        seed=1,
    )
    assert clean_a.size == (640, 120)
    assert np.array_equal(np.asarray(clean_a), np.asarray(clean_b))

    noise = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="light",
        perturbation="noise",
        seed=1,
    )
    assert noise.size == (640, 120)
    assert not np.array_equal(np.asarray(clean_a), np.asarray(noise))

    blur = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="light",
        perturbation="blur",
        seed=1,
    )
    assert not np.array_equal(np.asarray(clean_a), np.asarray(blur))

    rotated = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="light",
        perturbation="rotation",
        angle=10.0,
        seed=1,
    )
    assert rotated.size != clean_a.size

    dark = render_text_line(
        "Save changes",
        font_path=None,
        font_size=24,
        background="dark",
        perturbation="clean",
        seed=1,
    )
    assert float(np.asarray(dark)[0, 0].mean()) < 60.0

    with pytest.raises(ValueError):
        render_text_line("x", perturbation="bad")
    with pytest.raises(ValueError):
        render_text_line("x", background="bad")


def test_render_digit_helpers():
    array = render_digit_28(7, font_path=None, font_size=22)
    assert array.shape == (28, 28)
    assert array.dtype == np.float32
    assert 0.0 <= float(array.min()) <= float(array.max()) <= 1.0
    assert float(array.max()) > 0.3
    noisy = render_digit_28(7, font_path=None, font_size=22, noise=0.2, seed=3)
    assert not np.array_equal(array, noisy)

    crop = render_digit_crop(7, font_path=None, font_size=22)
    assert crop.size == (192, 48)
    assert crop.mode == "RGB"

    assert (
        parse_digit_from_boxes(
            [{"text": "\uff17", "bbox": [0, 0, 1, 1], "score": 0.5}]
        )
        == "7"
    )
    assert (
        parse_digit_from_boxes(
            [{"text": "3\uff13", "bbox": [0, 0, 1, 1], "score": 0.5}]
        )
        == "3"
    )
    assert parse_digit_from_boxes([]) is None


def test_run_real_ocr_evaluation_with_fake_ocr():
    def fake_ocr(image):
        return (
            [
                {
                    "bbox": [10, 10, 200, 40],
                    "text": "Save changes to profile",
                    "score": 0.9,
                }
            ],
            0.02,
        )

    result = run_real_ocr_evaluation(
        fonts=(("Arial", None),),
        sizes=(14,),
        backgrounds=("light",),
        perturbations=("clean", "noise"),
        phrases=("Save changes to profile",),
        seed=7,
        ocr_fn=fake_ocr,
    )
    assert result["available"] is True
    assert result["blocked"] is False
    assert result["num_images"] == 2
    assert result["overall"]["exact_match_rate"] == 1.0
    assert result["overall"]["mean_cer"] == 0.0
    assert result["overall"]["mean_wer"] == 0.0
    assert result["overall"]["mean_latency_s"] == pytest.approx(0.02)
    assert set(result["by_perturbation"]) == {"clean", "noise"}
    assert result["by_font"]["Arial"]["n"] == 2
    assert len(result["records"]) == 2
    assert result["records"][0]["reference"] == "Save changes to profile"

    def bad_ocr(image):
        return (
            [
                {
                    "bbox": [10, 10, 200, 40],
                    "text": "Save change to profile",
                    "score": 0.8,
                }
            ],
            0.01,
        )

    bad = run_real_ocr_evaluation(
        fonts=(("Arial", None),),
        sizes=(14,),
        backgrounds=("light",),
        perturbations=("clean",),
        phrases=("Save changes to profile",),
        ocr_fn=bad_ocr,
    )
    assert bad["overall"]["exact_match_rate"] == 0.0
    assert bad["overall"]["mean_cer"] > 0.0
    assert bad["overall"]["mean_wer"] == pytest.approx(0.25)


def test_run_real_ocr_evaluation_blocked(monkeypatch):
    def boom(*args, **kwargs):
        raise ImportError("rapidocr missing")

    monkeypatch.setattr("tiny_llm.multimodal_real.RapidOCREngine", boom)
    result = run_real_ocr_evaluation(
        fonts=(("Arial", None),),
        sizes=(14,),
        backgrounds=("light",),
        perturbations=("clean",),
    )
    assert result["available"] is False
    assert result["blocked"] is True
    assert "RapidOCR unavailable" in result["error"]
    assert result["records"] == []


def test_digit_comparison_with_fakes():
    def fake_digit_ocr(image):
        return ([{"bbox": [0, 0, 10, 10], "text": "7", "score": 0.9}], 0.01)

    result = run_digit_comparison(
        fonts=(("Arial", None),),
        sizes=(22,),
        perturbations=("clean",),
        digits=tuple(range(10)),
        seed=7,
        ocr_fn=fake_digit_ocr,
        mlp=_FakeMLP(),
    )
    assert result["available"] is True
    assert result["num_samples"] == 10
    assert result["mlp"]["accuracy"] == pytest.approx(0.1)
    assert result["rapidocr"]["accuracy"] == pytest.approx(0.1)
    assert result["rapidocr"]["mean_latency_s"] == pytest.approx(0.01)
    assert result["rapidocr"]["by_font"]["Arial"]["n"] == 10
    assert len(result["records"]) == 10


def test_match_ocr_boxes_text_and_merged():
    boxes = _fake_ocr_boxes()
    exact = match_ocr_boxes("Save changes", boxes, mode="text")
    assert exact["matched"] is True
    assert exact["match_type"] == "exact"
    assert exact["bbox"] == [40.0, 30.0, 140.0, 50.0]

    merged = match_ocr_boxes("Email address", boxes, mode="text")
    assert merged["matched"] is True
    assert merged["match_type"] == "merged"
    assert merged["bbox"] == [24.0, 90.0, 130.0, 110.0]
    assert merged["box_indices"] == [1, 2]

    substring = match_ocr_boxes("Help", boxes, mode="text")
    assert substring["matched"] is True
    assert substring["text"] == "Help center"
    assert substring["match_type"] in ("substring", "tokens")

    missing = match_ocr_boxes("Nonexistent label", boxes, mode="text")
    assert missing["matched"] is False
    assert missing["match_type"] == "none"
    assert missing["bbox"] is None

    description = match_ocr_boxes(
        "the button that saves your changes", boxes, mode="description"
    )
    assert description["matched"] is True
    assert description["text"] == "Save changes"

    paraphrase = match_ocr_boxes(
        "the button that stores your edits", boxes, mode="description"
    )
    assert paraphrase["matched"] is False


def test_ground_ui_query_and_metrics():
    screen = _fake_screen()
    boxes = _fake_ocr_boxes()
    button = screen["elements"][0]
    record = ground_ui_query(screen, button, "Save changes", boxes, mode="text")
    assert record["hit"] is True
    assert record["center_hit"] is True
    assert record["text_hit"] is True
    assert record["label_match"] is True
    assert record["iou_element"] == pytest.approx(2000.0 / 5600.0)
    assert record["iou_text"] == pytest.approx(1.0)

    field = screen["elements"][1]
    field_record = ground_ui_query(
        screen, field, "Email address", boxes, mode="text"
    )
    assert field_record["hit"] is True
    assert field_record["center_hit"] is True
    assert field_record["text_hit"] is True
    assert field_record["label_match"] is True
    assert field_record["match_type"] == "merged"

    missing = ground_ui_query(screen, button, "Nonexistent", boxes, mode="text")
    assert missing["hit"] is False
    assert missing["text_hit"] is False
    assert missing["label_match"] is False
    assert missing["pred_bbox"] is None

    metrics = _grounding_metrics([record, field_record, missing])
    assert metrics["n"] == 3
    assert metrics["hit_rate"] == pytest.approx(2.0 / 3.0)
    assert metrics["no_match_rate"] == pytest.approx(1.0 / 3.0)
    assert _grounding_metrics([])["n"] == 0
    assert _ocr_metrics([])["n"] == 0


def test_run_ui_grounding_evaluation_with_fakes():
    def fake_llm(prompt, system=None):
        return "0"

    result = run_ui_grounding_evaluation(
        pages=UI_PAGES[:1],
        viewports=(("desktop", 640, 480),),
        themes=("light",),
        seed=7,
        renderer_fn=_fake_renderer,
        ocr_fn=_fake_ui_ocr,
        llm_fn=fake_llm,
        max_llm_queries=2,
        synthetic_baseline={"source": "test", "iou_hit_rate": 1.0},
    )
    assert result["available"] is True
    assert result["blocked"] is False
    assert result["num_screens"] == 1
    assert result["num_queries"] == 4
    assert result["overall"]["hit_rate"] == 1.0
    assert result["by_query_type"]["text"]["hit_rate"] == 1.0
    assert result["by_query_type"]["text"]["text_hit_rate"] == 1.0
    assert result["by_query_type"]["description"]["hit_rate"] == 1.0
    assert result["by_kind"]["button"]["n"] == 2
    assert result["by_viewport"]["desktop"]["n"] == 4
    assert result["by_theme"]["light"]["n"] == 4
    assert result["synthetic_baseline"]["iou_hit_rate"] == 1.0
    assert len(result["screens"]) == 1
    assert result["screens"][0]["ocr_latency_s"] == pytest.approx(0.05)

    llm = result["llm_box_chooser"]
    assert llm["available"] is True
    assert llm["num_queries"] == 2
    assert llm["hit_rate"] == pytest.approx(0.5)
    assert llm["label_match_rate"] == pytest.approx(0.5)
    assert llm["parse_failure_rate"] == 0.0
    assert llm["heuristic_hit_rate"] == 0.0

    def bad_llm(prompt, system=None):
        return "no idea"

    bad = run_ui_grounding_evaluation(
        pages=UI_PAGES[:1],
        viewports=(("desktop", 640, 480),),
        themes=("light",),
        seed=7,
        renderer_fn=_fake_renderer,
        ocr_fn=_fake_ui_ocr,
        llm_fn=bad_llm,
        max_llm_queries=2,
        synthetic_baseline={"source": "test", "iou_hit_rate": 1.0},
    )
    assert bad["llm_box_chooser"]["parse_failure_rate"] == 1.0
    assert bad["llm_box_chooser"]["hit_rate"] == 0.0


def test_run_ui_grounding_evaluation_blocked():
    def failing_renderer(pages, viewports, themes):
        raise RuntimeError("chrome missing")

    result = run_ui_grounding_evaluation(
        renderer_fn=failing_renderer,
        synthetic_baseline={"source": "test"},
    )
    assert result["available"] is False
    assert result["blocked"] is True
    assert "Playwright/Chrome unavailable" in result["error"]
    assert result["records"] == []

    def failing_ocr(image):
        raise RuntimeError("ocr crashed")

    ocr_blocked = run_ui_grounding_evaluation(
        renderer_fn=_fake_renderer,
        ocr_fn=failing_ocr,
        synthetic_baseline={"source": "test"},
    )
    assert ocr_blocked["available"] is False
    assert ocr_blocked["blocked"] is True
    assert "RapidOCR failed" in ocr_blocked["error"]


def test_run_llm_box_chooser_blocked():
    def failing_llm(prompt, system=None):
        raise RuntimeError("ollama down")

    result = run_llm_box_chooser(
        [_fake_screen()],
        {"fake_screen": _fake_ocr_boxes()},
        llm_fn=failing_llm,
        max_queries=1,
    )
    assert result["available"] is False
    assert result["blocked"] is True
    assert "ollama down" in result["error"]


def test_ollama_client_with_fake_transport():
    captured = {}

    def fake_transport(url, payload, timeout):
        captured["url"] = url
        captured["payload"] = payload
        captured["timeout"] = timeout
        return {
            "response": "  Red.  ",
            "total_duration": 1_500_000_000,
            "load_duration": 100_000_000,
            "eval_count": 3,
        }

    client = OllamaClient(
        base_url="http://127.0.0.1:11434/",
        model="qwen3:1.7b",
        timeout=30,
        transport=fake_transport,
    )
    result = client.generate(
        "Name a color",
        system="Be brief",
        num_predict=8,
        temperature=0.0,
        seed=42,
        think=False,
    )
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["timeout"] == 30.0
    payload = captured["payload"]
    assert payload["model"] == "qwen3:1.7b"
    assert payload["prompt"] == "Name a color"
    assert payload["system"] == "Be brief"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"] == {
        "temperature": 0.0,
        "seed": 42,
        "num_predict": 8,
    }
    assert result["text"] == "Red."
    assert result["elapsed_s"] >= 0.0
    assert result["total_duration_s"] == pytest.approx(1.5)
    assert result["load_duration_s"] == pytest.approx(0.1)
    assert result["eval_count"] == 3

    def failing_transport(url, payload, timeout):
        raise RuntimeError("connection refused")

    failing = OllamaClient(transport=failing_transport)
    with pytest.raises(RuntimeError, match="connection refused"):
        failing.generate("hi")


def test_parse_llm_index_and_relevance():
    assert parse_llm_index("4", 5) == 4
    assert parse_llm_index("Index: 2", 5) == 2
    assert parse_llm_index("The answer is 3.", 5) == 3
    assert parse_llm_index("9", 5) is None
    assert parse_llm_index("no idea", 5) is None
    assert parse_llm_index("", 5) is None

    relevant = response_relevance(
        "It is sunny and warm today.", ("weather", "sunny", "rain")
    )
    assert relevant["relevant"] is True
    assert relevant["hits"] == ["sunny"]
    irrelevant = response_relevance("Okay.", ("weather", "sunny"))
    assert irrelevant["relevant"] is False
    assert irrelevant["hits"] == []
    timer = response_relevance(
        "I will set a timer for five minutes.", ("timer", "minutes")
    )
    assert timer["relevant"] is True
    assert set(timer["hits"]) == {"timer", "minutes"}


def test_run_voice_evaluation_with_fakes():
    sentences = (DEFAULT_VOICE_SENTENCES[0],)
    voices = [
        {"index": 0, "name": "Fake Voice", "language": "409", "gender": "Female"}
    ]

    def fake_llm(prompt, system=None):
        return {"text": "It is sunny and warm today.", "elapsed_s": 0.4}

    result = run_voice_evaluation(
        sentences=sentences,
        voices=voices,
        rates=(0,),
        seed=7,
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        llm_fn=fake_llm,
    )
    assert result["available"] is True
    assert result["blocked"] is False
    assert result["tts"]["backend"] == "injected"
    assert result["tts"]["num_clips"] == 1
    assert result["tts"]["num_ok"] == 1
    assert result["asr"]["available"] is True
    assert result["asr"]["n"] == 1
    assert result["asr"]["mean_wer"] == 0.0
    assert result["asr"]["exact_match_rate"] == 1.0
    assert result["asr"]["mean_rtf"] == pytest.approx(0.25 / 0.5)
    assert result["llm"]["available"] is True
    assert result["llm"]["num_turns"] == 1
    assert result["llm"]["relevance_rate"] == 1.0
    assert result["llm"]["mean_llm_latency_s"] == pytest.approx(0.4)
    assert result["llm"]["mean_response_start_s"] == pytest.approx(0.95)
    assert result["llm"]["mean_turn_latency_s"] == pytest.approx(0.96)
    assert result["llm"]["turn_taking_success_rate"] == 1.0
    assert result["rule_baseline"]["relevance_rate"] == 1.0
    assert len(result["clips"]) == 1
    assert len(result["turns"]) == 1

    def failing_llm(prompt, system=None):
        raise RuntimeError("ollama down")

    failed_llm = run_voice_evaluation(
        sentences=sentences,
        voices=voices,
        rates=(0,),
        seed=7,
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        llm_fn=failing_llm,
    )
    assert failed_llm["available"] is True
    assert failed_llm["asr"]["available"] is True
    assert failed_llm["llm"]["available"] is False
    assert failed_llm["llm"]["blocked"] is True
    assert "ollama down" in failed_llm["llm"]["error"]
    assert failed_llm["rule_baseline"]["relevance_rate"] == 1.0

    class FailingFactory:
        def __init__(self, **kwargs):
            raise RuntimeError("mkl_malloc: failed to allocate memory")

    blocked_asr = run_voice_evaluation(
        sentences=sentences,
        voices=voices,
        rates=(0,),
        seed=7,
        tts_fn=_fake_tts,
        transcriber_factory=FailingFactory,
    )
    assert blocked_asr["available"] is False
    assert blocked_asr["blocked"] is True
    assert "faster-whisper unavailable" in blocked_asr["error"]
    assert blocked_asr["tts"]["num_ok"] == 1

    def failing_tts(text, wav_path, voice_index=0, rate=0):
        return {"ok": False, "elapsed_s": 0.0, "error": "sapi failed"}

    blocked_tts = run_voice_evaluation(
        sentences=sentences,
        voices=voices,
        rates=(0,),
        seed=7,
        tts_fn=failing_tts,
        transcriber_factory=_FakeTranscriber,
    )
    assert blocked_tts["available"] is False
    assert blocked_tts["blocked"] is True
    assert "all SAPI TTS clips failed" in blocked_tts["error"]

    two_voices = [
        {"index": 0, "name": "Voice A", "language": "809", "gender": "Female"},
        {"index": 1, "name": "Voice B", "language": "409", "gender": "Female"},
    ]
    two_sentences = DEFAULT_VOICE_SENTENCES[:2]
    cycled = run_voice_evaluation(
        sentences=two_sentences,
        voices=two_voices,
        rates=(0, 2),
        seed=7,
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        llm_fn=fake_llm,
        voice_assignment="cycle",
    )
    assert cycled["tts"]["num_clips"] == 2
    assert [c["voice_name"] for c in cycled["clips"]] == ["Voice A", "Voice B"]
    assert [c["rate"] for c in cycled["clips"]] == [0, 2]
    all_voices = run_voice_evaluation(
        sentences=two_sentences,
        voices=two_voices,
        rates=(0, 2),
        seed=7,
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        llm_fn=fake_llm,
        voice_assignment="all",
    )
    assert all_voices["tts"]["num_clips"] == 4
    with pytest.raises(ValueError):
        run_voice_evaluation(
            sentences=sentences,
            voices=voices,
            tts_fn=_fake_tts,
            transcriber_factory=_FakeTranscriber,
            voice_assignment="bad",
        )


def test_build_ui_html_and_pages():
    html_text = build_ui_html(UI_PAGES[0], theme="dark")
    assert 'data-theme="dark"' in html_text
    assert 'data-gid="btn_save"' in html_text
    assert "Save changes" in html_text
    assert 'data-gid="field_email"' in html_text
    assert 'data-gid="check_remember"' in html_text
    assert html_text.count("data-gid=") == len(UI_PAGES[0]["elements"])
    with pytest.raises(ValueError):
        build_ui_html(UI_PAGES[0], theme="blue")

    for page in UI_PAGES:
        texts = [element["text"] for element in page["elements"]]
        assert len(texts) == len(set(texts))
        for element in page["elements"]:
            assert element["description"]
            assert element["paraphrase"]


def test_run_multimodal_real_eval_tiny_with_fakes(tmp_path):
    def fake_ocr(image):
        return (
            [
                {
                    "bbox": [10, 10, 200, 40],
                    "text": "Save changes to profile",
                    "score": 0.9,
                }
            ],
            0.02,
        )

    def fake_digit_ocr(image):
        return ([{"bbox": [0, 0, 10, 10], "text": "7", "score": 0.9}], 0.01)

    def fake_ui_llm(prompt, system=None):
        return "0"

    def fake_voice_llm(prompt, system=None):
        return {"text": "It is sunny and warm today.", "elapsed_s": 0.4}

    results_path = tmp_path / "real.json"
    results = run_multimodal_real_eval(
        results_path=results_path,
        seed=7,
        fonts=(("Arial", None),),
        sizes=(14,),
        perturbations=("clean",),
        phrases=("Save changes to profile",),
        digit_sizes=(22,),
        digit_perturbations=("clean",),
        digits=(0, 7),
        pages=UI_PAGES[:1],
        viewports=(("desktop", 640, 480),),
        themes=("light",),
        sentences=(DEFAULT_VOICE_SENTENCES[0],),
        voices=[{"index": 0, "name": "Fake Voice"}],
        rates=(0,),
        ocr_fn=fake_ocr,
        digit_ocr_fn=fake_digit_ocr,
        renderer_fn=_fake_renderer,
        ui_ocr_fn=_fake_ui_ocr,
        llm_fn=fake_ui_llm,
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        voice_llm_fn=fake_voice_llm,
        synthetic_baseline={"source": "test", "iou_hit_rate": 1.0},
        max_llm_queries=2,
        mlp=_FakeMLP(),
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    assert results["caveats"]
    assert results["ocr"]["available"] is True
    assert results["ocr"]["text_lines"]["overall"]["exact_match_rate"] == 1.0
    assert results["ocr"]["digits"]["num_samples"] == 2
    assert results["ui_grounding"]["available"] is True
    assert results["ui_grounding"]["num_queries"] == 4
    assert results["voice"]["available"] is True
    assert results["voice"]["asr"]["n"] == 1
    assert results["summary"]["ocr_text_exact_match_rate"] == 1.0
    assert results["summary"]["ui_hit_rate"] == 1.0
    assert results["summary"]["voice_mean_wer"] == 0.0
    assert results["summary"]["voice_llm_relevance_rate"] == 1.0


def test_checkpoint_reuse(tmp_path):
    checkpoint_dir = tmp_path / "ckpt"
    common = dict(
        fonts=(("Arial", None),),
        sizes=(14,),
        perturbations=("clean",),
        phrases=("Save changes to profile",),
        digit_sizes=(22,),
        digit_perturbations=("clean",),
        digits=(0,),
        mlp=_FakeMLP(),
        ocr_fn=lambda image: (
            [
                {
                    "bbox": [10, 10, 200, 40],
                    "text": "Save changes to profile",
                    "score": 0.9,
                }
            ],
            0.02,
        ),
        digit_ocr_fn=lambda image: (
            [{"bbox": [0, 0, 10, 10], "text": "0", "score": 0.9}],
            0.01,
        ),
        renderer_fn=_fake_renderer,
        ui_ocr_fn=_fake_ui_ocr,
        llm_fn=lambda prompt, system=None: "0",
        tts_fn=_fake_tts,
        transcriber_factory=_FakeTranscriber,
        voice_llm_fn=lambda prompt, system=None: {
            "text": "It is sunny and warm today.",
            "elapsed_s": 0.4,
        },
        sentences=(DEFAULT_VOICE_SENTENCES[0],),
        voices=[{"index": 0, "name": "Fake Voice"}],
        rates=(0,),
        pages=UI_PAGES[:1],
        viewports=(("desktop", 640, 480),),
        themes=("light",),
        synthetic_baseline={"source": "test", "iou_hit_rate": 1.0},
        max_llm_queries=1,
        checkpoint_dir=checkpoint_dir,
    )
    first = run_multimodal_real_eval(
        results_path=tmp_path / "r1.json",
        skip_ui=True,
        skip_voice=True,
        **common,
    )
    assert (checkpoint_dir / "ocr.json").exists()
    assert first["ocr"]["available"] is True
    assert first["ui_grounding"]["skipped"] is True

    second = run_multimodal_real_eval(
        results_path=tmp_path / "r2.json",
        skip_voice=True,
        reuse_checkpoints=True,
        **common,
    )
    assert (checkpoint_dir / "ui_grounding.json").exists()
    assert second["ocr"]["available"] is True
    assert second["ui_grounding"]["available"] is True

    third = run_multimodal_real_eval(
        results_path=tmp_path / "r3.json",
        reuse_checkpoints=True,
        **common,
    )
    assert (checkpoint_dir / "voice.json").exists()
    assert third["ocr"]["available"] is True
    assert third["ui_grounding"]["available"] is True
    assert third["voice"]["available"] is True


def test_main_cli_skip_all(tmp_path):
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--results",
            str(results_path),
            "--skip-ocr",
            "--skip-ui",
            "--skip-voice",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["ocr"]["skipped"] is True
    assert loaded["ui_grounding"]["skipped"] is True
    assert loaded["voice"]["skipped"] is True
    assert "skipped" in loaded["verdict"].lower()
    assert loaded["caveats"]
