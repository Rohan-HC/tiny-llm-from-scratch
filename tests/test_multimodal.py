"""Tests for the Phase 9 toy multimodal VLM and speech demo."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from tiny_llm import multimodal as multimodal_module
from tiny_llm.multimodal import (
    COLOR_NAMES,
    COLORS,
    QUESTIONS,
    SHAPES,
    TinyVLM,
    build_parser,
    build_qa_examples,
    evaluate_vlm,
    find_faster_whisper_snapshot,
    generate_dataset,
    generate_image,
    patchify,
    run_multimodal_experiment,
    run_speech_demo,
    train_vlm,
    word_error_rate,
)


def test_generate_image_shapes_colors_and_determinism():
    for shape in SHAPES:
        for color in COLOR_NAMES:
            image_a = generate_image(shape, color, random.Random(0), image_size=32)
            image_b = generate_image(shape, color, random.Random(0), image_size=32)
            assert image_a.size == (32, 32)
            assert image_a.mode == "RGB"
            assert image_a.tobytes() == image_b.tobytes()
            colors = image_a.getcolors(maxcolors=32 * 32)
            assert colors is not None and len(colors) >= 2
    with pytest.raises(ValueError):
        generate_image("hexagon", "red", random.Random(0))
    with pytest.raises(ValueError):
        generate_image("circle", "purple", random.Random(0))
    with pytest.raises(ValueError):
        generate_image("circle", "red", random.Random(0), image_size=4)


def test_generate_dataset_balanced_and_qa_examples():
    images = generate_dataset(18, seed=1337, image_size=16)
    assert len(images) == 18
    counts: dict[tuple[str, str], int] = {}
    for item in images:
        key = (item.shape, item.color)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 9
    assert all(count == 2 for count in counts.values())
    examples = build_qa_examples(images)
    assert len(examples) == 36
    assert {example.question_type for example in examples} == {"shape", "color"}
    for example in examples:
        assert example.image.shape == (3, 16, 16)
        assert float(example.image.min()) >= 0.0
        assert float(example.image.max()) <= 1.0
        assert example.question == QUESTIONS[example.question_type]
        if example.question_type == "shape":
            assert SHAPES[example.label] == example.answer
        else:
            assert COLOR_NAMES[example.label] == example.answer
    with pytest.raises(ValueError):
        generate_dataset(0)


def test_patchify_shape_and_values():
    images = torch.arange(1 * 3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
    patches = patchify(images, patch_size=2)
    assert patches.shape == (1, 4, 12)
    first_patch = images[0, :, 0:2, 0:2].reshape(-1)
    assert torch.equal(patches[0, 0], first_patch)
    with pytest.raises(ValueError):
        patchify(images, patch_size=3)
    with pytest.raises(ValueError):
        patchify(images[0], patch_size=2)
    with pytest.raises(ValueError):
        patchify(images, patch_size=0)


def test_tiny_vlm_forward_backward_and_validation():
    torch.manual_seed(0)
    model = TinyVLM(
        image_size=8,
        patch_size=4,
        d_model=16,
        n_head=2,
        n_layer=1,
        mlp_dim=32,
    )
    images = torch.randn(4, 3, 8, 8)
    question_ids = torch.tensor([0, 1, 0, 1])
    logits = model(images, question_ids)
    assert logits.shape == (4, 3)
    assert model.num_params() > 0
    loss = torch.nn.functional.cross_entropy(
        logits, torch.tensor([0, 1, 2, 0])
    )
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    with pytest.raises(ValueError):
        TinyVLM(image_size=8, patch_size=4, d_model=16, n_head=3)
    with pytest.raises(ValueError):
        TinyVLM(image_size=8, patch_size=4, n_layer=0)
    with pytest.raises(ValueError):
        TinyVLM(image_size=8, patch_size=3)


def test_train_vlm_learns_tiny():
    train_images = generate_dataset(18, seed=1337, image_size=8)
    test_images = generate_dataset(18, seed=1338, image_size=8)
    train_examples = build_qa_examples(train_images)
    test_examples = build_qa_examples(test_images)
    torch.manual_seed(0)
    model = TinyVLM(
        image_size=8,
        patch_size=4,
        d_model=16,
        n_head=2,
        n_layer=1,
        mlp_dim=32,
    )
    info = train_vlm(
        model,
        train_examples,
        epochs=120,
        batch_size=18,
        lr=1e-2,
        weight_decay=0.01,
        seed=1337,
        device="cpu",
        log_interval=0,
    )
    assert len(info["loss_curve"]) == 120
    assert info["loss_curve"][-1]["loss"] < info["loss_curve"][0]["loss"]
    evaluation = evaluate_vlm(model, test_examples, batch_size=18, device="cpu")
    assert evaluation["n"] == len(test_examples)
    assert evaluation["accuracy"] > 0.8
    assert evaluation["shape_accuracy"] > 0.8
    assert evaluation["color_accuracy"] > 0.8
    assert len(evaluation["confusion"]["shape"]) == 3
    assert len(evaluation["confusion"]["color"]) == 3
    assert len(evaluation["predictions"]) == len(test_examples)
    with pytest.raises(ValueError):
        train_vlm(model, [], epochs=1)
    with pytest.raises(ValueError):
        evaluate_vlm(model, [])


def test_run_multimodal_experiment_tiny(tmp_path):
    results_path = tmp_path / "multimodal.json"
    results = run_multimodal_experiment(
        results_path=results_path,
        num_train_images=9,
        num_test_images=9,
        image_size=8,
        patch_size=4,
        d_model=16,
        n_head=2,
        n_layer=1,
        mlp_dim=32,
        epochs=2,
        batch_size=18,
        lr=1e-2,
        seed=1337,
        device="cpu",
        skip_speech=True,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    summary = payload["summary"]
    assert summary["num_train_images"] == 9
    assert summary["num_test_images"] == 9
    assert summary["num_train_examples"] == 18
    assert summary["num_test_examples"] == 18
    assert summary["model_params"] > 0
    assert 0.0 <= summary["test_accuracy"] <= 1.0
    assert summary["speech_status"] == "skipped"
    assert "skip-speech" in payload["speech"]["reason"]
    vision = payload["vision"]
    assert vision["model"]["n_patches"] == 4
    assert len(vision["train"]["loss_curve"]) == 2
    assert vision["eval"]["test"]["n"] == 18
    assert "predictions" not in vision["eval"]["test"]
    assert len(vision["samples"]) == 8
    assert all("question" in sample for sample in vision["samples"])


def test_word_error_rate():
    assert word_error_rate("the red circle", "the red circle") == 0.0
    assert word_error_rate("the red circle", "the blue circle") == pytest.approx(
        1.0 / 3.0
    )
    assert word_error_rate("the red circle", "the red circle is here") == pytest.approx(
        2.0 / 3.0
    )
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "something") == 1.0


def test_find_faster_whisper_snapshot(tmp_path):
    snapshot = (
        tmp_path
        / "models--Systran--faster-whisper-base"
        / "snapshots"
        / "abc123"
    )
    snapshot.mkdir(parents=True)
    assert find_faster_whisper_snapshot("base", cache_dir=tmp_path) == snapshot
    assert find_faster_whisper_snapshot("small", cache_dir=tmp_path) is None


def test_run_speech_demo_skipped_when_tts_fails(monkeypatch):
    monkeypatch.setattr(
        multimodal_module,
        "synthesize_speech_wav",
        lambda text, wav_path, timeout=60: (False, "powershell not found"),
    )
    result = run_speech_demo("hello world")
    assert result["status"] == "skipped"
    assert "TTS unavailable" in result["reason"]
    assert "powershell not found" in result["reason"]
    assert result["transcript"] is None
    assert result["wer"] is None


def test_run_speech_demo_skipped_when_whisper_fails(tmp_path, monkeypatch):
    def fake_tts(text, wav_path, timeout=60):
        Path(wav_path).write_bytes(b"RIFFfake")
        return True, ""

    def fake_transcribe(*args, **kwargs):
        raise RuntimeError("no whisper model")

    monkeypatch.setattr(multimodal_module, "synthesize_speech_wav", fake_tts)
    monkeypatch.setattr(multimodal_module, "transcribe_wav", fake_transcribe)
    result = run_speech_demo("hello world")
    assert result["status"] == "skipped"
    assert "faster-whisper unavailable" in result["reason"]
    assert "no whisper model" in result["reason"]


def test_run_speech_demo_success(monkeypatch):
    def fake_tts(text, wav_path, timeout=60):
        Path(wav_path).write_bytes(b"RIFFfake")
        return True, ""

    def fake_transcribe(*args, **kwargs):
        return {
            "transcript": "The red circle is next to the blue square.",
            "language": "en",
            "language_probability": 0.99,
            "duration_s": 2.5,
            "elapsed_s": 0.2,
            "model_path": "fake-snapshot",
        }

    monkeypatch.setattr(multimodal_module, "synthesize_speech_wav", fake_tts)
    monkeypatch.setattr(multimodal_module, "transcribe_wav", fake_transcribe)
    result = run_speech_demo("The red circle is next to the blue square.")
    assert result["status"] == "ok"
    assert result["transcript"] == "The red circle is next to the blue square."
    assert result["wer"] == 0.0
    assert result["exact_match"] is True
    assert result["language"] == "en"
    assert result["latency_s"] >= 0.0


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_multimodal_results.json"
    assert args.num_train_images == 900
    assert args.num_test_images == 120
    assert args.epochs == 40
    assert args.skip_speech is False


def test_main_passes_arguments(tmp_path, monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"verdict": "ok", "summary": {}}

    monkeypatch.setattr(multimodal_module, "run_multimodal_experiment", fake_run)
    code = multimodal_module.main(
        [
            "--results",
            str(tmp_path / "r.json"),
            "--num-train-images",
            "9",
            "--epochs",
            "2",
            "--skip-speech",
        ]
    )
    assert code == 0
    assert captured["results_path"] == str(tmp_path / "r.json")
    assert captured["num_train_images"] == 9
    assert captured["epochs"] == 2
    assert captured["skip_speech"] is True
