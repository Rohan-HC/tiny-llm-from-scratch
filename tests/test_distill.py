"""Tests for the Phase 9 sequence-level distillation experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tiny_llm import distill as distill_module
from tiny_llm.distill import (
    EOT,
    TeacherGeneration,
    build_parser,
    generate_synthetic_stories,
    prepare_synthetic_dataset,
    run_distillation,
)
from tiny_llm.tokenizer import BPETokenizer


class _FakeTeacher:
    def __init__(self, texts=None, available=True):
        self.texts = list(texts) if texts is not None else None
        self.available_flag = bool(available)
        self.last_error = (
            None if available else "RuntimeError: teacher unavailable"
        )
        self.vocab_size = 151936
        self.calls: list[dict] = []

    def available(self):
        return self.available_flag

    def generate_batch(
        self,
        prompts,
        max_new_tokens=80,
        temperature=0.8,
        top_p=0.95,
        seed=1337,
    ):
        self.calls.append(
            {
                "prompts": list(prompts),
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        )
        results = []
        for index, _prompt in enumerate(prompts):
            if self.texts is not None:
                text = self.texts[(seed + index) % len(self.texts)]
            else:
                text = (
                    f"Story {seed}-{index}: Once upon a time a happy little dog "
                    "played in the park and found a bright red ball."
                )
            results.append(
                TeacherGeneration(
                    text=text,
                    prompt_tokens=12,
                    completion_tokens=24,
                    elapsed_s=0.001,
                )
            )
        return results


def _tiny_config_text() -> str:
    return """[model]
block_size = 16
n_layer = 1
n_head = 2
n_embd = 32
dropout = 0.0
tie_weights = true

[train]
data_dir = "unused"
out_dir = "unused"
batch_size = 4
grad_accum_steps = 1
max_steps = 2
eval_interval = 1
eval_iters = 1
learning_rate = 0.003
min_lr = 0.0003
warmup_steps = 1
weight_decay = 0.1
grad_clip = 1.0
seed = 1337
device = "cpu"
dtype = "float32"
log_interval = 1
"""


def _write_real_dataset(root: Path, vocab_size: int, n_train=800, n_val=400):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1337)
    train_ids = rng.integers(0, vocab_size, size=n_train, dtype=np.uint16)
    val_ids = rng.integers(0, vocab_size, size=n_val, dtype=np.uint16)
    train_ids.tofile(root / "train.bin")
    val_ids.tofile(root / "val.bin")
    meta = {
        "vocab_size": int(vocab_size),
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "chars": int(n_train * 3),
        "chars_per_token": 3.0,
    }
    (root / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def _make_tiny_assets(tmp_path: Path):
    sample_text = (
        "Once upon a time a little dog played in the park. "
        "The dog found a red ball and was very happy. "
        "A girl named Lily smiled and threw the ball again. "
    ) * 8
    tokenizer = BPETokenizer.train(sample_text, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    real_dir = tmp_path / "real"
    _write_real_dataset(real_dir, tokenizer.vocab_size)
    config_path = tmp_path / "tiny.toml"
    config_path.write_text(_tiny_config_text(), encoding="utf-8")
    return tokenizer, tokenizer_path, real_dir, config_path


def test_generate_synthetic_stories_filters_and_writes(tmp_path):
    texts = [
        "short",
        "A long enough story about a dog who found a red ball in the park.",
        "A long enough story about a dog who found a red ball in the park.",
        "Another long enough story about a cat who learned to swim in a pond.",
    ]
    teacher = _FakeTeacher(texts=texts)
    output = tmp_path / "synthetic.txt"
    stats = generate_synthetic_stories(
        teacher,
        num_stories=2,
        max_new_tokens=16,
        seed=1337,
        batch_size=2,
        min_chars=20,
        output_path=output,
    )
    assert stats["num_stories"] == 2
    assert stats["requested_stories"] == 2
    assert stats["output_path"] == str(output)
    assert stats["prompt_tokens"] > 0
    assert stats["completion_tokens"] > 0
    content = output.read_text(encoding="utf-8")
    assert content.endswith(EOT)
    stories = [part for part in content.split(EOT) if part]
    assert len(stories) == 2
    assert len(set(stories)) == 2
    assert all(len(story) >= 20 for story in stories)

    teacher_b = _FakeTeacher(texts=texts)
    output_b = tmp_path / "synthetic_b.txt"
    generate_synthetic_stories(
        teacher_b,
        num_stories=2,
        max_new_tokens=16,
        seed=1337,
        batch_size=2,
        min_chars=20,
        output_path=output_b,
    )
    assert output.read_text(encoding="utf-8") == output_b.read_text(
        encoding="utf-8"
    )


def test_generate_synthetic_stories_rejects_empty_output(tmp_path):
    teacher = _FakeTeacher(texts=["tiny"])
    with pytest.raises(ValueError):
        generate_synthetic_stories(
            teacher,
            num_stories=2,
            batch_size=2,
            min_chars=20,
            output_path=tmp_path / "none.txt",
        )


def test_prepare_synthetic_dataset(tmp_path):
    tokenizer, tokenizer_path, real_dir, _ = _make_tiny_assets(tmp_path)
    synthetic_path = tmp_path / "synthetic.txt"
    synthetic_text = (
        "Once upon a time a little dog played in the park."
        + EOT
        + "A girl named Lily smiled and threw the ball again."
        + EOT
    )
    synthetic_path.write_text(synthetic_text, encoding="utf-8")
    prepared = prepare_synthetic_dataset(
        synthetic_path,
        tokenizer_path,
        real_dir,
        tmp_path / "work",
    )
    split_dir = Path(prepared["split_dir"])
    assert (split_dir / "train.bin").exists()
    assert (split_dir / "val.bin").exists()
    assert (split_dir / "meta.json").exists()
    meta = prepared["meta"]
    assert meta["vocab_size"] == tokenizer.vocab_size
    assert meta["train_tokens"] == len(tokenizer.encode(synthetic_text))
    assert meta["val_tokens"] == 400
    assert meta["chars"] == len(synthetic_text)
    assert meta["chars_per_token"] > 0
    assert (split_dir / "val.bin").read_bytes() == (
        real_dir / "val.bin"
    ).read_bytes()
    with pytest.raises(FileNotFoundError):
        prepare_synthetic_dataset(
            tmp_path / "missing.txt",
            tokenizer_path,
            real_dir,
            tmp_path / "work",
        )


def test_run_distillation_end_to_end_tiny(tmp_path):
    tokenizer, tokenizer_path, real_dir, config_path = _make_tiny_assets(tmp_path)
    teacher = _FakeTeacher()
    results_path = tmp_path / "distill_results.json"
    results = run_distillation(
        config_path=config_path,
        real_data_dir=real_dir,
        tokenizer_path=tokenizer_path,
        synthetic_path=tmp_path / "synthetic.txt",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        results_path=results_path,
        num_stories=4,
        max_steps=2,
        batch_size=4,
        eval_batches=1,
        eval_interval=1,
        eval_iters=1,
        log_interval=1,
        seed=1337,
        device="cpu",
        teacher=teacher,
        teacher_batch_size=2,
        teacher_max_new_tokens=16,
        sample_max_new_tokens=8,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    summary = payload["summary"]
    assert summary["num_synthetic_stories"] == 4
    assert summary["logit_kd_feasible"] is False
    assert summary["tokens_seen"] == 2 * 4 * 16
    assert summary["synthetic_val_loss"] > 0
    assert summary["real_val_loss"] > 0
    assert summary["synthetic_val_perplexity"] == pytest.approx(
        math.exp(summary["synthetic_val_loss"])
    )
    assert payload["distillation_method"]["type"] == "sequence_level_kd"
    assert payload["distillation_method"]["logit_kd_feasible"] is False
    assert "151,936" in payload["distillation_method"]["reason"]
    assert payload["distillation_method"]["student_vocab_size"] == tokenizer.vocab_size
    assert payload["teacher_generation"]["num_stories"] == 4
    assert payload["teacher_generation"]["reused_existing"] is False
    for name in ("synthetic", "real"):
        run = payload["runs"][name]
        assert math.isfinite(run["final_val_loss"])
        assert run["final_val_perplexity"] == pytest.approx(
            math.exp(run["final_val_loss"])
        )
        assert isinstance(run["sample"], str)
        assert len(run["eval_curve"]) >= 1
    assert payload["comparison"]["same_val_set"] is True
    assert payload["comparison"]["same_token_budget"] is True
    assert payload["comparison"]["eval_tokens"] == 1 * 4 * 16
    synthetic_text = (tmp_path / "synthetic.txt").read_text(encoding="utf-8")
    assert payload["runs"]["synthetic"]["train_tokens"] == len(
        tokenizer.encode(synthetic_text)
    )


def test_run_distillation_skip_generation_reuses_file(tmp_path):
    tokenizer, tokenizer_path, real_dir, config_path = _make_tiny_assets(tmp_path)
    synthetic_path = tmp_path / "synthetic.txt"
    synthetic_path.write_text(
        "Once upon a time a little dog played in the park."
        + EOT
        + "A girl named Lily smiled and threw the ball again."
        + EOT,
        encoding="utf-8",
    )
    results = run_distillation(
        config_path=config_path,
        real_data_dir=real_dir,
        tokenizer_path=tokenizer_path,
        synthetic_path=synthetic_path,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        results_path=tmp_path / "results.json",
        num_stories=2,
        max_steps=1,
        batch_size=4,
        eval_batches=1,
        eval_interval=1,
        eval_iters=1,
        log_interval=1,
        seed=1337,
        device="cpu",
        skip_generation=True,
        sample_max_new_tokens=4,
    )
    assert results["teacher_generation"]["reused_existing"] is True
    assert results["teacher_generation"]["num_stories"] == 2
    assert results["summary"]["synthetic_train_tokens"] == len(
        tokenizer.encode(synthetic_path.read_text(encoding="utf-8"))
    )


def test_run_distillation_blocked_when_teacher_unavailable(tmp_path):
    _, tokenizer_path, real_dir, config_path = _make_tiny_assets(tmp_path)
    teacher = _FakeTeacher(available=False)
    results_path = tmp_path / "blocked.json"
    results = run_distillation(
        config_path=config_path,
        real_data_dir=real_dir,
        tokenizer_path=tokenizer_path,
        synthetic_path=tmp_path / "missing_synthetic.txt",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        results_path=results_path,
        num_stories=2,
        max_steps=1,
        batch_size=4,
        eval_batches=1,
        device="cpu",
        teacher=teacher,
    )
    assert results["blocked"] is True
    assert "teacher unavailable" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["blocked"] is True


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_distill_results.json"
    assert args.synthetic_path == "data/phase9/synthetic.txt"
    assert args.num_stories == 1500
    assert args.max_steps == 1500
    assert args.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert args.skip_generation is False


def test_main_passes_arguments(tmp_path, monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"verdict": "ok", "summary": {}}

    monkeypatch.setattr(distill_module, "run_distillation", fake_run)
    code = distill_module.main(
        [
            "--results",
            str(tmp_path / "r.json"),
            "--num-stories",
            "5",
            "--max-steps",
            "3",
            "--skip-generation",
        ]
    )
    assert code == 0
    assert captured["results_path"] == str(tmp_path / "r.json")
    assert captured["num_stories"] == 5
    assert captured["max_steps"] == 3
    assert captured["skip_generation"] is True
