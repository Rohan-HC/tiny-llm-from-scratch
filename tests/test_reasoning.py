"""Tests for the Phase 9 reasoning and test-time compute evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tiny_llm import reasoning as reasoning_module
from tiny_llm.reasoning import (
    ARCQuestion,
    Generation,
    LocalQwen,
    build_cot_prompt,
    build_direct_prompt,
    build_parser,
    build_verifier_prompt,
    extract_answer,
    find_arc_parquet,
    format_question,
    load_arc_easy,
    majority_vote,
    run_reasoning_eval,
)


def _write_arc_parquet(path: Path, n: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"q{i}",
                "question": f"What is the answer to question {i}?",
                "choices": {
                    "text": [f"option A {i}", f"option B {i}", f"option C {i}"],
                    "label": ["A", "B", "C"],
                },
                "answerKey": ["A", "B", "C"][i % 3],
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    return path


def _questions(n: int = 4) -> list[ARCQuestion]:
    return [
        ARCQuestion(
            id=f"q{i}",
            question=f"What is the answer to question {i}?",
            choices=[
                ("A", f"option A {i}"),
                ("B", f"option B {i}"),
                ("C", f"option C {i}"),
            ],
            answer=["A", "B", "C"][i % 3],
        )
        for i in range(n)
    ]


class _FakeModel:
    device = "cpu"

    def __init__(self, questions: list[ARCQuestion]):
        self.questions = questions
        self.calls: list[dict] = []

    def generate_batch(
        self,
        prompts,
        max_new_tokens=64,
        temperature=0.0,
        top_p=0.9,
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
        for prompt in prompts:
            question = next(q for q in self.questions if q.question in prompt)
            wrong = next(
                label for label in question.labels() if label != question.answer
            )
            if "verifying an answer" in prompt:
                text = f"Answer: {question.answer}"
            elif "Think step by step" in prompt:
                if temperature > 0:
                    text = (
                        f"Reasoning...\nAnswer: {question.answer}"
                        if seed % 3 != 0
                        else f"Reasoning...\nAnswer: {wrong}"
                    )
                else:
                    text = f"Reasoning...\nAnswer: {question.answer}"
            else:
                index = self.questions.index(question)
                text = question.answer if index % 2 == 0 else wrong
            results.append(
                Generation(
                    text=text,
                    prompt_tokens=len(prompt.split()),
                    completion_tokens=len(text.split()),
                    elapsed_s=0.001,
                )
            )
        return results


def test_find_arc_parquet_explicit_and_cached(tmp_path):
    explicit = _write_arc_parquet(tmp_path / "arc.parquet")
    assert find_arc_parquet(path=explicit) == explicit
    with pytest.raises(FileNotFoundError):
        find_arc_parquet(path=tmp_path / "missing.parquet")

    cached = _write_arc_parquet(
        tmp_path
        / "hub"
        / "datasets--allenai--ai2_arc"
        / "snapshots"
        / "abc"
        / "ARC-Easy"
        / "test-00000-of-00001.parquet"
    )
    assert find_arc_parquet(cache_dir=tmp_path / "hub") == cached
    with pytest.raises(FileNotFoundError):
        find_arc_parquet(cache_dir=tmp_path / "empty")


def test_load_arc_easy_deterministic_and_fields(tmp_path):
    parquet = _write_arc_parquet(tmp_path / "arc.parquet", n=8)
    first = load_arc_easy(path=parquet, num_questions=4, seed=1337)
    second = load_arc_easy(path=parquet, num_questions=4, seed=1337)
    assert [q.id for q in first] == [q.id for q in second]
    assert len(first) == 4
    assert all(len(q.choices) == 3 for q in first)
    assert all(q.answer in q.labels() for q in first)
    assert first[0].to_dict()["choices"][0]["label"] == "A"
    with pytest.raises(ValueError):
        load_arc_easy(path=parquet, num_questions=0)


def test_prompt_builders_include_question_and_choices():
    question = _questions(1)[0]
    formatted = format_question(question)
    assert question.question in formatted
    assert "A. option A 0" in formatted
    direct = build_direct_prompt(question)
    assert "only the letter" in direct
    assert formatted in direct
    cot = build_cot_prompt(question)
    assert "step by step" in cot
    assert formatted in cot
    verifier = build_verifier_prompt(question, "some reasoning", "B")
    assert "verifying an answer" in verifier
    assert "some reasoning" in verifier
    assert "Proposed answer: B" in verifier
    assert "Proposed answer: unknown" in build_verifier_prompt(
        question, "x", None
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B", "B"),
        ("B.", "B"),
        ("(C)", "C"),
        ("Answer: A", "A"),
        ("The answer is C.", "C"),
        ("Final answer: B", "B"),
        ("Reasoning...\nAnswer: C", "C"),
        ("Option B is correct.", "B"),
        ("I think the answer is D", "D"),
        ("A\nB\nC", "C"),
        ("no letter here", None),
        ("", None),
        ("Answer: Z", None),
    ],
)
def test_extract_answer_variants(text, expected):
    assert extract_answer(text, ["A", "B", "C", "D"]) == expected


def test_extract_answer_respects_valid_labels():
    assert extract_answer("Answer: D", ["A", "B", "C"]) is None
    assert extract_answer("Answer: C", ["A", "B", "C"]) == "C"


def test_majority_vote():
    assert majority_vote(["A", "B", "A"]) == "A"
    assert majority_vote(["B", "A", "A", "B"]) == "B"
    assert majority_vote([None, "C", None, "C"]) == "C"
    assert majority_vote([None, None]) is None
    assert majority_vote([]) is None


def test_local_qwen_is_lazy_and_reports_load_failure():
    model = LocalQwen(model_id="fake/model", device="cpu")
    assert model._model is None
    assert model._tokenizer is None
    with pytest.raises(ValueError):
        LocalQwen(batch_size=0)

    def boom():
        raise RuntimeError("boom")

    model._load = boom
    assert model.available() is False
    assert "boom" in (model.last_error or "")


def test_run_reasoning_eval_with_fake_model(tmp_path):
    parquet = _write_arc_parquet(tmp_path / "arc.parquet", n=6)
    questions = load_arc_easy(path=parquet, num_questions=4, seed=1337)
    fake = _FakeModel(questions)
    results_path = tmp_path / "reasoning.json"
    results = run_reasoning_eval(
        results_path=results_path,
        arc_path=parquet,
        num_questions=4,
        seed=1337,
        k=5,
        budgets=(8, 16),
        direct_max_new_tokens=8,
        cot_max_new_tokens=16,
        verifier_max_new_tokens=8,
        model=fake,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    assert payload["summary"]["num_questions"] == 4
    assert payload["summary"]["direct_accuracy"] == pytest.approx(0.5)
    assert payload["summary"]["cot_accuracy"] == pytest.approx(1.0)
    assert payload["summary"]["self_consistency_accuracy"] == pytest.approx(1.0)
    assert payload["summary"]["verifier_accuracy"] == pytest.approx(1.0)
    assert payload["summary"]["thinking_budget_accuracies"] == {
        "8": pytest.approx(1.0),
        "16": pytest.approx(1.0),
    }
    assert set(payload["methods"]) == {
        "direct",
        "cot",
        "self_consistency",
        "verifier_loop",
    }
    assert set(payload["thinking_budget"]) == {"8", "16"}
    assert len(payload["accuracy_vs_compute"]) == 6
    assert payload["accuracy_vs_compute"][0]["accuracy"] == pytest.approx(1.0)
    assert payload["methods"]["self_consistency"]["k"] == 5
    assert payload["methods"]["self_consistency"]["total_tokens"] > 0
    assert payload["methods"]["verifier_loop"]["revision_rate"] == 0.0
    assert len(payload["samples"]) == 4
    assert payload["samples"][0]["answer"] in {"A", "B", "C"}
    assert payload["config"]["budgets"] == [8, 16]
    assert len(fake.calls) == 1 + 1 + 5 + 1 + 1


def test_run_reasoning_eval_blocked_when_model_unavailable(tmp_path, monkeypatch):
    parquet = _write_arc_parquet(tmp_path / "arc.parquet", n=4)

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            self.last_error = "RuntimeError: model missing"

        def available(self):
            return False

    monkeypatch.setattr(reasoning_module, "LocalQwen", _Unavailable)
    results_path = tmp_path / "blocked.json"
    results = run_reasoning_eval(
        results_path=results_path,
        arc_path=parquet,
        num_questions=2,
        budgets=(8,),
    )
    assert results["blocked"] is True
    assert "model missing" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["blocked"] is True
    assert payload["summary"]["blocked"] is True


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_reasoning_results.json"
    assert args.num_questions == 40
    assert args.k == 5
    assert args.budgets == "32,128,256"
    assert args.model_id == "Qwen/Qwen2.5-0.5B-Instruct"


def test_main_passes_arguments(tmp_path, monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"verdict": "ok", "summary": {}}

    monkeypatch.setattr(reasoning_module, "run_reasoning_eval", fake_run)
    code = reasoning_module.main(
        [
            "--results",
            str(tmp_path / "r.json"),
            "--num-questions",
            "3",
            "--budgets",
            "8,16",
            "--k",
            "2",
        ]
    )
    assert code == 0
    assert captured["results_path"] == str(tmp_path / "r.json")
    assert captured["num_questions"] == 3
    assert captured["budgets"] == (8, 16)
    assert captured["k"] == 2
