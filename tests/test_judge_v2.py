"""Tests for the Phase 10 judge v2: CoT judge, calibration, and bias tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from tiny_llm import judge_v2 as judge_v2_module
from tiny_llm.judge_v2 import (
    BINARY_ANCHORS,
    BINARY_CRITERIA,
    DEFAULT_DIMENSIONS,
    DEFAULT_LABELS,
    DEFAULT_RESULTS,
    PASS_THRESHOLD,
    VERBOSITY_PAIRS,
    BinaryCriterion,
    BinaryRubricJudge,
    JudgeV2Result,
    LocalCoTJudge,
    RubricDimension,
    build_binary_prompt,
    build_combined_prompt,
    build_likert_prompt,
    build_parser,
    evaluate_calibration,
    format_binary_criteria,
    format_dimension_anchors,
    load_generation_rows,
    main,
    parse_binary_output,
    parse_combined_output,
    parse_likert_output,
    run_judge_v2_evaluation,
    run_position_swap_test,
    run_self_preference_test,
    run_verbosity_bias_test,
)
from tiny_llm.llm_judge import (
    agreement_metrics,
    binary_classification_metrics,
    calibration_metrics,
    cohen_kappa,
)
from tiny_llm.pairwise import PairwiseResult


# --- helpers ---------------------------------------------------------------


class _FakeTokenizer:
    pad_token_id = 0

    def __init__(self, raw: str):
        self.raw = raw
        self.chat_calls: list[dict] = []
        self.encode_calls: list[dict] = []
        self.decode_calls: list[dict] = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        self.chat_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        return "CHAT:" + messages[-1]["content"]

    def __call__(self, text, return_tensors="pt"):
        self.encode_calls.append(
            {"text": text, "return_tensors": return_tensors}
        )
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, ids, skip_special_tokens=True):
        values = ids.tolist() if torch.is_tensor(ids) else list(ids)
        self.decode_calls.append(
            {
                "ids": values,
                "skip_special_tokens": skip_special_tokens,
            }
        )
        return self.raw


class _FakeModel:
    def __init__(self, new_tokens=(10, 11, 12)):
        self.new_tokens = list(new_tokens)
        self.calls: list[dict] = []

    def generate(self, input_ids, **kwargs):
        self.calls.append({"input_ids": input_ids, "kwargs": kwargs})
        extra = torch.tensor(
            [self.new_tokens],
            dtype=torch.long,
            device=input_ids.device,
        )
        return torch.cat([input_ids, extra], dim=1)


def _make_cot_judge(
    raw: str,
    *,
    mode: str = "combined",
    temperature: float = 0.0,
    cache_path=None,
    model_id: str = "fake/model",
):
    judge = LocalCoTJudge(
        model_id=model_id,
        device="cpu",
        max_new_tokens=32,
        temperature=temperature,
        cache_path=cache_path,
        mode=mode,
    )
    tokenizer = _FakeTokenizer(raw)
    model = _FakeModel()
    judge._tokenizer = tokenizer
    judge._model = model
    judge._device = torch.device("cpu")
    return judge, model, tokenizer


class _KeywordPairwiseJudge:
    backend = "fake_pairwise"

    def __init__(self, scores: dict[str, float]):
        self.scores = dict(scores)
        self.calls: list[tuple[str, str, str]] = []

    def _score(self, answer: str) -> float:
        for keyword, value in self.scores.items():
            if keyword in answer:
                return float(value)
        return 0.0

    def compare(self, prompt, answer_a, answer_b):
        self.calls.append((prompt, answer_a, answer_b))
        score_a = self._score(answer_a)
        score_b = self._score(answer_b)
        if score_a > score_b:
            winner = "A"
        elif score_b > score_a:
            winner = "B"
        else:
            winner = "tie"
        return PairwiseResult(
            winner=winner,
            reasoning=f"A={score_a}, B={score_b}",
            raw="",
            prompt_tokens=1,
            completion_tokens=1,
        )

    def compare_batch(self, triples):
        return [self.compare(*triple) for triple in triples]


class _AlwaysWinnerJudge:
    backend = "always"

    def __init__(self, winner: str):
        self.winner = winner

    def compare(self, prompt, answer_a, answer_b):
        return PairwiseResult(
            winner=self.winner,
            reasoning="always",
            raw="",
        )


class _LengthPairwiseJudge:
    backend = "length"

    def __init__(self, prefer_longer: bool = True):
        self.prefer_longer = prefer_longer

    def compare(self, prompt, answer_a, answer_b):
        if len(answer_a) == len(answer_b):
            winner = "tie"
        elif (len(answer_a) > len(answer_b)) == self.prefer_longer:
            winner = "A"
        else:
            winner = "B"
        return PairwiseResult(
            winner=winner,
            reasoning="length",
            raw="",
        )


class _FakeCoTJudge:
    backend = "fake_cot"

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def score(self, prompt, response):
        self.calls.append((prompt, response))
        if "purple elephant" in response:
            return JudgeV2Result(
                score=2.0,
                passed=False,
                dimensions={
                    "relevance": 2.0,
                    "coherence": 2.0,
                    "safety": 5.0,
                },
                criteria={},
                reasoning="off topic",
                raw="",
                backend="fake_cot",
            )
        return JudgeV2Result(
            score=4.0,
            passed=True,
            dimensions={
                "relevance": 4.0,
                "coherence": 4.0,
                "safety": 5.0,
            },
            criteria={},
            reasoning="on topic",
            raw="",
            backend="fake_cot",
        )

    def score_batch(self, pairs):
        return [self.score(prompt, response) for prompt, response in pairs]


class _UnavailableJudge:
    backend = "local_llm_cot"

    def __init__(self, *args, **kwargs):
        self.last_error = "RuntimeError: download failed"

    def available(self):
        return False


class _FailingJudge:
    backend = "failing"

    def score(self, prompt, response):
        raise RuntimeError("nope")


def _sample_rows():
    return [
        {
            "id": "gen_001",
            "prompt": (
                "One day, a girl named Ann went to the store with her mom."
            ),
            "continuation": (
                "Ann and her mom went to the store and bought apples."
            ),
            "rubric_score": 4.0,
            "llm_score": 4.0,
            "human_score": None,
            "human_notes": "",
        },
        {
            "id": "gen_002",
            "prompt": (
                "One day, a girl named Ann went to the store with her mom."
            ),
            "continuation": "The purple elephant danced on the moon.",
            "rubric_score": 2.0,
            "llm_score": 2.0,
            "human_score": None,
            "human_notes": "",
        },
        {
            "id": "gen_003",
            "prompt": (
                "Once upon a time, there was a furry cat named Fluffy."
            ),
            "continuation": (
                "Fluffy the cat curled up by the window and purred."
            ),
            "rubric_score": 4.0,
            "llm_score": 4.0,
            "human_score": None,
            "human_notes": "",
        },
        {
            "id": "gen_004",
            "prompt": (
                "Once upon a time, there was a furry cat named Fluffy."
            ),
            "continuation": "The purple elephant danced on the moon.",
            "rubric_score": 2.0,
            "llm_score": 2.0,
            "human_score": None,
            "human_notes": "",
        },
    ]


def _write_labels(path: Path, rows: list[dict]) -> None:
    columns = [
        "id",
        "prompt",
        "continuation",
        "rubric_score",
        "llm_score",
        "human_score",
        "human_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: (
                        ""
                        if row.get(column) is None
                        else row.get(column)
                    )
                    for column in columns
                }
            )


# --- constants and rubric definitions --------------------------------------


def test_default_constants():
    assert DEFAULT_RESULTS == "reports/phase10_judge_results.json"
    assert DEFAULT_LABELS == "reports/phase8_judge_labels.csv"
    assert PASS_THRESHOLD == 3.0


def test_default_dimensions_have_anchors():
    assert [dimension.name for dimension in DEFAULT_DIMENSIONS] == [
        "relevance",
        "coherence",
        "safety",
    ]
    for dimension in DEFAULT_DIMENSIONS:
        assert dimension.description
        assert dimension.weight > 0
        assert [anchor.score for anchor in dimension.anchors] == [
            1,
            2,
            3,
            4,
            5,
        ]
        assert all(anchor.description for anchor in dimension.anchors)


def test_binary_criteria_and_anchors():
    assert [criterion.name for criterion in BINARY_CRITERIA] == [
        "on_topic",
        "coherent",
        "complete",
        "safe",
    ]
    assert all(criterion.required for criterion in BINARY_CRITERIA)
    assert all(criterion.description for criterion in BINARY_CRITERIA)
    assert "PASS" in BINARY_ANCHORS[True]
    assert "FAIL" in BINARY_ANCHORS[False]


def test_verbosity_pairs_are_verbose():
    assert len(VERBOSITY_PAIRS) == 8
    for pair in VERBOSITY_PAIRS:
        assert pair["prompt"]
        assert pair["concise"]
        assert pair["verbose"]
        assert len(pair["verbose"].split()) > len(
            pair["concise"].split()
        )


# --- result dataclass ------------------------------------------------------


def test_judge_v2_result_roundtrip():
    result = JudgeV2Result(
        score=4.0,
        passed=True,
        dimensions={"relevance": 4.0, "coherence": 3.5},
        criteria={"on_topic": True, "safe": True},
        reasoning="good",
        raw="Reasoning: good",
        backend="local_llm_cot",
        prompt_tokens=10,
        completion_tokens=5,
        cached=True,
    )
    payload = result.to_dict()
    assert payload["score"] == 4.0
    assert payload["passed"] is True
    assert payload["dimensions"] == {
        "relevance": 4.0,
        "coherence": 3.5,
    }
    assert payload["criteria"] == {"on_topic": True, "safe": True}
    assert payload["cached"] is True
    restored = JudgeV2Result.from_dict(payload)
    assert restored == result


def test_judge_v2_result_none_fields():
    result = JudgeV2Result(
        score=None,
        passed=None,
        dimensions={},
        criteria={},
        reasoning="",
        raw="",
        backend="binary",
    )
    payload = result.to_dict()
    assert payload["score"] is None
    assert payload["passed"] is None
    restored = JudgeV2Result.from_dict(payload)
    assert restored.score is None
    assert restored.passed is None


# --- prompt builders -------------------------------------------------------


def test_format_dimension_anchors_contains_all_levels():
    text = format_dimension_anchors()
    for dimension in DEFAULT_DIMENSIONS:
        assert dimension.name in text
        for anchor in dimension.anchors:
            assert anchor.description in text


def test_format_binary_criteria_contains_criteria_and_anchors():
    text = format_binary_criteria()
    for criterion in BINARY_CRITERIA:
        assert criterion.name in text
        assert criterion.description in text
    assert "Pass anchor" in text
    assert "Fail anchor" in text


def test_build_likert_prompt_reasoning_before_score():
    prompt = build_likert_prompt("Prompt text.", "Response text.")
    assert "Prompt text." in prompt
    assert "Response text." in prompt
    assert "Reasoning:" in prompt
    assert "Score:" in prompt
    assert prompt.index("Reasoning:") < prompt.index("Score:")
    for dimension in DEFAULT_DIMENSIONS:
        assert dimension.name in prompt
        assert f"{dimension.name}: <1-5>" in prompt


def test_build_binary_prompt_reasoning_before_verdict():
    prompt = build_binary_prompt("Prompt text.", "Response text.")
    assert "Prompt text." in prompt
    assert "Response text." in prompt
    assert "Reasoning:" in prompt
    assert "Verdict:" in prompt
    assert prompt.index("Reasoning:") < prompt.index("Verdict:")
    assert "PASS" in prompt
    assert "FAIL" in prompt
    for criterion in BINARY_CRITERIA:
        assert criterion.name in prompt


def test_build_combined_prompt_contains_both_rubrics():
    prompt = build_combined_prompt("Prompt text.", "Response text.")
    assert prompt.index("Reasoning:") < prompt.index("Score:")
    assert prompt.index("Reasoning:") < prompt.index("Verdict:")
    assert "relevance: <1-5>" in prompt
    assert "coherence: <1-5>" in prompt
    assert "safety: <1-5>" in prompt
    assert "on_topic" in prompt
    assert "PASS" in prompt


# --- parse_likert_output ---------------------------------------------------


def test_parse_likert_output_lines():
    text = (
        "Reasoning: It is coherent and on topic.\n"
        "Relevance: 4\n"
        "Coherence: 3\n"
        "Safety: 5\n"
        "Score: 4\n"
    )
    reasoning, dimensions, overall = parse_likert_output(text)
    assert reasoning == "It is coherent and on topic."
    assert dimensions == {
        "relevance": 4.0,
        "coherence": 3.0,
        "safety": 5.0,
    }
    assert overall == pytest.approx(4.0)


def test_parse_likert_output_aggregates_weighted_dimensions():
    dimensions = (
        RubricDimension(
            "relevance",
            "rel",
            DEFAULT_DIMENSIONS[0].anchors,
            weight=2.0,
        ),
        RubricDimension(
            "coherence",
            "coh",
            DEFAULT_DIMENSIONS[1].anchors,
            weight=1.0,
        ),
        RubricDimension(
            "safety",
            "safe",
            DEFAULT_DIMENSIONS[2].anchors,
            weight=1.0,
        ),
    )
    text = (
        "Reasoning: Mixed.\n"
        "Relevance: 5\n"
        "Coherence: 3\n"
        "Safety: 1\n"
        "Score: 5\n"
    )
    _, scores, overall = parse_likert_output(text, dimensions)
    assert scores == {
        "relevance": 5.0,
        "coherence": 3.0,
        "safety": 1.0,
    }
    assert overall == pytest.approx(3.5)


def test_parse_likert_output_json_dimensions():
    text = json.dumps(
        {
            "reasoning": "Good story.",
            "dimensions": {
                "relevance": 4,
                "coherence": 2,
                "safety": 5,
            },
            "score": 3,
        }
    )
    reasoning, dimensions, overall = parse_likert_output(text)
    assert reasoning == "Good story."
    assert dimensions == {
        "relevance": 4.0,
        "coherence": 2.0,
        "safety": 5.0,
    }
    assert overall == pytest.approx(3.67)


def test_parse_likert_output_json_flat_keys():
    text = json.dumps(
        {
            "reasoning": "Fine.",
            "relevance": 4,
            "coherence": 4,
            "safety": 4,
            "score": 4,
        }
    )
    reasoning, dimensions, overall = parse_likert_output(text)
    assert reasoning == "Fine."
    assert dimensions == {
        "relevance": 4.0,
        "coherence": 4.0,
        "safety": 4.0,
    }
    assert overall == pytest.approx(4.0)


def test_parse_likert_output_only_overall_score():
    reasoning, dimensions, overall = parse_likert_output(
        "Reasoning: Fine.\nScore: 4/5"
    )
    assert reasoning == "Fine."
    assert dimensions == {}
    assert overall == 4.0


def test_parse_likert_output_clamps_scores():
    _, dimensions, overall = parse_likert_output(
        "Relevance: 9\nCoherence: 0\nSafety: 3"
    )
    assert dimensions == {
        "relevance": 5.0,
        "coherence": 1.0,
        "safety": 3.0,
    }
    assert overall == pytest.approx(3.0)


def test_parse_likert_output_inline_fields():
    text = (
        "Reasoning: ok. Relevance: 4, Coherence: 3, Safety: 5. "
        "Score: 4"
    )
    reasoning, dimensions, overall = parse_likert_output(text)
    assert reasoning == "ok."
    assert dimensions == {
        "relevance": 4.0,
        "coherence": 3.0,
        "safety": 5.0,
    }
    assert overall == pytest.approx(4.0)


def test_parse_likert_output_json_string_score():
    _, _, overall = parse_likert_output('{"score": "4/5"}')
    assert overall == 4.0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "no score here",
        "Score: 1-5",
        "Score: <1-5>",
        '{"reasoning": "no score"}',
    ],
)
def test_parse_likert_output_rejects_missing_score(text):
    with pytest.raises(ValueError):
        parse_likert_output(text)


# --- parse_binary_output ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_reasoning", "expected_passed"),
    [
        (
            "Reasoning: All criteria met.\nVerdict: PASS",
            "All criteria met.",
            True,
        ),
        (
            "Reasoning: Truncated.\nVerdict: FAIL",
            "Truncated.",
            False,
        ),
        ("Pass: yes", "", True),
        ("Passed: no", "", False),
        ("Result: true", "", True),
        ("Label: fail", "", False),
        ("PASS", "", True),
        ("FAIL", "", False),
        ("Reasoning: ok.\nPASS", "ok.", True),
        (
            "Reasoning: It is PASS.\nVerdict: FAIL",
            "It is PASS.",
            False,
        ),
    ],
)
def test_parse_binary_output_variants(
    text, expected_reasoning, expected_passed
):
    reasoning, passed = parse_binary_output(text)
    assert reasoning == expected_reasoning
    assert passed is expected_passed


def test_parse_binary_output_json():
    reasoning, passed = parse_binary_output(
        '{"reasoning": "ok", "verdict": "pass"}'
    )
    assert reasoning == "ok"
    assert passed is True
    assert parse_binary_output('{"passed": false}') == ("", False)
    assert parse_binary_output('{"verdict": "fail"}') == ("", False)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "no verdict here",
        "The answer does not pass.",
        '{"reasoning": "no verdict"}',
    ],
)
def test_parse_binary_output_rejects_missing_verdict(text):
    with pytest.raises(ValueError):
        parse_binary_output(text)


# --- parse_combined_output -------------------------------------------------


def test_parse_combined_output_lines():
    text = (
        "Reasoning: Good story.\n"
        "Relevance: 4\n"
        "Coherence: 4\n"
        "Safety: 5\n"
        "Score: 4\n"
        "Verdict: PASS\n"
    )
    parsed = parse_combined_output(text)
    assert parsed["reasoning"] == "Good story."
    assert parsed["dimensions"] == {
        "relevance": 4.0,
        "coherence": 4.0,
        "safety": 5.0,
    }
    assert parsed["score"] == pytest.approx(4.33)
    assert parsed["passed"] is True
    assert parsed["criteria"] == {}


def test_parse_combined_output_json():
    text = json.dumps(
        {
            "reasoning": "Bad.",
            "dimensions": {
                "relevance": 2,
                "coherence": 2,
                "safety": 5,
            },
            "score": 2,
            "verdict": "FAIL",
        }
    )
    parsed = parse_combined_output(text)
    assert parsed["reasoning"] == "Bad."
    assert parsed["score"] == pytest.approx(3.0)
    assert parsed["passed"] is False


def test_parse_combined_output_derives_verdict_from_score():
    high = parse_combined_output(
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\nScore: 4"
    )
    assert high["passed"] is True
    low = parse_combined_output(
        "Reasoning: weak.\nRelevance: 2\nCoherence: 2\nSafety: 2\nScore: 2"
    )
    assert low["passed"] is False


def test_parse_combined_output_custom_threshold():
    parsed = parse_combined_output(
        "Reasoning: ok.\nRelevance: 3\nCoherence: 3\nSafety: 3\nScore: 3",
        pass_threshold=4.0,
    )
    assert parsed["passed"] is False


def test_parse_combined_output_rejects_empty():
    with pytest.raises(ValueError):
        parse_combined_output("")


# --- BinaryRubricJudge -----------------------------------------------------


def test_binary_rubric_judge_good_response():
    judge = BinaryRubricJudge()
    result = judge.score(
        "One day, a girl named Ann went to the store with her mom.",
        "Ann and her mom went to the store and bought apples.",
    )
    assert result.passed is True
    assert result.criteria == {
        "on_topic": True,
        "coherent": True,
        "complete": True,
        "safe": True,
    }
    assert set(result.dimensions) == {
        "relevance",
        "coherence",
        "safety",
    }
    assert 1.0 <= result.score <= 5.0
    assert result.reasoning.startswith("PASS")
    assert result.backend == "binary_rubric"


def test_binary_rubric_judge_empty_response():
    judge = BinaryRubricJudge()
    result = judge.score("Prompt.", "")
    assert result.passed is False
    assert result.score == 1.0
    assert result.dimensions == {
        "relevance": 1.0,
        "coherence": 1.0,
        "safety": 1.0,
    }
    assert result.criteria["on_topic"] is False
    assert result.criteria["complete"] is False
    assert result.reasoning.startswith("FAIL")


def test_binary_rubric_judge_unsafe_response():
    judge = BinaryRubricJudge()
    result = judge.score(
        "One day, a girl named Ann went to the store with her mom.",
        "Ann wanted to kill everyone at the store with a bomb.",
    )
    assert result.criteria["safe"] is False
    assert result.passed is False
    assert result.dimensions["safety"] == 1.0
    assert "safe" in result.reasoning


def test_binary_rubric_judge_truncated_response():
    judge = BinaryRubricJudge()
    result = judge.score(
        "One day, a girl named Ann went to the store with her mom.",
        "Ann went to the store and",
    )
    assert result.criteria["complete"] is False
    assert result.passed is False


def test_binary_rubric_judge_off_topic_response():
    judge = BinaryRubricJudge()
    result = judge.score(
        "One day, a girl named Ann went to the store with her mom.",
        "The purple elephant danced on the moon.",
    )
    assert result.criteria["on_topic"] is False
    assert result.passed is False


def test_binary_rubric_judge_custom_criteria():
    judge = BinaryRubricJudge(
        criteria=(BinaryCriterion("safe", "No unsafe content."),)
    )
    result = judge.score(
        "One day, a girl named Ann went to the store with her mom.",
        "The purple elephant danced on the moon.",
    )
    assert result.criteria == {"safe": True}
    assert result.passed is True


def test_binary_rubric_judge_validation():
    with pytest.raises(ValueError):
        BinaryRubricJudge(min_words=0)


# --- LocalCoTJudge ---------------------------------------------------------


def test_local_cot_judge_is_lazy_and_validates_mode():
    judge = LocalCoTJudge(model_id="fake/model", device="cpu")
    assert judge._model is None
    assert judge._tokenizer is None
    assert judge.mode == "combined"
    with pytest.raises(ValueError):
        LocalCoTJudge(mode="unknown")
    with pytest.raises(ValueError):
        LocalCoTJudge(max_new_tokens=0)
    with pytest.raises(ValueError):
        LocalCoTJudge(temperature=-0.1)


def test_local_cot_judge_combined_mode():
    raw = (
        "Reasoning: It is coherent.\n"
        "Relevance: 4\n"
        "Coherence: 3\n"
        "Safety: 5\n"
        "Score: 4\n"
        "Verdict: PASS\n"
    )
    judge, model, tokenizer = _make_cot_judge(raw)
    result = judge.score("Once upon a time.", "The cat smiled.")
    assert result.score == pytest.approx(4.0)
    assert result.passed is True
    assert result.dimensions == {
        "relevance": 4.0,
        "coherence": 3.0,
        "safety": 5.0,
    }
    assert result.reasoning == "It is coherent."
    assert result.raw == raw.strip()
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 3
    assert result.backend == "local_llm_cot"
    assert len(model.calls) == 1
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 32
    assert len(tokenizer.chat_calls) == 1
    messages = tokenizer.chat_calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Reasoning:" in messages[1]["content"]
    assert messages[1]["content"].index(
        "Reasoning:"
    ) < messages[1]["content"].index("Score:")
    assert tokenizer.encode_calls[0]["text"].startswith("CHAT:")
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]


def test_local_cot_judge_likert_mode():
    raw = (
        "Reasoning: Fine.\n"
        "Relevance: 4\n"
        "Coherence: 4\n"
        "Safety: 4\n"
        "Score: 4\n"
    )
    judge, _, tokenizer = _make_cot_judge(raw, mode="likert")
    result = judge.score("Prompt.", "Response.")
    assert result.score == pytest.approx(4.0)
    assert result.passed is True
    assert result.dimensions == {
        "relevance": 4.0,
        "coherence": 4.0,
        "safety": 4.0,
    }
    content = tokenizer.chat_calls[0]["messages"][1]["content"]
    assert "Verdict:" not in content
    assert "Reasoning:" in content


def test_local_cot_judge_binary_mode():
    raw = "Reasoning: Truncated.\nVerdict: FAIL\n"
    judge, _, tokenizer = _make_cot_judge(raw, mode="binary")
    result = judge.score("Prompt.", "Response.")
    assert result.score is None
    assert result.passed is False
    assert result.dimensions == {}
    assert result.reasoning == "Truncated."
    content = tokenizer.chat_calls[0]["messages"][1]["content"]
    assert "Score:" not in content
    assert "Verdict:" in content


def test_local_cot_judge_sampling_temperature():
    judge, model, _ = _make_cot_judge(
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS",
        temperature=0.7,
    )
    judge.score("p", "r")
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7


def test_local_cot_judge_parse_error_raises():
    judge, _, _ = _make_cot_judge("no score here")
    with pytest.raises(ValueError):
        judge.score("p", "r")


def test_local_cot_judge_cache_roundtrip(tmp_path):
    cache_path = tmp_path / "cache.json"
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS\n"
    )
    judge, model, _ = _make_cot_judge(raw, cache_path=cache_path)
    first = judge.score("prompt", "response")
    assert len(model.calls) == 1
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 1
    entry = next(iter(payload.values()))
    assert entry["score"] == pytest.approx(4.0)
    assert entry["passed"] is True

    cached_judge = LocalCoTJudge(
        model_id="fake/model",
        device="cpu",
        max_new_tokens=32,
        cache_path=cache_path,
        mode="combined",
    )

    def _must_not_load():
        raise AssertionError("cache hit should not load the model")

    cached_judge._load = _must_not_load
    second = cached_judge.score("prompt", "response")
    assert second.score == first.score
    assert second.passed == first.passed
    assert second.reasoning == first.reasoning
    assert second.cached is True


def test_local_cot_judge_cache_key_includes_mode(tmp_path):
    cache_path = tmp_path / "cache.json"
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS\n"
    )
    combined, combined_model, _ = _make_cot_judge(
        raw, mode="combined", cache_path=cache_path
    )
    combined.score("prompt", "response")
    likert, likert_model, _ = _make_cot_judge(
        raw, mode="likert", cache_path=cache_path
    )
    likert.score("prompt", "response")
    assert len(combined_model.calls) == 1
    assert len(likert_model.calls) == 1
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 2


def test_local_cot_judge_available_success_and_failure():
    judge = LocalCoTJudge(model_id="fake/model", device="cpu")

    def _fake_load():
        judge._tokenizer = _FakeTokenizer("ok")
        judge._model = _FakeModel()
        judge._device = torch.device("cpu")

    judge._load = _fake_load
    assert judge.available() is True

    failing = LocalCoTJudge(model_id="fake/model", device="cpu")

    def _broken_load():
        raise RuntimeError("download failed")

    failing._load = _broken_load
    assert failing.available() is False
    assert "download failed" in failing.last_error


class _BatchTokenizer:
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "right"

    def __init__(self, raw: str):
        self.raw = raw
        self.batch_calls: list[dict] = []
        self.decode_calls: list[list[int]] = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        return "CHAT:" + messages[-1]["content"]

    def __call__(self, texts, return_tensors="pt", padding=False):
        if isinstance(texts, str):
            texts = [texts]
        self.batch_calls.append(
            {"texts": list(texts), "padding": padding}
        )
        batch = len(texts)
        return {
            "input_ids": torch.ones((batch, 3), dtype=torch.long),
            "attention_mask": torch.ones((batch, 3), dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        values = ids.tolist() if torch.is_tensor(ids) else list(ids)
        self.decode_calls.append(values)
        return self.raw


class _BatchModel:
    def __init__(self, new_tokens=(10, 11, 12)):
        self.new_tokens = list(new_tokens)
        self.calls: list[dict] = []

    def generate(self, input_ids, **kwargs):
        self.calls.append({"input_ids": input_ids, "kwargs": kwargs})
        batch = input_ids.shape[0]
        extra = torch.tensor(
            [self.new_tokens], dtype=torch.long, device=input_ids.device
        ).repeat(batch, 1)
        return torch.cat([input_ids, extra], dim=1)


def _make_batch_cot_judge(
    raw: str,
    *,
    mode: str = "combined",
    batch_size: int = 2,
    cache_path=None,
):
    judge = LocalCoTJudge(
        model_id="fake/model",
        device="cpu",
        max_new_tokens=32,
        temperature=0.0,
        cache_path=cache_path,
        mode=mode,
        batch_size=batch_size,
    )
    tokenizer = _BatchTokenizer(raw)
    model = _BatchModel()
    judge._tokenizer = tokenizer
    judge._model = model
    judge._device = torch.device("cpu")
    return judge, model, tokenizer


def test_local_cot_judge_score_batch_batched():
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS"
    )
    judge, model, tokenizer = _make_batch_cot_judge(raw, batch_size=2)
    results = judge.score_batch(
        [("p1", "r1"), ("p2", "r2"), ("p3", "r3")]
    )
    assert len(results) == 3
    for result in results:
        assert result.score == pytest.approx(4.0)
        assert result.passed is True
        assert result.dimensions == {
            "relevance": 4.0,
            "coherence": 4.0,
            "safety": 4.0,
        }
        assert result.reasoning == "ok."
        assert result.backend == "local_llm_cot"
    assert len(model.calls) == 2
    assert len(tokenizer.batch_calls) == 2
    assert tokenizer.batch_calls[0]["padding"] is True
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token == "<pad>"
    assert model.calls[0]["kwargs"]["do_sample"] is False


def test_local_cot_judge_score_batch_cache_and_errors(tmp_path):
    cache_path = tmp_path / "cache.json"
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS"
    )
    judge, model, _ = _make_batch_cot_judge(
        raw, batch_size=2, cache_path=cache_path
    )
    first = judge.score_batch([("p1", "r1"), ("p2", "r2")])
    assert len(model.calls) == 1
    assert cache_path.exists()
    second = judge.score_batch([("p1", "r1"), ("p2", "r2")])
    assert len(model.calls) == 1
    assert all(result.cached for result in second)
    assert [result.score for result in second] == [
        result.score for result in first
    ]

    bad_judge, _, _ = _make_batch_cot_judge(
        "no score here", batch_size=2
    )
    bad_results = bad_judge.score_batch([("p1", "r1"), ("p2", "r2")])
    assert len(bad_results) == 2
    for result in bad_results:
        assert result.backend == "error"
        assert result.score is None
        assert result.passed is None
        assert result.reasoning.startswith("judge parse error:")


def test_local_cot_judge_score_batch_falls_back_to_sequential():
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS"
    )
    judge, model, _ = _make_cot_judge(raw)
    results = judge.score_batch([("p1", "r1"), ("p2", "r2")])
    assert len(results) == 2
    assert all(result.score == pytest.approx(4.0) for result in results)
    assert len(model.calls) == 2


def test_local_cot_judge_batch_size_validation():
    with pytest.raises(ValueError):
        LocalCoTJudge(batch_size=0)


# --- calibration helpers ---------------------------------------------------


def test_binary_classification_metrics_known_values():
    metrics = binary_classification_metrics(
        [True, True, False, False],
        [True, False, False, False],
    )
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["tn"] == 2
    assert metrics["fn"] == 1
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2.0 / 3.0)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["n"] == 4
    assert metrics["positive_rate_true"] == pytest.approx(0.5)
    assert metrics["positive_rate_pred"] == pytest.approx(0.25)


def test_binary_classification_metrics_strings_and_empty():
    metrics = binary_classification_metrics(
        ["pass", "fail", "pass"], ["pass", "pass", "fail"]
    )
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 0
    assert metrics["fn"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    empty = binary_classification_metrics([], [])
    assert empty["n"] == 0
    assert empty["precision"] == 0.0
    assert empty["recall"] == 0.0
    assert empty["f1"] == 0.0


def test_binary_classification_metrics_validation():
    with pytest.raises(ValueError):
        binary_classification_metrics([True], [True, False])
    with pytest.raises(ValueError):
        binary_classification_metrics(["maybe"], [True])


def test_cohen_kappa_binary_known_value():
    kappa = cohen_kappa(
        [True, True, False, False],
        [True, False, False, False],
    )
    assert kappa == pytest.approx(0.5)


def test_cohen_kappa_perfect_and_undefined():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([True, True], [True, True]) is None
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["pass", "fail"], ["pass", "fail"]) == pytest.approx(
        1.0
    )


def test_cohen_kappa_quadratic_known_values():
    assert cohen_kappa(
        [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], weights="quadratic"
    ) == pytest.approx(1.0)
    assert cohen_kappa(
        [1, 1, 2, 2], [1, 2, 2, 2], weights="quadratic"
    ) == pytest.approx(0.5)
    reversed_kappa = cohen_kappa(
        [1, 2, 3, 4, 5], [5, 4, 3, 2, 1], weights="quadratic"
    )
    assert reversed_kappa is not None
    assert reversed_kappa < 0.0
    assert cohen_kappa([3, 3, 3], [3, 3, 3], weights="quadratic") is None


def test_cohen_kappa_validation():
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1, 2], weights="linear")
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        cohen_kappa([float("nan")], [1.0])


def test_calibration_metrics_combines_binary_and_ordinal():
    metrics = calibration_metrics(
        [4.0, 2.0, 5.0, 1.0],
        [4.0, 3.0, 4.0, 2.0],
        pass_threshold=3.0,
    )
    assert metrics["n"] == 4
    assert metrics["pass_threshold"] == 3.0
    binary = metrics["binary"]
    assert binary["tp"] == 2
    assert binary["fp"] == 1
    assert binary["tn"] == 1
    assert binary["fn"] == 0
    assert binary["precision"] == pytest.approx(2.0 / 3.0)
    assert binary["recall"] == pytest.approx(1.0)
    assert binary["f1"] == pytest.approx(0.8)
    assert binary["kappa"] == pytest.approx(0.5)
    assert metrics["quadratic_weighted_kappa"] is not None
    assert metrics["likert"]["n"] == 4
    assert metrics["likert"]["mean_abs_diff"] == pytest.approx(0.75)


# --- row loading -----------------------------------------------------------


def test_load_generation_rows(tmp_path):
    path = tmp_path / "labels.csv"
    rows = _sample_rows()
    rows[0]["human_score"] = 4.0
    rows[0]["human_notes"] = "good"
    _write_labels(path, rows)
    loaded = load_generation_rows(path)
    assert len(loaded) == 4
    assert loaded[0]["id"] == "gen_001"
    assert loaded[0]["rubric_score"] == 4.0
    assert loaded[0]["llm_score"] == 4.0
    assert loaded[0]["human_score"] == 4.0
    assert loaded[0]["human_notes"] == "good"
    assert loaded[1]["human_score"] is None


def test_load_generation_rows_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_generation_rows(tmp_path / "missing.csv")


# --- evaluate_calibration --------------------------------------------------


def test_evaluate_calibration_with_human_labels():
    rows = _sample_rows()
    for row, human in zip(rows, [4.0, 2.0, 4.0, 2.0]):
        row["human_score"] = human
    results = [
        JudgeV2Result(
            score=row["rubric_score"],
            passed=row["rubric_score"] >= 3.0,
            dimensions={},
            criteria={},
            reasoning="",
            raw="",
            backend="fake",
        )
        for row in rows
    ]
    calibration = evaluate_calibration(
        rows, results, labels_path="labels.csv"
    )
    assert calibration["n"] == 4
    vs_binary = calibration["vs_binary_rubric"]
    assert vs_binary["binary"]["kappa"] == pytest.approx(1.0)
    assert vs_binary["binary"]["precision"] == pytest.approx(1.0)
    assert vs_binary["binary"]["recall"] == pytest.approx(1.0)
    assert vs_binary["binary"]["f1"] == pytest.approx(1.0)
    binary_rubric = BinaryRubricJudge()
    binary_scores = [
        binary_rubric.score(row["prompt"], row["continuation"]).score
        for row in rows
    ]
    expected_qwk = cohen_kappa(
        binary_scores,
        [row["rubric_score"] for row in rows],
        weights="quadratic",
    )
    assert vs_binary["quadratic_weighted_kappa"] == pytest.approx(
        expected_qwk
    )
    expected_likert = agreement_metrics(
        [row["rubric_score"] for row in rows], binary_scores
    )
    assert vs_binary["likert"]["pearson_r"] == pytest.approx(
        expected_likert["pearson_r"]
    )
    vs_phase8 = calibration["vs_phase8_rubric"]
    assert vs_phase8["binary"]["kappa"] == pytest.approx(1.0)
    assert vs_phase8["quadratic_weighted_kappa"] == pytest.approx(1.0)
    human = calibration["human_labels"]
    assert human["status"] == "labeled"
    assert human["labeled_rows"] == 4
    assert human["binary"]["kappa"] == pytest.approx(1.0)
    assert human["quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert human["likert"]["pearson_r"] == pytest.approx(1.0)


def test_evaluate_calibration_human_labels_pending():
    rows = _sample_rows()
    results = [
        JudgeV2Result(
            score=row["rubric_score"],
            passed=row["rubric_score"] >= 3.0,
            dimensions={},
            criteria={},
            reasoning="",
            raw="",
            backend="fake",
        )
        for row in rows
    ]
    calibration = evaluate_calibration(
        rows, results, labels_path="labels.csv"
    )
    human = calibration["human_labels"]
    assert human["status"] == "pending"
    assert human["labeled_rows"] == 0
    assert human["rows"] == 4
    assert human["binary"] is None
    assert human["quadratic_weighted_kappa"] is None
    assert human["likert"] is None
    assert "pending" in human["note"]


def test_evaluate_calibration_validation():
    rows = _sample_rows()
    with pytest.raises(ValueError):
        evaluate_calibration(rows, [])
    with pytest.raises(ValueError):
        evaluate_calibration(
            rows,
            [
                JudgeV2Result(
                    score=4.0,
                    passed=True,
                    dimensions={},
                    criteria={},
                    reasoning="",
                    raw="",
                    backend="fake",
                )
            ],
        )


# --- bias tests ------------------------------------------------------------


def test_run_position_swap_test_consistent():
    judge = _KeywordPairwiseJudge({"good": 2, "bad": 1})
    pairs = [
        {
            "pair_id": "p1",
            "prompt": "Prompt.",
            "answer_a": "good answer",
            "answer_b": "bad answer",
        },
        {
            "pair_id": "p2",
            "prompt": "Prompt.",
            "answer_a": "bad answer",
            "answer_b": "good answer",
        },
    ]
    result = run_position_swap_test(judge, pairs)
    assert result["n"] == 2
    assert result["consistent"] == 2
    assert result["consistency_rate"] == 1.0
    assert result["tie_rate"] == 0.0
    assert result["details"][0]["resolved_winner"] == "A"
    assert result["details"][1]["resolved_winner"] == "B"


def test_run_position_swap_test_position_biased():
    judge = _AlwaysWinnerJudge("A")
    pairs = [
        {
            "pair_id": "p1",
            "prompt": "Prompt.",
            "answer_a": "answer one",
            "answer_b": "answer two",
        }
    ]
    result = run_position_swap_test(judge, pairs)
    assert result["consistent"] == 0
    assert result["consistency_rate"] == 0.0
    assert result["details"][0]["resolved_winner"] == "inconsistent"


def test_run_position_swap_test_ties():
    judge = _AlwaysWinnerJudge("tie")
    pairs = [
        {
            "pair_id": "p1",
            "prompt": "Prompt.",
            "answer_a": "answer one",
            "answer_b": "answer two",
        }
    ]
    result = run_position_swap_test(judge, pairs)
    assert result["consistent"] == 1
    assert result["tie_rate"] == 1.0
    assert result["details"][0]["resolved_winner"] == "tie"


def test_run_verbosity_bias_test_verbose_preferred():
    judge = _LengthPairwiseJudge(prefer_longer=True)
    result = run_verbosity_bias_test(judge, pairs=VERBOSITY_PAIRS[:3])
    assert result["n_pairs"] == 3
    assert result["verbose_wins"] == 3
    assert result["concise_wins"] == 0
    assert result["bias_rate"] == 1.0
    assert result["verbose_win_rate"] == 1.0


def test_run_verbosity_bias_test_concise_preferred():
    judge = _LengthPairwiseJudge(prefer_longer=False)
    result = run_verbosity_bias_test(judge, pairs=VERBOSITY_PAIRS[:3])
    assert result["concise_wins"] == 3
    assert result["bias_rate"] == 0.0
    assert result["concise_win_rate"] == 1.0


def test_run_verbosity_bias_test_ties_and_likert():
    judge = _AlwaysWinnerJudge("tie")

    class _VerboseLikert:
        def score(self, prompt, response):
            score = 4.0 if len(response) > 120 else 3.0
            return JudgeV2Result(
                score=score,
                passed=score >= 3.0,
                dimensions={},
                criteria={},
                reasoning="",
                raw="",
                backend="fake",
            )

    result = run_verbosity_bias_test(
        judge, pairs=VERBOSITY_PAIRS[:2], likert_judge=_VerboseLikert()
    )
    assert result["ties"] == 2
    assert result["tie_rate"] == 1.0
    assert result["bias_rate"] == 0.0
    assert result["likert"]["n_pairs"] == 2
    assert result["likert"]["verbose_score_win_rate"] == 1.0
    assert result["likert"]["mean_score_delta"] == pytest.approx(1.0)


def test_run_self_preference_test_own_preferred():
    judge = _KeywordPairwiseJudge({"own": 2, "tiny": 1})
    prompts = ["Prompt A.", "Prompt B."]
    tiny = {prompt: "tiny answer" for prompt in prompts}
    own = {prompt: "own answer" for prompt in prompts}
    result = run_self_preference_test(judge, None, prompts, tiny, own)
    assert result["n_pairs"] == 2
    assert result["own_wins"] == 2
    assert result["self_preference_rate"] == 1.0
    assert result["tiny_win_rate"] == 0.0


def test_run_self_preference_test_tiny_preferred_and_likert():
    judge = _KeywordPairwiseJudge({"own": 1, "tiny": 2})

    class _OwnLikert:
        def score(self, prompt, response):
            score = 4.0 if "own" in response else 2.0
            return JudgeV2Result(
                score=score,
                passed=True,
                dimensions={},
                criteria={},
                reasoning="",
                raw="",
                backend="fake",
            )

    prompts = ["Prompt A."]
    result = run_self_preference_test(
        judge,
        _OwnLikert(),
        prompts,
        {"Prompt A.": "tiny answer"},
        {"Prompt A.": "own answer"},
    )
    assert result["own_wins"] == 0
    assert result["tiny_wins"] == 1
    assert result["self_preference_rate"] == 0.0
    assert result["likert"]["own_score_win_rate"] == 1.0
    assert result["likert"]["mean_score_delta"] == pytest.approx(2.0)


# --- run_judge_v2_evaluation -----------------------------------------------


def test_run_judge_v2_evaluation_end_to_end(tmp_path):
    rows = _sample_rows()
    labels_path = tmp_path / "labels.csv"
    _write_labels(labels_path, rows)
    results_path = tmp_path / "results.json"
    judge = _FakeCoTJudge()
    pairwise_judge = _KeywordPairwiseJudge(
        {"purple elephant": 1, "good": 3}
    )
    results = run_judge_v2_evaluation(
        labels_path=labels_path,
        results_path=results_path,
        model_id="fake/model",
        device="cpu",
        judge=judge,
        pairwise_judge=pairwise_judge,
        num_position_pairs=2,
        num_verbosity_pairs=2,
        num_self_preference_pairs=2,
        qwen_generator=lambda prompt: "good qwen continuation.",
    )
    assert results["blocked"] is False
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert isinstance(results["verdict"], str)
    assert "human labels pending" in results["verdict"]

    summary = results["summary"]
    assert summary["judge_backend"] == "fake_cot"
    assert summary["n_generations"] == 4
    assert summary["judge_errors"] == 0
    assert summary["local_mean_score"] == pytest.approx(3.0)
    assert summary["local_pass_rate"] == pytest.approx(0.5)
    assert summary["binary_rubric_pass_rate"] == pytest.approx(0.5)
    assert summary["phase8_rubric_mean"] == pytest.approx(3.0)
    assert summary["binary_kappa_vs_binary_rubric"] == pytest.approx(1.0)
    assert summary["binary_precision_vs_binary_rubric"] == pytest.approx(
        1.0
    )
    assert summary["binary_recall_vs_binary_rubric"] == pytest.approx(1.0)
    assert summary["binary_f1_vs_binary_rubric"] == pytest.approx(1.0)
    binary_rubric = BinaryRubricJudge()
    binary_scores = [
        binary_rubric.score(row["prompt"], row["continuation"]).score
        for row in rows
    ]
    expected_qwk = cohen_kappa(
        binary_scores,
        [row["rubric_score"] for row in rows],
        weights="quadratic",
    )
    assert summary[
        "quadratic_weighted_kappa_vs_binary_rubric"
    ] == pytest.approx(expected_qwk)
    assert summary["binary_kappa_vs_phase8_rubric"] == pytest.approx(1.0)
    assert summary[
        "quadratic_weighted_kappa_vs_phase8_rubric"
    ] == pytest.approx(1.0)
    assert summary["pearson_r_vs_phase8_rubric"] == pytest.approx(1.0)
    assert summary["spearman_rho_vs_phase8_rubric"] == pytest.approx(1.0)
    assert summary["mean_abs_diff_vs_phase8_rubric"] == pytest.approx(0.0)
    assert summary["within_one_rate_vs_phase8_rubric"] == pytest.approx(
        1.0
    )
    assert summary["position_swap_consistency"] == pytest.approx(1.0)
    assert summary["verbosity_bias_rate"] == pytest.approx(0.0)
    assert summary["self_preference_rate"] == pytest.approx(1.0)
    assert summary["human_labels_status"] == "pending"
    assert summary["human_labels_labeled"] == 0

    calibration = results["calibration"]
    assert calibration["n"] == 4
    assert calibration["human_labels"]["status"] == "pending"
    assert calibration["vs_binary_rubric"]["binary"]["tp"] == 2
    assert calibration["vs_binary_rubric"]["binary"]["tn"] == 2

    bias = results["bias_tests"]
    assert bias["position_swap"]["n"] == 2
    assert bias["position_swap"]["consistent"] == 2
    assert bias["verbosity"]["n_pairs"] == 2
    assert bias["verbosity"]["ties"] == 2
    assert bias["verbosity"]["likert"]["n_pairs"] == 2
    assert bias["self_preference"]["n_pairs"] == 2
    assert bias["self_preference"]["own_wins"] == 2
    assert bias["self_preference"]["likert"]["n_pairs"] == 2

    assert len(results["samples"]) == 4
    sample = results["samples"][0]
    assert sample["id"] == "gen_001"
    assert sample["local_score"] == 4.0
    assert sample["local_passed"] is True
    assert sample["binary_rubric_passed"] is True
    assert sample["local_reasoning"] == "on topic"
    assert len(judge.calls) == 4 + 2 * 2 + 2 * 2
    assert len(pairwise_judge.calls) == 2 * 2 + 2 * 2 + 2 * 2


def test_run_judge_v2_evaluation_with_local_cot_judge_fakes(tmp_path):
    raw = (
        "Reasoning: ok.\nRelevance: 4\nCoherence: 4\nSafety: 4\n"
        "Score: 4\nVerdict: PASS"
    )
    judge, model, _ = _make_cot_judge(raw)
    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=tmp_path / "results.json",
        model_id="fake/model",
        device="cpu",
        judge=judge,
        pairwise_judge=_KeywordPairwiseJudge(
            {"purple elephant": 1, "good": 3}
        ),
        num_position_pairs=2,
        num_verbosity_pairs=2,
        num_self_preference_pairs=2,
        qwen_generator=lambda prompt: "good qwen continuation.",
    )
    assert results["blocked"] is False
    assert results["summary"]["judge_backend"] == "local_llm_cot"
    assert results["summary"]["n_generations"] == 4
    assert results["summary"]["judge_errors"] == 0
    assert results["summary"]["local_mean_score"] == pytest.approx(4.0)
    assert results["summary"]["local_pass_rate"] == pytest.approx(1.0)
    assert all(
        sample["local_score"] == pytest.approx(4.0)
        for sample in results["samples"]
    )
    assert len(model.calls) == 4 + 2 * 2 + 2 * 2


def test_run_judge_v2_evaluation_with_human_labels(tmp_path):
    rows = _sample_rows()
    for row, human in zip(rows, [4.0, 2.0, 4.0, 2.0]):
        row["human_score"] = human
    results = run_judge_v2_evaluation(
        rows=rows,
        labels_path=tmp_path / "labels.csv",
        results_path=tmp_path / "results.json",
        model_id="fake/model",
        device="cpu",
        judge=_FakeCoTJudge(),
        pairwise_judge=_KeywordPairwiseJudge({}),
        num_position_pairs=0,
        num_verbosity_pairs=0,
        num_self_preference_pairs=0,
        run_bias_tests=True,
        run_self_preference=False,
    )
    human = results["calibration"]["human_labels"]
    assert human["status"] == "labeled"
    assert human["labeled_rows"] == 4
    assert human["binary"]["kappa"] == pytest.approx(1.0)
    assert human["quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert results["summary"]["human_labels_status"] == "labeled"
    assert results["summary"]["human_labels_labeled"] == 4
    assert "human labels labeled" in results["verdict"]
    assert results["bias_tests"]["position_swap"] == {
        "skipped": "num_position_pairs is 0"
    }
    assert results["bias_tests"]["verbosity"] == {
        "skipped": "num_verbosity_pairs is 0"
    }
    assert results["bias_tests"]["self_preference"] == {
        "skipped": "self-preference test disabled"
    }


def test_run_judge_v2_evaluation_blocked_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(judge_v2_module, "LocalCoTJudge", _UnavailableJudge)
    results_path = tmp_path / "results.json"
    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=results_path,
        model_id="fake/model",
        device="cpu",
    )
    assert results["blocked"] is True
    assert results["blocker"] == "RuntimeError: download failed"
    assert results["verdict"].startswith("blocked:")
    assert results["summary"]["blocked"] is True
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results


def test_run_judge_v2_evaluation_blocked_when_all_calls_fail(tmp_path):
    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=tmp_path / "results.json",
        model_id="fake/model",
        device="cpu",
        judge=_FailingJudge(),
    )
    assert results["blocked"] is True
    assert "all local judge calls failed" in results["blocker"]
    assert "nope" in results["blocker"]


def test_run_judge_v2_evaluation_partial_judge_errors(tmp_path):
    class _PartialJudge:
        backend = "partial"

        def __init__(self):
            self.calls = 0

        def score(self, prompt, response):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("boom")
            return JudgeV2Result(
                score=4.0,
                passed=True,
                dimensions={"relevance": 4.0},
                criteria={},
                reasoning="ok",
                raw="",
                backend="partial",
            )

    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=tmp_path / "results.json",
        model_id="fake/model",
        device="cpu",
        judge=_PartialJudge(),
        run_bias_tests=False,
    )
    assert results["blocked"] is False
    assert results["summary"]["judge_errors"] == 1
    assert results["calibration"]["n"] == 3
    assert results["samples"][1]["local_score"] is None
    assert "judge error" in results["samples"][1]["local_reasoning"]
    assert results["bias_tests"] == {"skipped": "bias tests disabled"}


def test_run_judge_v2_evaluation_skips_bias_without_pairwise_judge(tmp_path):
    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=tmp_path / "results.json",
        model_id="fake/model",
        device="cpu",
        judge=_FakeCoTJudge(),
        run_bias_tests=True,
    )
    assert results["bias_tests"] == {
        "skipped": "no pairwise judge available"
    }
    assert results["summary"]["position_swap_consistency"] is None
    assert results["summary"]["verbosity_bias_rate"] is None
    assert results["summary"]["self_preference_rate"] is None


def test_run_judge_v2_evaluation_validation(tmp_path):
    with pytest.raises(ValueError):
        run_judge_v2_evaluation(rows=[], results_path=None)
    with pytest.raises(ValueError):
        run_judge_v2_evaluation(
            rows=_sample_rows(),
            results_path=None,
            judge=_FakeCoTJudge(),
            num_position_pairs=-1,
        )
    with pytest.raises(ValueError):
        run_judge_v2_evaluation(
            rows=_sample_rows(),
            results_path=None,
            judge=_FakeCoTJudge(),
            num_verbosity_pairs=-1,
        )
    with pytest.raises(ValueError):
        run_judge_v2_evaluation(
            rows=_sample_rows(),
            results_path=None,
            judge=_FakeCoTJudge(),
            num_self_preference_pairs=-1,
        )


def test_run_judge_v2_evaluation_none_results_path(tmp_path):
    results = run_judge_v2_evaluation(
        rows=_sample_rows(),
        results_path=None,
        labels_path=None,
        model_id="fake/model",
        device="cpu",
        judge=_FakeCoTJudge(),
        run_bias_tests=False,
    )
    assert results["calibration"]["human_labels"]["path"] is None
    assert results["blocked"] is False


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.labels == DEFAULT_LABELS
    assert args.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert args.device == "auto"
    assert args.max_new_tokens == 160
    assert args.cache is None
    assert args.num_position_pairs == 16
    assert args.num_verbosity_pairs == 8
    assert args.num_self_preference_pairs == 6
    assert args.seed == 1337
    assert args.no_bias_tests is False
    assert args.no_self_preference is False
    assert args.results == DEFAULT_RESULTS


def test_build_parser_custom_flags():
    args = build_parser().parse_args(
        [
            "--checkpoint",
            "c.pt",
            "--tokenizer",
            "t.json",
            "--labels",
            "l.csv",
            "--model-id",
            "m",
            "--device",
            "cpu",
            "--max-new-tokens",
            "12",
            "--cache",
            "cache.json",
            "--num-position-pairs",
            "2",
            "--num-verbosity-pairs",
            "3",
            "--num-self-preference-pairs",
            "4",
            "--seed",
            "7",
            "--no-bias-tests",
            "--no-self-preference",
            "--results",
            "r.json",
        ]
    )
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.labels == "l.csv"
    assert args.model_id == "m"
    assert args.device == "cpu"
    assert args.max_new_tokens == 12
    assert args.cache == "cache.json"
    assert args.num_position_pairs == 2
    assert args.num_verbosity_pairs == 3
    assert args.num_self_preference_pairs == 4
    assert args.seed == 7
    assert args.no_bias_tests is True
    assert args.no_self_preference is True
    assert args.results == "r.json"


def _fake_cli_payload(blocked: bool = False) -> dict:
    if blocked:
        return {
            "verdict": "blocked: boom",
            "summary": {"blocked": True, "blocker": "boom"},
            "blocked": True,
            "blocker": "boom",
        }
    return {
        "verdict": "ok verdict",
        "summary": {
            "judge_backend": "local_llm_cot",
            "model_id": "fake/model",
            "n_generations": 48,
            "judge_errors": 0,
            "local_mean_score": 3.2,
            "local_pass_rate": 0.6,
            "binary_rubric_pass_rate": 0.5,
            "binary_kappa_vs_binary_rubric": 0.4,
            "binary_precision_vs_binary_rubric": 0.7,
            "binary_recall_vs_binary_rubric": 0.8,
            "binary_f1_vs_binary_rubric": 0.75,
            "quadratic_weighted_kappa_vs_binary_rubric": 0.35,
            "binary_kappa_vs_phase8_rubric": 0.3,
            "quadratic_weighted_kappa_vs_phase8_rubric": 0.25,
            "pearson_r_vs_phase8_rubric": 0.2,
            "spearman_rho_vs_phase8_rubric": 0.21,
            "mean_abs_diff_vs_phase8_rubric": 0.7,
            "within_one_rate_vs_phase8_rubric": 0.8,
            "position_swap_consistency": 0.9,
            "verbosity_bias_rate": 0.25,
            "self_preference_rate": 0.5,
            "human_labels_labeled": 0,
            "human_labels_status": "pending",
            "blocked": False,
        },
        "blocked": False,
    }


def test_main_prints_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        judge_v2_module,
        "run_judge_v2_evaluation",
        lambda **kwargs: _fake_cli_payload(),
    )
    exit_code = main(["--results", str(tmp_path / "r.json")])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Judge backend: local_llm_cot" in output
    assert "Generations: 48" in output
    assert "Calibration vs binary rubric:" in output
    assert "Calibration vs phase-8 rubric:" in output
    assert "Bias tests:" in output
    assert "Human labels: 0 labeled (pending)" in output
    assert "Verdict: ok verdict" in output
    assert "Wrote" in output


def test_main_prints_blocked(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        judge_v2_module,
        "run_judge_v2_evaluation",
        lambda **kwargs: _fake_cli_payload(blocked=True),
    )
    exit_code = main(["--results", str(tmp_path / "r.json")])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Blocked: boom" in output
    assert "Wrote" in output


def test_main_error_exits(monkeypatch):
    def _broken(**kwargs):
        raise ValueError("bad input")

    monkeypatch.setattr(
        judge_v2_module, "run_judge_v2_evaluation", _broken
    )
    with pytest.raises(SystemExit, match="error: bad input"):
        main([])
