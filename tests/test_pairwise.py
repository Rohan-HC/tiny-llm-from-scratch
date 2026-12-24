"""Tests for the Phase 10 pairwise judge, Bradley-Terry/Elo, and ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiny_llm import pairwise as pairwise_module
from tiny_llm.pairwise import (
    DEFAULT_LABELS,
    DEFAULT_RESULTS,
    LocalPairwiseJudge,
    PairwiseResult,
    RubricPairwiseJudge,
    bootstrap_ratings,
    bradley_terry_mle,
    build_parser,
    build_pairwise_prompt,
    compare_many_with_swap,
    compare_with_swap,
    elo_ratings,
    generate_local_continuation,
    generate_local_continuations,
    main,
    parse_pairwise_output,
    position_swap_consistency,
    rank_systems,
    run_pairwise_experiment,
    share_loaded_model,
)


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


def _make_pairwise_judge(
    raw: str = "Reasoning: A is better.\nWinner: A",
    *,
    temperature: float = 0.0,
    cache_path=None,
    model_id: str = "fake/model",
):
    judge = LocalPairwiseJudge(
        model_id=model_id,
        device="cpu",
        max_new_tokens=32,
        temperature=temperature,
        cache_path=cache_path,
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


class _UnavailableJudge:
    backend = "local_llm_pairwise"

    def __init__(self, *args, **kwargs):
        self.last_error = "RuntimeError: download failed"

    def available(self):
        return False


def _fake_generator(prompt_list):
    return {
        "tiny_greedy": {
            prompt: "good story about a cat." for prompt in prompt_list
        },
        "tiny_sampled": {
            prompt: "okay story about a dog." for prompt in prompt_list
        },
        "qwen_plain": {
            prompt: "great story about a bird." for prompt in prompt_list
        },
        "qwen_instructed": {
            prompt: "best story about a fish." for prompt in prompt_list
        },
    }


# --- constants and result dataclass ----------------------------------------


def test_default_constants():
    assert DEFAULT_RESULTS == "reports/phase10_pairwise_results.json"
    assert DEFAULT_LABELS == "reports/phase8_judge_labels.csv"


def test_pairwise_result_roundtrip():
    result = PairwiseResult(
        winner="A",
        reasoning="A is better.",
        raw="Reasoning: A is better.\nWinner: A",
        prompt_tokens=10,
        completion_tokens=5,
        cached=True,
    )
    payload = result.to_dict()
    assert payload == {
        "winner": "A",
        "reasoning": "A is better.",
        "raw": "Reasoning: A is better.\nWinner: A",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cached": True,
        "error": None,
    }
    restored = PairwiseResult.from_dict(payload)
    assert restored == result


# --- prompt builder and parser ---------------------------------------------


def test_build_pairwise_prompt_reasoning_before_winner():
    prompt = build_pairwise_prompt(
        "Once upon a time.", "Answer one.", "Answer two."
    )
    assert "Once upon a time." in prompt
    assert "Answer one." in prompt
    assert "Answer two." in prompt
    assert "reasoning" in prompt.lower()
    assert "Winner:" in prompt
    assert prompt.lower().index("reasoning") < prompt.index("Winner:")
    assert "Winner: A" in prompt
    assert "Winner: B" in prompt
    assert "Winner: Tie" in prompt


@pytest.mark.parametrize(
    ("text", "expected_winner", "expected_reasoning"),
    [
        (
            "Reasoning: A is better.\nWinner: A",
            "A",
            "A is better.",
        ),
        (
            "Reasoning: B is better.\nWinner: B",
            "B",
            "B is better.",
        ),
        (
            "Reasoning: Same quality.\nWinner: Tie",
            "tie",
            "Same quality.",
        ),
        ("Winner: Equal", "tie", ""),
        ("Verdict: Neither", "tie", ""),
        ("Choice: A", "A", ""),
        ("Result: B", "B", ""),
        ("A", "A", ""),
        ("Tie", "tie", ""),
        (
            "The winner is B because it is coherent.",
            "B",
            "The winner is B because it is coherent.",
        ),
        (
            "Reasoning: Both are fine.\nWinner: Answer B",
            "B",
            "Both are fine.",
        ),
    ],
)
def test_parse_pairwise_output_variants(
    text, expected_winner, expected_reasoning
):
    winner, reasoning = parse_pairwise_output(text)
    assert winner == expected_winner
    assert reasoning == expected_reasoning


def test_parse_pairwise_output_json():
    winner, reasoning = parse_pairwise_output(
        '{"reasoning": "B wins", "winner": "B"}'
    )
    assert winner == "B"
    assert reasoning == "B wins"
    assert parse_pairwise_output('{"winner": "tie"}') == ("tie", "")
    assert parse_pairwise_output('{"verdict": "A"}') == ("A", "")
    assert parse_pairwise_output('{"choice": "equal"}') == ("tie", "")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "no winner here",
        "The answer is good.",
        '{"reasoning": "no winner"}',
        "Winner: C",
    ],
)
def test_parse_pairwise_output_rejects_missing_winner(text):
    with pytest.raises(ValueError):
        parse_pairwise_output(text)


# --- LocalPairwiseJudge ----------------------------------------------------


def test_local_pairwise_judge_is_lazy_and_validates():
    judge = LocalPairwiseJudge(model_id="fake/model", device="cpu")
    assert judge._model is None
    assert judge._tokenizer is None
    with pytest.raises(ValueError):
        LocalPairwiseJudge(max_new_tokens=0)
    with pytest.raises(ValueError):
        LocalPairwiseJudge(temperature=-0.1)


def test_local_pairwise_judge_compare():
    judge, model, tokenizer = _make_pairwise_judge()
    result = judge.compare("Prompt.", "Answer A.", "Answer B.")
    assert result.winner == "A"
    assert result.reasoning == "A is better."
    assert result.raw == "Reasoning: A is better.\nWinner: A"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 3
    assert judge.backend == "local_llm_pairwise"
    assert len(model.calls) == 1
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 32
    messages = tokenizer.chat_calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    content = messages[1]["content"]
    assert "Prompt." in content
    assert "Answer A." in content
    assert "Answer B." in content
    assert content.lower().index("reasoning") < content.index("Winner:")
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]


def test_local_pairwise_judge_sampling_temperature():
    judge, model, _ = _make_pairwise_judge(temperature=0.7)
    judge.compare("p", "a", "b")
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7


def test_local_pairwise_judge_parse_error_raises():
    judge, _, _ = _make_pairwise_judge("no winner here")
    with pytest.raises(ValueError):
        judge.compare("p", "a", "b")


def test_local_pairwise_judge_cache_roundtrip(tmp_path):
    cache_path = tmp_path / "cache.json"
    judge, model, _ = _make_pairwise_judge(cache_path=cache_path)
    first = judge.compare("prompt", "a", "b")
    assert len(model.calls) == 1
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 1
    entry = next(iter(payload.values()))
    assert entry["winner"] == "A"

    cached_judge = LocalPairwiseJudge(
        model_id="fake/model",
        device="cpu",
        max_new_tokens=32,
        cache_path=cache_path,
    )

    def _must_not_load():
        raise AssertionError("cache hit should not load the model")

    cached_judge._load = _must_not_load
    second = cached_judge.compare("prompt", "a", "b")
    assert second.winner == first.winner
    assert second.reasoning == first.reasoning
    assert second.cached is True


def test_local_pairwise_judge_cache_key_includes_order(tmp_path):
    cache_path = tmp_path / "cache.json"
    judge, model, _ = _make_pairwise_judge(cache_path=cache_path)
    judge.compare("prompt", "a", "b")
    judge.compare("prompt", "b", "a")
    assert len(model.calls) == 2
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 2


def test_local_pairwise_judge_available():
    judge = LocalPairwiseJudge(model_id="fake/model", device="cpu")

    def _fake_load():
        judge._tokenizer = _FakeTokenizer("ok")
        judge._model = _FakeModel()
        judge._device = torch.device("cpu")

    judge._load = _fake_load
    assert judge.available() is True

    failing = LocalPairwiseJudge(model_id="fake/model", device="cpu")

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


def _make_batch_pairwise_judge(
    raw: str = "Reasoning: A is better.\nWinner: A",
    *,
    batch_size: int = 2,
    cache_path=None,
):
    judge = LocalPairwiseJudge(
        model_id="fake/model",
        device="cpu",
        max_new_tokens=32,
        temperature=0.0,
        cache_path=cache_path,
        batch_size=batch_size,
    )
    tokenizer = _BatchTokenizer(raw)
    model = _BatchModel()
    judge._tokenizer = tokenizer
    judge._model = model
    judge._device = torch.device("cpu")
    return judge, model, tokenizer


def test_local_pairwise_judge_compare_batch_batched():
    judge, model, tokenizer = _make_batch_pairwise_judge(batch_size=2)
    results = judge.compare_batch(
        [("p1", "a1", "b1"), ("p2", "a2", "b2"), ("p3", "a3", "b3")]
    )
    assert len(results) == 3
    for result in results:
        assert result.winner == "A"
        assert result.reasoning == "A is better."
        assert result.error is None
    assert len(model.calls) == 2
    assert len(tokenizer.batch_calls) == 2
    assert tokenizer.batch_calls[0]["padding"] is True
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token == "<pad>"


def test_local_pairwise_judge_compare_batch_cache_and_errors(tmp_path):
    cache_path = tmp_path / "cache.json"
    judge, model, _ = _make_batch_pairwise_judge(
        batch_size=2, cache_path=cache_path
    )
    first = judge.compare_batch([("p1", "a1", "b1"), ("p2", "a2", "b2")])
    assert len(model.calls) == 1
    assert cache_path.exists()
    second = judge.compare_batch([("p1", "a1", "b1"), ("p2", "a2", "b2")])
    assert len(model.calls) == 1
    assert all(result.cached for result in second)
    assert [result.winner for result in second] == [
        result.winner for result in first
    ]

    bad_judge, _, _ = _make_batch_pairwise_judge(
        "no winner here", batch_size=2
    )
    bad_results = bad_judge.compare_batch(
        [("p1", "a1", "b1"), ("p2", "a2", "b2")]
    )
    assert len(bad_results) == 2
    for result in bad_results:
        assert result.winner == "tie"
        assert result.error is not None
        assert result.reasoning.startswith("parse error:")


def test_local_pairwise_judge_compare_batch_falls_back_to_sequential():
    judge, model, _ = _make_pairwise_judge()
    results = judge.compare_batch(
        [("p1", "a1", "b1"), ("p2", "a2", "b2")]
    )
    assert len(results) == 2
    assert all(result.winner == "A" for result in results)
    assert len(model.calls) == 2


def test_local_pairwise_judge_batch_size_validation():
    with pytest.raises(ValueError):
        LocalPairwiseJudge(batch_size=0)


def test_share_loaded_model():
    source, _, _ = _make_pairwise_judge()
    target = LocalPairwiseJudge(model_id="fake/model", device="cpu")
    assert share_loaded_model(target, source) is True
    assert target._model is source._model
    assert target._tokenizer is source._tokenizer
    assert target._device is source._device

    empty = LocalPairwiseJudge(model_id="fake/model", device="cpu")
    assert share_loaded_model(target, empty) is False


# --- RubricPairwiseJudge ---------------------------------------------------


def test_rubric_pairwise_judge_prefers_better_answer():
    judge = RubricPairwiseJudge()
    good = (
        "Ann and her mom went to the store and bought apples. "
        "They walked home together and felt happy."
    )
    bad = "The little"
    result = judge.compare(
        "One day, a girl named Ann went to the store with her mom.",
        good,
        bad,
    )
    assert result.winner == "A"
    assert "rubric scores" in result.reasoning
    reverse = judge.compare(
        "One day, a girl named Ann went to the store with her mom.",
        bad,
        good,
    )
    assert reverse.winner == "B"


def test_rubric_pairwise_judge_tie_and_validation():
    judge = RubricPairwiseJudge(margin=10.0)
    result = judge.compare("Prompt.", "Same answer.", "Same answer.")
    assert result.winner == "tie"
    with pytest.raises(ValueError):
        RubricPairwiseJudge(margin=-1.0)


# --- compare_with_swap and consistency -------------------------------------


def test_compare_with_swap_consistent():
    judge = _KeywordPairwiseJudge({"good": 2, "bad": 1})
    swap = compare_with_swap(
        judge, "Prompt.", "good answer", "bad answer"
    )
    assert swap["first_winner"] == "A"
    assert swap["second_winner"] == "B"
    assert swap["mapped_second_winner"] == "A"
    assert swap["consistent"] is True
    assert swap["resolved_winner"] == "A"
    assert swap["first"]["winner"] == "A"
    assert swap["second"]["winner"] == "B"


def test_compare_with_swap_inconsistent():
    judge = _AlwaysWinnerJudge("A")
    swap = compare_with_swap(
        judge, "Prompt.", "answer one", "answer two"
    )
    assert swap["first_winner"] == "A"
    assert swap["second_winner"] == "A"
    assert swap["mapped_second_winner"] == "B"
    assert swap["consistent"] is False
    assert swap["resolved_winner"] == "inconsistent"


def test_compare_with_swap_tie():
    judge = _AlwaysWinnerJudge("tie")
    swap = compare_with_swap(
        judge, "Prompt.", "answer one", "answer two"
    )
    assert swap["consistent"] is True
    assert swap["resolved_winner"] == "tie"


def test_compare_many_with_swap_batched():
    judge = _KeywordPairwiseJudge({"good": 2, "bad": 1})
    swaps = compare_many_with_swap(
        judge,
        [("Prompt.", "good answer", "bad answer"), ("Prompt.", "bad answer", "good answer")],
    )
    assert len(swaps) == 2
    assert swaps[0]["consistent"] is True
    assert swaps[0]["resolved_winner"] == "A"
    assert swaps[1]["consistent"] is True
    assert swaps[1]["resolved_winner"] == "B"
    assert compare_many_with_swap(judge, []) == []


def test_position_swap_consistency_aggregate():
    consistent = {
        "consistent": True,
        "resolved_winner": "A",
    }
    tie = {"consistent": True, "resolved_winner": "tie"}
    inconsistent = {
        "consistent": False,
        "resolved_winner": "inconsistent",
    }
    summary = position_swap_consistency(
        [consistent, tie, inconsistent, consistent]
    )
    assert summary == {
        "n": 4,
        "consistent": 3,
        "inconsistent": 1,
        "consistency_rate": 0.75,
        "tie_rate": 0.25,
    }
    assert position_swap_consistency([]) == {
        "n": 0,
        "consistent": 0,
        "inconsistent": 0,
        "consistency_rate": 0.0,
        "tie_rate": 0.0,
    }


# --- Bradley-Terry MLE -----------------------------------------------------


def test_bradley_terry_mle_two_systems_known_value():
    outcomes = [("A", "B", "a")] * 3 + [("A", "B", "b")]
    fit = bradley_terry_mle(outcomes, l2=0.0)
    expected = 0.5 * math.log(3.0)
    assert fit["ratings"]["A"] == pytest.approx(expected)
    assert fit["ratings"]["B"] == pytest.approx(-expected)
    assert fit["elo"]["A"] == pytest.approx(
        1000.0 + 200.0 * math.log10(3.0)
    )
    assert fit["elo"]["B"] == pytest.approx(
        1000.0 - 200.0 * math.log10(3.0)
    )
    expected_ll = 3.0 * math.log(0.75) + math.log(0.25)
    assert fit["log_likelihood"] == pytest.approx(expected_ll)
    assert fit["n_games"] == 4
    assert fit["n_ties"] == 0
    assert fit["converged"] is True
    assert fit["unrated"] == []
    assert fit["l2"] == 0.0
    regularized = bradley_terry_mle(outcomes)
    assert regularized["ratings"]["A"] == pytest.approx(
        expected, abs=0.01
    )
    assert regularized["l2"] == 0.01


def test_bradley_terry_mle_ties_half_and_ignore():
    outcomes = [
        ("A", "B", "tie"),
        ("A", "B", "tie"),
        ("A", "B", "a"),
        ("A", "B", "b"),
    ]
    half = bradley_terry_mle(outcomes, tie_policy="half")
    assert half["ratings"]["A"] == pytest.approx(0.0)
    assert half["ratings"]["B"] == pytest.approx(0.0)
    assert half["n_games"] == 4
    assert half["n_ties"] == 2
    ignored = bradley_terry_mle(outcomes, tie_policy="ignore")
    assert ignored["ratings"]["A"] == pytest.approx(0.0)
    assert ignored["ratings"]["B"] == pytest.approx(0.0)
    assert ignored["n_games"] == 2
    assert ignored["n_ties"] == 2


def test_bradley_terry_mle_three_systems_order():
    outcomes = [
        ("A", "B", "a"),
        ("A", "B", "a"),
        ("B", "C", "a"),
        ("B", "C", "a"),
        ("A", "C", "a"),
        ("A", "C", "a"),
    ]
    fit = bradley_terry_mle(outcomes)
    assert fit["ratings"]["A"] > fit["ratings"]["B"]
    assert fit["ratings"]["B"] > fit["ratings"]["C"]
    ranking = rank_systems(fit["ratings"])
    assert [row["system"] for row in ranking] == ["A", "B", "C"]
    assert sum(fit["ratings"].values()) == pytest.approx(0.0)


def test_bradley_terry_mle_zero_wins_and_unrated():
    fit = bradley_terry_mle([("A", "B", "a")] * 3)
    assert math.isfinite(fit["ratings"]["B"])
    assert fit["ratings"]["B"] < fit["ratings"]["A"]
    with_unrated = bradley_terry_mle(
        [("A", "B", "a")] * 2, systems=["A", "B", "C"]
    )
    assert with_unrated["unrated"] == ["C"]
    assert with_unrated["ratings"]["C"] == 0.0


def test_bradley_terry_mle_outcome_formats():
    outcomes = [
        {"system_a": "x", "system_b": "y", "winner": "x"},
        {"system_a": "x", "system_b": "y", "winner": "y"},
    ]
    fit = bradley_terry_mle(outcomes)
    assert fit["ratings"]["x"] == pytest.approx(0.0)
    assert fit["ratings"]["y"] == pytest.approx(0.0)
    tuple_fit = bradley_terry_mle([("x", "y", "tie")])
    assert tuple_fit["ratings"]["x"] == pytest.approx(0.0)
    assert tuple_fit["n_ties"] == 1


def test_bradley_terry_mle_validation():
    with pytest.raises(ValueError):
        bradley_terry_mle([])
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "A", "a")])
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "c")])
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], systems=["A"])
    with pytest.raises(ValueError):
        bradley_terry_mle(
            [("A", "B", "a")], systems=["A", "B", "A"]
        )
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], systems=["A", "C"])
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], tie_policy="bad")
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], max_iter=0)
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], tol=0.0)
    with pytest.raises(ValueError):
        bradley_terry_mle([("A", "B", "a")], l2=-0.1)
    with pytest.raises(ValueError):
        bradley_terry_mle(
            [("A", "B", "tie")], tie_policy="ignore"
        )
    with pytest.raises(ValueError):
        bradley_terry_mle([{"system_a": "A", "system_b": "B"}])


# --- Elo ratings -----------------------------------------------------------


def test_elo_ratings_single_game():
    fit = elo_ratings([("A", "B", "a")])
    assert fit["ratings"]["A"] == pytest.approx(1016.0)
    assert fit["ratings"]["B"] == pytest.approx(984.0)
    assert fit["n_games"] == 1
    assert fit["k"] == 32.0
    assert fit["initial"] == 1000.0
    assert fit["tie_score"] == 0.5


def test_elo_ratings_tie_and_upset():
    tie = elo_ratings([("A", "B", "tie")])
    assert tie["ratings"]["A"] == pytest.approx(1000.0)
    assert tie["ratings"]["B"] == pytest.approx(1000.0)
    upset = elo_ratings([("A", "B", "b")])
    assert upset["ratings"]["A"] == pytest.approx(984.0)
    assert upset["ratings"]["B"] == pytest.approx(1016.0)
    small_k = elo_ratings([("A", "B", "a")], k=16.0)
    assert small_k["ratings"]["A"] == pytest.approx(1008.0)
    assert small_k["ratings"]["B"] == pytest.approx(992.0)


def test_elo_ratings_validation():
    with pytest.raises(ValueError):
        elo_ratings([])
    with pytest.raises(ValueError):
        elo_ratings([("A", "B", "a")], k=0.0)
    with pytest.raises(ValueError):
        elo_ratings([("A", "B", "a")], tie_score=-0.1)
    with pytest.raises(ValueError):
        elo_ratings([("A", "B", "a")], tie_score=1.1)
    with pytest.raises(ValueError):
        elo_ratings([("A", "B", "a")], systems=["A", "C"])


# --- bootstrap ratings -----------------------------------------------------


def test_bootstrap_ratings_bt():
    outcomes = [("A", "B", "a")] * 6 + [("A", "B", "b")] * 2
    estimate = bradley_terry_mle(outcomes)
    boot = bootstrap_ratings(
        outcomes,
        method="bt",
        n_resamples=50,
        confidence=0.95,
        seed=1337,
    )
    assert boot["method"] == "bt"
    assert boot["estimate"] == estimate["ratings"]
    assert boot["n_resamples"] == 50
    assert boot["n_valid_resamples"] == 50
    assert boot["confidence"] == 0.95
    assert boot["seed"] == 1337
    for system in ("A", "B"):
        assert boot["ci_low"][system] <= boot["estimate"][system]
        assert boot["estimate"][system] <= boot["ci_high"][system]
        assert boot["elo_ci_low"][system] <= boot["elo_estimate"][system]
        assert boot["elo_estimate"][system] <= boot["elo_ci_high"][system]
    assert boot["elo_estimate"]["A"] == pytest.approx(
        estimate["elo"]["A"]
    )


def test_bootstrap_ratings_elo_and_determinism():
    outcomes = [("A", "B", "a")] * 4 + [("A", "B", "b")] * 2
    first = bootstrap_ratings(
        outcomes, method="elo", n_resamples=30, seed=7
    )
    second = bootstrap_ratings(
        outcomes, method="elo", n_resamples=30, seed=7
    )
    assert first == second
    assert first["method"] == "elo"
    assert first["estimate"] == elo_ratings(outcomes)["ratings"]
    assert "elo_estimate" not in first
    for system in ("A", "B"):
        assert first["ci_low"][system] <= first["estimate"][system]
        assert first["estimate"][system] <= first["ci_high"][system]


def test_bootstrap_ratings_skips_incomplete_resamples():
    outcomes = [
        ("A", "B", "a"),
        ("B", "C", "b"),
        ("A", "C", "a"),
    ]
    boot = bootstrap_ratings(
        outcomes, method="bt", n_resamples=40, seed=1337
    )
    assert boot["n_valid_resamples"] <= 40
    assert boot["n_valid_resamples"] >= 1
    for system in ("A", "B", "C"):
        assert boot["ci_low"][system] is not None
        assert boot["ci_high"][system] is not None


def test_bootstrap_ratings_validation():
    outcomes = [("A", "B", "a")]
    with pytest.raises(ValueError):
        bootstrap_ratings(outcomes, method="bad")
    with pytest.raises(ValueError):
        bootstrap_ratings(outcomes, n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ratings(outcomes, confidence=0.0)
    with pytest.raises(ValueError):
        bootstrap_ratings(outcomes, confidence=1.0)
    with pytest.raises(ValueError):
        bootstrap_ratings([])


def test_rank_systems():
    ranking = rank_systems({"A": 0.5, "B": -0.5, "C": 0.0})
    assert ranking == [
        {"system": "A", "rating": 0.5},
        {"system": "C", "rating": 0.0},
        {"system": "B", "rating": -0.5},
    ]
    tied = rank_systems({"B": 0.0, "A": 0.0})
    assert [row["system"] for row in tied] == ["A", "B"]


# --- local continuation generation -----------------------------------------


def test_generate_local_continuation_plain_and_instructed():
    judge, model, tokenizer = _make_pairwise_judge()
    plain = generate_local_continuation(
        judge,
        "Once upon a time.",
        max_new_tokens=16,
        temperature=0.0,
    )
    assert plain == "Reasoning: A is better.\nWinner: A"
    assert tokenizer.encode_calls[0]["text"] == "Once upon a time."
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 16
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]

    instructed = generate_local_continuation(
        judge,
        "Once upon a time.",
        max_new_tokens=8,
        temperature=0.8,
        instruction="Continue the story.",
    )
    assert instructed == "Reasoning: A is better.\nWinner: A"
    assert len(tokenizer.chat_calls) == 1
    assert tokenizer.chat_calls[0]["messages"][0]["content"] == (
        "Continue the story.\n\nOnce upon a time."
    )
    assert tokenizer.encode_calls[1]["text"].startswith("CHAT:")
    kwargs = model.calls[1]["kwargs"]
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.8
    assert kwargs["top_p"] == 0.95


def test_generate_local_continuation_output_variants():
    judge, _, tokenizer = _make_pairwise_judge()

    class _StringModel:
        def generate(self, input_ids, **kwargs):
            return "  hello world  "

    judge._model = _StringModel()
    assert generate_local_continuation(judge, "p") == "hello world"

    class _ListModel:
        def generate(self, input_ids, **kwargs):
            return [5, 6]

    judge._model = _ListModel()
    assert generate_local_continuation(judge, "p") == tokenizer.raw
    assert tokenizer.decode_calls[-1]["ids"] == [5, 6]

    class _NestedListModel:
        def generate(self, input_ids, **kwargs):
            return [[1, 2, 3, 5, 6]]

    judge._model = _NestedListModel()
    generate_local_continuation(judge, "p")
    assert tokenizer.decode_calls[-1]["ids"] == [5, 6]

    class _NewOnlyModel:
        def generate(self, input_ids, **kwargs):
            return torch.tensor([[10, 11, 12]])

    judge._model = _NewOnlyModel()
    generate_local_continuation(judge, "p")
    assert tokenizer.decode_calls[-1]["ids"] == [10, 11, 12]


def test_generate_local_continuation_requires_loaded_model():
    judge = LocalPairwiseJudge(model_id="fake/model", device="cpu")
    with pytest.raises(RuntimeError):
        generate_local_continuation(judge, "prompt")


def test_generate_local_continuations_batched():
    judge, model, tokenizer = _make_batch_pairwise_judge()
    outputs = generate_local_continuations(
        judge,
        ["p1", "p2", "p3"],
        max_new_tokens=8,
        temperature=0.0,
        batch_size=2,
    )
    assert outputs == ["Reasoning: A is better.\nWinner: A"] * 3
    assert len(model.calls) == 2
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token == "<pad>"
    assert tokenizer.batch_calls[0]["padding"] is True


def test_generate_local_continuations_fallback_and_validation():
    judge, model, _ = _make_pairwise_judge()
    outputs = generate_local_continuations(
        judge, ["p1", "p2"], max_new_tokens=8, temperature=0.0
    )
    assert len(outputs) == 2
    assert len(model.calls) == 2
    assert generate_local_continuations(judge, []) == []
    with pytest.raises(ValueError):
        generate_local_continuations(judge, ["p1"], batch_size=0)
    with pytest.raises(RuntimeError):
        generate_local_continuations(
            LocalPairwiseJudge(model_id="fake/model", device="cpu"),
            ["p1"],
        )


# --- run_pairwise_experiment -----------------------------------------------


def test_run_pairwise_experiment_end_to_end(tmp_path):
    results_path = tmp_path / "pairwise.json"
    judge = _KeywordPairwiseJudge(
        {"best": 4, "great": 3, "good": 2, "okay": 1}
    )
    results = run_pairwise_experiment(
        results_path=results_path,
        model_id="fake/model",
        device="cpu",
        prompts=["Prompt A.", "Prompt B."],
        generator=_fake_generator,
        judge=judge,
        n_resamples=30,
        seed=1337,
    )
    assert results["blocked"] is False
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert isinstance(results["verdict"], str)
    summary = results["summary"]
    assert summary["n_systems"] == 4
    assert summary["n_prompts"] == 2
    assert summary["n_pairings"] == 12
    assert summary["n_judge_calls"] == 24
    assert summary["position_swap_consistency"] == pytest.approx(1.0)
    assert summary["bt_top_system"] == "qwen_instructed"
    assert summary["elo_top_system"] == "qwen_instructed"
    assert summary["blocked"] is False

    bt = results["bradley_terry"]
    assert bt["n_games"] == 12
    assert bt["n_ties"] == 0
    assert bt["converged"] is True
    ranking = [row["system"] for row in bt["ranking"]]
    assert ranking == [
        "qwen_instructed",
        "qwen_plain",
        "tiny_greedy",
        "tiny_sampled",
    ]
    assert bt["ratings"]["qwen_instructed"] > bt["ratings"]["qwen_plain"]
    assert bt["ratings"]["qwen_plain"] > bt["ratings"]["tiny_greedy"]
    assert bt["ratings"]["tiny_greedy"] > bt["ratings"]["tiny_sampled"]
    assert bt["bootstrap"]["n_resamples"] == 30
    assert bt["bootstrap"]["n_valid_resamples"] == 30
    for system in ranking:
        assert (
            bt["bootstrap"]["ci_low"][system]
            <= bt["ratings"][system]
            <= bt["bootstrap"]["ci_high"][system]
        )

    elo = results["elo"]
    assert elo["n_games"] == 12
    assert elo["ranking"][0]["system"] == "qwen_instructed"
    assert elo["bootstrap"]["n_resamples"] == 30

    assert results["position_swap"]["n"] == 12
    assert results["position_swap"]["consistent"] == 12
    assert results["position_swap"]["consistency_rate"] == 1.0
    assert len(results["outcomes"]) == 12
    assert all(outcome["consistent"] for outcome in results["outcomes"])
    assert len(results["samples"]) == 12
    assert results["samples"][0]["answer_a"]
    assert results["samples"][0]["answer_b"]
    assert results["rubric_baseline"]["ranking"]
    assert set(results["systems"]) == {
        "tiny_greedy",
        "tiny_sampled",
        "qwen_plain",
        "qwen_instructed",
    }
    assert results["local_pointwise"] == {
        "skipped": "no pointwise judge available"
    }
    assert summary["local_pointwise_top_system"] is None
    assert summary["local_pointwise_means"] is None
    assert len(judge.calls) == 24


class _FakePointwiseJudge:
    backend = "fake_pointwise"

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def score_batch(self, pairs):
        results = []
        for prompt, response in pairs:
            self.calls.append((prompt, response))
            if "best" in response:
                score = 4.0
            elif "great" in response:
                score = 3.0
            elif "good" in response:
                score = 2.0
            else:
                score = 1.0
            results.append(SimpleNamespace(score=score))
        return results


def test_run_pairwise_experiment_with_pointwise_judge(tmp_path):
    pointwise = _FakePointwiseJudge()
    results = run_pairwise_experiment(
        results_path=tmp_path / "pairwise.json",
        model_id="fake/model",
        device="cpu",
        prompts=["Prompt A.", "Prompt B."],
        generator=_fake_generator,
        judge=_KeywordPairwiseJudge(
            {"best": 4, "great": 3, "good": 2, "okay": 1}
        ),
        pointwise_judge=pointwise,
        n_resamples=10,
    )
    pointwise_payload = results["local_pointwise"]
    assert pointwise_payload["n"] == 8
    assert pointwise_payload["ranking"][0]["system"] == "qwen_instructed"
    assert pointwise_payload["scores"]["qwen_instructed"]["mean"] == 4.0
    assert pointwise_payload["scores"]["qwen_plain"]["mean"] == 3.0
    assert pointwise_payload["scores"]["tiny_greedy"]["mean"] == 2.0
    assert pointwise_payload["scores"]["tiny_sampled"]["mean"] == 1.0
    assert pointwise_payload["scores"]["qwen_instructed"]["n"] == 2
    assert results["summary"]["local_pointwise_top_system"] == (
        "qwen_instructed"
    )
    assert results["summary"]["local_pointwise_means"][
        "qwen_instructed"
    ] == 4.0
    assert len(pointwise.calls) == 8


def test_run_pairwise_experiment_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pairwise_module, "LocalPairwiseJudge", _UnavailableJudge
    )
    results_path = tmp_path / "pairwise.json"
    results = run_pairwise_experiment(
        results_path=results_path,
        model_id="fake/model",
        device="cpu",
        prompts=["Prompt A."],
        generator=_fake_generator,
    )
    assert results["blocked"] is True
    assert results["blocker"] == "RuntimeError: download failed"
    assert results["verdict"].startswith("blocked:")
    assert results["summary"]["blocked"] is True
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results


def test_run_pairwise_experiment_none_results_path():
    results = run_pairwise_experiment(
        results_path=None,
        model_id="fake/model",
        device="cpu",
        prompts=["Prompt A."],
        generator=_fake_generator,
        judge=_KeywordPairwiseJudge({"best": 4, "great": 3}),
        n_resamples=10,
    )
    assert results["blocked"] is False
    assert results["summary"]["n_pairings"] == 6


def test_run_pairwise_experiment_validation():
    with pytest.raises(ValueError):
        run_pairwise_experiment(
            results_path=None,
            prompts=["Prompt A."],
            num_prompts=0,
            generator=_fake_generator,
            judge=_KeywordPairwiseJudge({}),
        )
    with pytest.raises(ValueError):
        run_pairwise_experiment(
            results_path=None,
            prompts=[],
            generator=_fake_generator,
            judge=_KeywordPairwiseJudge({}),
        )


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.labels == DEFAULT_LABELS
    assert args.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert args.device == "auto"
    assert args.num_prompts == 4
    assert args.max_new_tokens == 48
    assert args.temperature == 0.8
    assert args.seed == 1337
    assert args.n_resamples == 500
    assert args.cache is None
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
            "--num-prompts",
            "2",
            "--max-new-tokens",
            "12",
            "--temperature",
            "0.5",
            "--seed",
            "7",
            "--n-resamples",
            "20",
            "--cache",
            "cache.json",
            "--results",
            "r.json",
        ]
    )
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.labels == "l.csv"
    assert args.model_id == "m"
    assert args.device == "cpu"
    assert args.num_prompts == 2
    assert args.max_new_tokens == 12
    assert args.temperature == 0.5
    assert args.seed == 7
    assert args.n_resamples == 20
    assert args.cache == "cache.json"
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
        "verdict": "BT ranks qwen first",
        "summary": {
            "n_systems": 4,
            "n_prompts": 4,
            "n_pairings": 24,
            "n_judge_calls": 48,
            "position_swap_consistency": 0.9,
            "bt_top_system": "qwen_instructed",
            "elo_top_system": "qwen_instructed",
            "blocked": False,
        },
        "bradley_terry": {
            "ranking": [
                {"system": "qwen_instructed", "rating": 1.2},
                {"system": "qwen_plain", "rating": 0.4},
                {"system": "tiny_greedy", "rating": -0.5},
                {"system": "tiny_sampled", "rating": -1.1},
            ],
            "elo": {
                "qwen_instructed": 1208.0,
                "qwen_plain": 1069.0,
                "tiny_greedy": 913.0,
                "tiny_sampled": 809.0,
            },
        },
        "elo": {
            "ranking": [
                {"system": "qwen_instructed", "rating": 1100.0},
                {"system": "qwen_plain", "rating": 1040.0},
                {"system": "tiny_greedy", "rating": 980.0},
                {"system": "tiny_sampled", "rating": 920.0},
            ]
        },
        "blocked": False,
    }


def test_main_prints_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        pairwise_module,
        "run_pairwise_experiment",
        lambda **kwargs: _fake_cli_payload(),
    )
    exit_code = main(["--results", str(tmp_path / "r.json")])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Systems: 4 | prompts: 4 | pairings: 24" in output
    assert "Position-swap consistency: 0.900" in output
    assert "Bradley-Terry ratings" in output
    assert "qwen_instructed: theta=1.200 elo=1208.0" in output
    assert "Elo ratings" in output
    assert "Verdict: BT ranks qwen first" in output
    assert "Wrote" in output


def test_main_prints_blocked(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        pairwise_module,
        "run_pairwise_experiment",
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
        pairwise_module, "run_pairwise_experiment", _broken
    )
    with pytest.raises(SystemExit, match="error: bad input"):
        main([])
