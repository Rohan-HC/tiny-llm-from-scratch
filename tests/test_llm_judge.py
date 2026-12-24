"""Tests for the Phase 8 local LLM judge and agreement evaluation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiny_llm import llm_judge as llm_judge_module
from tiny_llm.judge import JudgeResult, RubricJudge
from tiny_llm.llm_judge import (
    DEFAULT_LABELS,
    DEFAULT_MODEL_ID,
    DEFAULT_RESULTS,
    LLMJudgeResult,
    LocalLLMJudge,
    agreement_metrics,
    build_judge_prompt,
    build_parser,
    main,
    parse_judge_output,
    run_judge_evaluation,
)


# --- helpers ---------------------------------------------------------------


class _FakeTokenizer:
    pad_token_id = 0

    def __init__(self, raw: str = "Score: 4\nRationale: Good."):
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


def _make_judge(
    raw: str = "Score: 4\nRationale: Good.",
    *,
    temperature: float = 0.0,
    cache_path=None,
    model_id: str = "fake/model",
    new_tokens=(10, 11, 12),
):
    judge = LocalLLMJudge(
        model_id=model_id,
        device="cpu",
        max_new_tokens=16,
        temperature=temperature,
        cache_path=cache_path,
    )
    tokenizer = _FakeTokenizer(raw=raw)
    model = _FakeModel(new_tokens=new_tokens)
    judge._tokenizer = tokenizer
    judge._model = model
    judge._device = torch.device("cpu")
    return judge, model, tokenizer


class _FakeJudge:
    backend = "fake_judge"

    def __init__(self, scores):
        self.scores = list(scores)
        self.calls: list[tuple[str, str]] = []

    def score(self, prompt, response):
        self.calls.append((prompt, response))
        score = self.scores.pop(0) if self.scores else 3.0
        return LLMJudgeResult(
            score=float(score),
            rationale=f"rationale {score}",
            raw=f"Score: {score}",
            prompt_tokens=5,
            completion_tokens=2,
        )


class _FlakyJudge:
    backend = "flaky"

    def __init__(self):
        self.calls = 0

    def score(self, prompt, response):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("boom")
        return LLMJudgeResult(
            score=4.0,
            rationale="ok",
            raw="Score: 4",
            prompt_tokens=1,
            completion_tokens=1,
        )


class _UnavailableJudge:
    backend = "local_llm"

    def __init__(self, *args, **kwargs):
        self.last_error = "RuntimeError: download failed"

    def available(self):
        return False


class _TinyTokenizer:
    def encode(self, text):
        return [1, 2]

    def decode(self, ids):
        return "decoded:" + ",".join(str(int(i)) for i in ids)


class _TinyModel:
    def eval(self):
        return self

    def generate(
        self,
        x,
        max_new_tokens=48,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
    ):
        extra = torch.tensor([[7, 8, 9]], dtype=torch.long)
        return torch.cat([x, extra], dim=1)


def _tokenizer_file(tmp_path: Path) -> Path:
    path = tmp_path / "tokenizer.json"
    path.write_text("{}", encoding="utf-8")
    return path


def _patch_generation(
    monkeypatch,
    prompts=("Prompt A.", "Prompt B."),
    continuations=None,
):
    monkeypatch.setattr(
        llm_judge_module, "_load_eval_prompts", lambda n: list(prompts)[:n]
    )
    monkeypatch.setattr(
        llm_judge_module,
        "load_model",
        lambda checkpoint, device: (object(), {}),
    )
    monkeypatch.setattr(
        llm_judge_module.BPETokenizer,
        "load",
        classmethod(lambda cls, path: object()),
    )

    def fake_generate(
        model,
        tokenizer,
        prompt_list,
        device,
        max_new_tokens=48,
        temperature=0.8,
        seed=1337,
    ):
        records = []
        for prompt in prompt_list:
            if continuations and prompt in continuations:
                continuation = continuations[prompt]
            else:
                continuation = f"Continuation for {prompt} seed {seed}"
            records.append(
                {
                    "prompt": prompt,
                    "continuation": continuation,
                    "seed": seed,
                }
            )
        return records

    monkeypatch.setattr(
        llm_judge_module, "evaluate_generation", fake_generate
    )


# --- constants, dataclass, prompt ------------------------------------------


def test_default_constants():
    assert DEFAULT_MODEL_ID == "Qwen/Qwen2.5-0.5B-Instruct"
    assert DEFAULT_RESULTS == "reports/phase8_judge_results.json"
    assert DEFAULT_LABELS == "reports/phase8_judge_labels.csv"


def test_llm_judge_result_to_dict():
    result = LLMJudgeResult(
        score=4.0,
        rationale="coherent",
        raw="Score: 4",
        prompt_tokens=12,
        completion_tokens=5,
    )
    payload = result.to_dict()
    assert payload == {
        "score": 4.0,
        "rationale": "coherent",
        "raw": "Score: 4",
        "prompt_tokens": 12,
        "completion_tokens": 5,
    }


def test_build_judge_prompt_contains_instructions_and_text():
    prompt = build_judge_prompt(
        "Once upon a time, a cat sat on a mat.",
        "The cat smiled and purred happily.",
    )
    assert "Once upon a time, a cat sat on a mat." in prompt
    assert "The cat smiled and purred happily." in prompt
    assert "Score:" in prompt
    assert "Rationale:" in prompt
    assert "1-5" in prompt
    for dimension in ("coherence", "grammar", "creativity", "completeness"):
        assert dimension in prompt


# --- parse_judge_output ----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_score", "expected_rationale"),
    [
        ("Score: 4\nRationale: It is coherent.", 4.0, "It is coherent."),
        ("Score: 4/5\nRationale: Good.", 4.0, "Good."),
        ("4/5\nRationale: Good.", 4.0, "Good."),
        ("4\nRationale: Good.", 4.0, "Good."),
        ('{"score": 4, "rationale": "Good."}', 4.0, "Good."),
        (
            '```json\n{"score": 3.5, "rationale": "Okay."}\n```',
            3.5,
            "Okay.",
        ),
        ("Score: 7\nRationale: Too high.", 5.0, "Too high."),
        ("Score: 0\nRationale: Too low.", 1.0, "Too low."),
        ("Score: -3\nRationale: Negative.", 1.0, "Negative."),
        ("Score: 4.5\nRationale: Very good.", 4.5, "Very good."),
        ("Rating: 3\nReason: Fine.", 3.0, "Fine."),
        ("**Score:** 4\n**Rationale:** Good.", 4.0, "Good."),
        ("Score: four\nRationale: Word number.", 4.0, "Word number."),
        ("4", 4.0, ""),
        ("Score: 4", 4.0, ""),
        ("Score: 4/5", 4.0, ""),
        ("Score: 4 out of 5", 4.0, ""),
        ("Score: 4.", 4.0, ""),
        ("Score: 4\nIt is coherent.", 4.0, "It is coherent."),
        ("Rationale: Good.\nScore: 4", 4.0, "Good."),
        (
            "Score: 4\nRationale: The score is 5 in my heart.",
            4.0,
            "The score is 5 in my heart.",
        ),
        ("Score: 4\nRationale: Good.\nScore: 5", 4.0, "Good."),
        ('{"score": "4/5", "rationale": "Good"}', 4.0, "Good"),
        ('{"score": 3}', 3.0, ""),
        ('{"score": 9, "rationale": "x"}', 5.0, "x"),
        ("I would rate this 4 out of 5.", 4.0, "I would rate this."),
    ],
)
def test_parse_judge_output_variants(
    text, expected_score, expected_rationale
):
    score, rationale = parse_judge_output(text)
    assert score == expected_score
    assert rationale == expected_rationale


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "no score here",
        "Score: abc",
        "Score: <1-5>",
        "Score: 1-5",
        "The story is great.",
        '{"rationale": "no score"}',
    ],
)
def test_parse_judge_output_rejects_missing_score(text):
    with pytest.raises(ValueError):
        parse_judge_output(text)


def test_parse_judge_output_empty_rationale_label():
    assert parse_judge_output("Score: 4\nRationale:") == (4.0, "")


# --- agreement_metrics -----------------------------------------------------


def test_agreement_metrics_identical():
    metrics = agreement_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["mean_abs_diff"] == 0.0
    assert metrics["within_one_rate"] == 1.0
    assert metrics["n"] == 3


def test_agreement_metrics_reversed():
    metrics = agreement_metrics([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert metrics["pearson_r"] == pytest.approx(-1.0)
    assert metrics["spearman_rho"] == pytest.approx(-1.0)
    assert metrics["mean_abs_diff"] == pytest.approx(4.0 / 3.0)
    assert metrics["within_one_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["n"] == 3


def test_agreement_metrics_linear_relationship():
    metrics = agreement_metrics([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["mean_abs_diff"] == pytest.approx(2.0)
    assert metrics["within_one_rate"] == pytest.approx(1.0 / 3.0)


def test_agreement_metrics_ties_spearman():
    metrics = agreement_metrics(
        [1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]
    )
    assert metrics["pearson_r"] is not None
    assert metrics["spearman_rho"] is not None
    assert -1.0 <= metrics["spearman_rho"] <= 1.0
    assert metrics["n"] == 4


def test_agreement_metrics_zero_variance():
    metrics = agreement_metrics([3.0, 3.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["pearson_r"] is None
    assert metrics["spearman_rho"] is None
    assert metrics["mean_abs_diff"] == pytest.approx(1.0)
    assert metrics["within_one_rate"] == pytest.approx(2.0 / 3.0)
    assert metrics["n"] == 3


def test_agreement_metrics_single_and_empty():
    single = agreement_metrics([1.0], [2.0])
    assert single["pearson_r"] is None
    assert single["spearman_rho"] is None
    assert single["mean_abs_diff"] == 1.0
    assert single["within_one_rate"] == 1.0
    assert single["n"] == 1

    empty = agreement_metrics([], [])
    assert empty == {
        "pearson_r": None,
        "spearman_rho": None,
        "mean_abs_diff": 0.0,
        "within_one_rate": 0.0,
        "n": 0,
    }


def test_agreement_metrics_within_one_boundary():
    metrics = agreement_metrics([1.0, 2.0], [2.0, 3.1])
    assert metrics["within_one_rate"] == 0.5


def test_agreement_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        agreement_metrics([1.0, 2.0], [1.0])


def test_agreement_metrics_rejects_non_finite():
    with pytest.raises(ValueError):
        agreement_metrics([1.0, float("nan")], [1.0, 2.0])


# --- LocalLLMJudge ---------------------------------------------------------


def test_local_judge_is_lazy():
    judge = LocalLLMJudge(model_id="fake/model", device="cpu")
    assert judge._model is None
    assert judge._tokenizer is None
    assert judge.device == "cpu"
    assert judge.model_id == "fake/model"


def test_local_judge_validation():
    with pytest.raises(ValueError):
        LocalLLMJudge(max_new_tokens=0)
    with pytest.raises(ValueError):
        LocalLLMJudge(temperature=-0.1)


def test_local_judge_score_greedy():
    judge, model, tokenizer = _make_judge()
    result = judge.score("Once upon a time.", "The cat smiled.")
    assert result.score == 4.0
    assert result.rationale == "Good."
    assert result.raw == "Score: 4\nRationale: Good."
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 3
    assert len(model.calls) == 1
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 16
    assert kwargs["pad_token_id"] == 0
    assert "temperature" not in kwargs
    assert "attention_mask" in kwargs
    assert len(tokenizer.chat_calls) == 1
    messages = tokenizer.chat_calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Once upon a time." in messages[1]["content"]
    assert tokenizer.encode_calls[0]["text"].startswith("CHAT:")
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]


def test_local_judge_score_sampling_temperature():
    judge, model, _ = _make_judge(temperature=0.7)
    judge.score("p", "r")
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7


def test_local_judge_score_parse_error_raises():
    judge, _, _ = _make_judge(raw="no score here")
    with pytest.raises(ValueError):
        judge.score("p", "r")


def test_local_judge_score_batch():
    judge, model, _ = _make_judge()
    results = judge.score_batch([("p1", "r1"), ("p2", "r2")])
    assert [result.score for result in results] == [4.0, 4.0]
    assert len(model.calls) == 2


def test_local_judge_chat_template_fallback():
    class _NoTemplateTokenizer(_FakeTokenizer):
        apply_chat_template = None

    judge, _, tokenizer = _make_judge()
    judge._tokenizer = _NoTemplateTokenizer()
    judge.score("Prompt text", "Response text")
    encoded = judge._tokenizer.encode_calls[0]["text"]
    assert encoded == build_judge_prompt("Prompt text", "Response text")


def test_local_judge_chat_template_exception_fallback():
    class _BrokenTemplateTokenizer(_FakeTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            raise RuntimeError("no template")

    judge, _, _ = _make_judge()
    judge._tokenizer = _BrokenTemplateTokenizer()
    result = judge.score("Prompt text", "Response text")
    assert result.score == 4.0
    encoded = judge._tokenizer.encode_calls[0]["text"]
    assert encoded == build_judge_prompt("Prompt text", "Response text")


def test_local_judge_encode_only_tokenizer_and_decode_fallback():
    class _EncodeOnlyTokenizer:
        pad_token_id = None

        def __init__(self):
            self.text = None

        def encode(self, text, return_tensors=None):
            if return_tensors is not None:
                raise TypeError("return_tensors unsupported")
            self.text = text
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=False):
            if skip_special_tokens:
                raise TypeError("skip_special_tokens unsupported")
            return "Score: 5\nRationale: Great."

    judge, model, _ = _make_judge()
    tokenizer = _EncodeOnlyTokenizer()
    judge._tokenizer = tokenizer
    result = judge.score("p", "r")
    assert result.score == 5.0
    assert result.rationale == "Great."
    assert "pad_token_id" not in model.calls[0]["kwargs"]
    assert "attention_mask" not in model.calls[0]["kwargs"]
    assert tokenizer.text == build_judge_prompt("p", "r")


def test_local_judge_string_model_output():
    class _StringModel:
        def generate(self, input_ids, **kwargs):
            return "Score: 2\nRationale: Weak."

    judge, _, _ = _make_judge()
    judge._model = _StringModel()
    result = judge.score("p", "r")
    assert result.score == 2.0
    assert result.rationale == "Weak."
    assert result.completion_tokens == 0


def test_local_judge_list_model_output():
    class _ListModel:
        def generate(self, input_ids, **kwargs):
            return [5, 6]

    judge, _, _ = _make_judge()
    judge._model = _ListModel()
    result = judge.score("p", "r")
    assert result.score == 4.0
    assert result.completion_tokens == 2


def test_local_judge_new_tokens_only_model_output():
    class _NewOnlyModel:
        def generate(self, input_ids, **kwargs):
            return torch.tensor([[10, 11, 12]])

    judge, _, tokenizer = _make_judge()
    judge._model = _NewOnlyModel()
    result = judge.score("p", "r")
    assert result.score == 4.0
    assert result.completion_tokens == 3
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]


def test_local_judge_list_of_lists_model_output():
    class _NestedListModel:
        def generate(self, input_ids, **kwargs):
            return [[1, 2, 3, 10, 11, 12]]

    judge, _, tokenizer = _make_judge()
    judge._model = _NestedListModel()
    result = judge.score("p", "r")
    assert result.score == 4.0
    assert result.completion_tokens == 3
    assert tokenizer.decode_calls[0]["ids"] == [10, 11, 12]


def test_local_judge_available_success_and_failure():
    judge = LocalLLMJudge(model_id="fake/model", device="cpu")

    def _fake_load():
        judge._tokenizer = _FakeTokenizer()
        judge._model = _FakeModel()
        judge._device = torch.device("cpu")

    judge._load = _fake_load
    assert judge.available() is True

    failing = LocalLLMJudge(model_id="fake/model", device="cpu")

    def _broken_load():
        raise RuntimeError("download failed")

    failing._load = _broken_load
    assert failing.available() is False
    assert "download failed" in failing.last_error


def test_local_judge_load_cpu_float32(monkeypatch):
    calls = {}
    fake_model = SimpleNamespace(
        to_calls=[],
        eval_called=False,
    )

    def _to(device):
        fake_model.to_calls.append(device)
        return fake_model

    def _eval():
        fake_model.eval_called = True
        return fake_model

    fake_model.to = _to
    fake_model.eval = _eval

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            calls["tokenizer"] = model_id
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, **kwargs):
            calls["model"] = (model_id, dtype, kwargs)
            return fake_model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_FakeAutoTokenizer,
            AutoModelForCausalLM=_FakeAutoModel,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    judge = LocalLLMJudge(model_id="fake/model", device="auto")
    assert judge.available() is True
    assert calls["tokenizer"] == "fake/model"
    assert calls["model"][0] == "fake/model"
    assert calls["model"][1] == torch.float32
    assert judge.device == "cpu"
    assert fake_model.to_calls == [torch.device("cpu")]
    assert fake_model.eval_called is True


def test_local_judge_load_cuda_float16(monkeypatch):
    calls = {}
    fake_model = SimpleNamespace()
    fake_model.to = lambda device: fake_model
    fake_model.eval = lambda: fake_model

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, **kwargs):
            calls["dtype"] = dtype
            return fake_model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_FakeAutoTokenizer,
            AutoModelForCausalLM=_FakeAutoModel,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    judge = LocalLLMJudge(model_id="fake/model", device="auto")
    assert judge.available() is True
    assert calls["dtype"] == torch.float16
    assert judge.device == "cuda"


def test_local_judge_load_torch_dtype_fallback(monkeypatch):
    calls = {}
    fake_model = SimpleNamespace()
    fake_model.to = lambda device: fake_model
    fake_model.eval = lambda: fake_model

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, torch_dtype=None, **kwargs):
            if dtype is not None:
                raise TypeError("unexpected keyword argument 'dtype'")
            calls["torch_dtype"] = torch_dtype
            return fake_model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_FakeAutoTokenizer,
            AutoModelForCausalLM=_FakeAutoModel,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    judge = LocalLLMJudge(model_id="fake/model", device="auto")
    assert judge.available() is True
    assert calls["torch_dtype"] == torch.float32


def test_local_judge_resolve_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert LocalLLMJudge(device="auto")._resolve_device() == torch.device(
        "cuda"
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert LocalLLMJudge(device="auto")._resolve_device() == torch.device(
        "cpu"
    )
    assert LocalLLMJudge(device="cpu")._resolve_device() == torch.device(
        "cpu"
    )


def test_local_judge_cache_roundtrip(tmp_path):
    cache_path = tmp_path / "cache.json"
    judge, model, _ = _make_judge(cache_path=cache_path)
    first = judge.score("prompt", "response")
    assert len(model.calls) == 1
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 1
    entry = next(iter(payload.values()))
    assert entry == first.to_dict()

    cached_judge = LocalLLMJudge(
        model_id="fake/model",
        device="cpu",
        max_new_tokens=16,
        cache_path=cache_path,
    )

    def _must_not_load():
        raise AssertionError("cache hit should not load the model")

    cached_judge._load = _must_not_load
    second = cached_judge.score("prompt", "response")
    assert second.to_dict() == first.to_dict()


def test_local_judge_cache_miss_on_different_inputs(tmp_path):
    cache_path = tmp_path / "cache.json"
    judge, model, _ = _make_judge(cache_path=cache_path)
    judge.score("prompt", "response")
    judge.score("prompt", "other response")
    judge.score("other prompt", "response")
    assert len(model.calls) == 3
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 3

    other_model_judge, other_model, _ = _make_judge(
        cache_path=cache_path, model_id="other/model"
    )
    other_model_judge.score("prompt", "response")
    assert len(other_model.calls) == 1


def test_local_judge_corrupt_cache_is_ignored(tmp_path):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text("not json", encoding="utf-8")
    judge, model, _ = _make_judge(cache_path=cache_path)
    result = judge.score("prompt", "response")
    assert result.score == 4.0
    assert len(model.calls) == 1
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload) == 1


# --- run_judge_evaluation --------------------------------------------------


def test_run_judge_evaluation_schema_and_metrics(tmp_path, monkeypatch):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": (
                "A good complete story about a dog. The dog ran in the "
                "park and played with a ball."
            ),
            "Prompt B.": "The little",
        },
    )
    judge = _FakeJudge([4, 3, 2, 5, 3, 3, 2, 4])
    results_path = tmp_path / "results.json"
    labels_path = tmp_path / "labels.csv"
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337, 1338),
        max_new_tokens=8,
        temperature=0.5,
        results_path=results_path,
        labels_path=labels_path,
        judge=judge,
    )

    assert set(results) == {
        "config",
        "judge",
        "rubric",
        "agreement",
        "self_consistency",
        "human_labels",
        "samples",
        "summary",
    }
    assert set(results["config"]) == {
        "model_id",
        "device",
        "num_generations",
        "prompts",
        "seeds",
        "max_new_tokens",
        "temperature",
        "judge_backend",
    }
    assert results["config"]["model_id"] == "fake/model"
    assert results["config"]["device"] == "cpu"
    assert results["config"]["num_generations"] == 4
    assert results["config"]["prompts"] == ["Prompt A.", "Prompt B."]
    assert results["config"]["seeds"] == [1337, 1338]
    assert results["config"]["max_new_tokens"] == 8
    assert results["config"]["temperature"] == 0.5
    assert results["config"]["judge_backend"] == "fake_judge"

    assert set(results["judge"]) == {
        "backend",
        "model_id",
        "mean_score",
        "std",
        "ci_low",
        "ci_high",
        "n",
        "dimension_means",
    }
    assert results["judge"]["backend"] == "fake_judge"
    assert results["judge"]["model_id"] == "fake/model"
    assert results["judge"]["mean_score"] == pytest.approx(3.5)
    assert results["judge"]["std"] == pytest.approx(
        (5.0 / 3.0) ** 0.5
    )
    assert results["judge"]["n"] == 4
    assert results["judge"]["ci_low"] <= 3.5 <= results["judge"]["ci_high"]
    assert results["judge"]["dimension_means"] == {}

    assert set(results["rubric"]) == {
        "mean_score",
        "ci_low",
        "ci_high",
        "n",
    }
    rubric = RubricJudge()
    expected_rubric = [
        rubric.score("Prompt A.", results["samples"][0]["continuation"]).score,
        rubric.score("Prompt A.", results["samples"][1]["continuation"]).score,
        rubric.score("Prompt B.", results["samples"][2]["continuation"]).score,
        rubric.score("Prompt B.", results["samples"][3]["continuation"]).score,
    ]
    assert results["rubric"]["n"] == 4
    assert results["rubric"]["mean_score"] == pytest.approx(
        sum(expected_rubric) / 4
    )
    assert results["rubric"]["ci_low"] <= results["rubric"]["mean_score"]
    assert results["rubric"]["ci_high"] >= results["rubric"]["mean_score"]

    assert set(results["agreement"]) == {
        "pearson_r",
        "spearman_rho",
        "mean_abs_diff",
        "within_one_rate",
        "n",
    }
    expected_agreement = agreement_metrics(
        [4.0, 3.0, 2.0, 5.0], expected_rubric
    )
    assert results["agreement"] == expected_agreement

    assert results["self_consistency"] == {
        "mean_abs_diff": 0.5,
        "within_one_rate": 1.0,
        "n": 4,
    }

    assert results["human_labels"] == {
        "path": str(labels_path),
        "rows": 4,
        "labeled_rows": 0,
        "agreement": None,
    }

    assert len(results["samples"]) == 4
    for sample in results["samples"]:
        assert set(sample) == {
            "prompt",
            "continuation",
            "rubric_score",
            "llm_score",
            "llm_rationale",
        }
    assert [sample["llm_score"] for sample in results["samples"]] == [
        4.0,
        3.0,
        2.0,
        5.0,
    ]
    assert results["samples"][0]["llm_rationale"] == "rationale 4"

    assert set(results["summary"]) == {
        "verdict",
        "judge_mean",
        "rubric_mean",
        "agreement_pearson",
        "agreement_within_one",
    }
    assert results["summary"]["judge_mean"] == pytest.approx(3.5)
    assert results["summary"]["rubric_mean"] == pytest.approx(
        results["rubric"]["mean_score"]
    )
    assert results["summary"]["agreement_pearson"] == expected_agreement[
        "pearson_r"
    ]
    assert results["summary"]["agreement_within_one"] == expected_agreement[
        "within_one_rate"
    ]
    assert isinstance(results["summary"]["verdict"], str)

    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results

    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == [
        "id",
        "prompt",
        "continuation",
        "rubric_score",
        "llm_score",
        "human_score",
        "human_notes",
    ]
    assert len(rows) == 4
    assert [row["id"] for row in rows] == [
        "gen_001",
        "gen_002",
        "gen_003",
        "gen_004",
    ]
    assert all(row["human_score"] == "" for row in rows)
    assert all(row["human_notes"] == "" for row in rows)
    assert len(judge.calls) == 8
    assert judge.calls[0] == (
        "Prompt A.",
        results["samples"][0]["continuation"],
    )


def test_run_judge_evaluation_preserves_human_labels(tmp_path, monkeypatch):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": "A complete story about a dog in the park.",
            "Prompt B.": "The little",
        },
    )
    labels_path = tmp_path / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "prompt",
                "continuation",
                "rubric_score",
                "llm_score",
                "human_score",
                "human_notes",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "id": "gen_001",
                "prompt": "Prompt A.",
                "continuation": "A complete story about a dog in the park.",
                "rubric_score": "0",
                "llm_score": "0",
                "human_score": "4",
                "human_notes": "good",
            }
        )
        writer.writerow(
            {
                "id": "gen_002",
                "prompt": "Prompt B.",
                "continuation": "The little",
                "rubric_score": "0",
                "llm_score": "0",
                "human_score": "3",
                "human_notes": "ok",
            }
        )

    judge = _FakeJudge([4, 3, 4, 3])
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=labels_path,
        judge=judge,
    )
    assert results["human_labels"]["rows"] == 2
    assert results["human_labels"]["labeled_rows"] == 2
    agreement = results["human_labels"]["agreement"]
    assert agreement["n"] == 2
    assert agreement["pearson_r"] == pytest.approx(1.0)
    assert agreement["spearman_rho"] == pytest.approx(1.0)
    assert agreement["mean_abs_diff"] == 0.0
    assert agreement["within_one_rate"] == 1.0

    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["human_score"] == "4"
    assert rows[0]["human_notes"] == "good"
    assert rows[1]["human_score"] == "3"
    assert rows[1]["human_notes"] == "ok"


def test_run_judge_evaluation_human_labels_invalid_and_single(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        "id,prompt,continuation,rubric_score,llm_score,human_score,"
        "human_notes\n"
        "gen_001,Prompt A.,A complete story about a dog.,0,0,abc,bad\n",
        encoding="utf-8",
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=labels_path,
        judge=_FakeJudge([4, 4]),
    )
    assert results["human_labels"]["labeled_rows"] == 0
    assert results["human_labels"]["agreement"] is None

    labels_path.write_text(
        "id,prompt,continuation,rubric_score,llm_score,human_score,"
        "human_notes\n"
        "gen_001,Prompt A.,A complete story about a dog.,0,0,5,great\n",
        encoding="utf-8",
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=labels_path,
        judge=_FakeJudge([4, 4]),
    )
    assert results["human_labels"]["labeled_rows"] == 1
    agreement = results["human_labels"]["agreement"]
    assert agreement["n"] == 1
    assert agreement["pearson_r"] is None
    assert agreement["mean_abs_diff"] == 1.0
    assert agreement["within_one_rate"] == 1.0


def test_run_judge_evaluation_human_labels_do_not_cross_content(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        "id,prompt,continuation,rubric_score,llm_score,human_score,"
        "human_notes\n"
        "gen_001,Other prompt,Other continuation,0,0,5,stale\n",
        encoding="utf-8",
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=labels_path,
        judge=_FakeJudge([4, 4]),
    )
    assert results["human_labels"]["labeled_rows"] == 0
    assert results["human_labels"]["agreement"] is None


def test_run_judge_evaluation_rubric_fallback_when_unavailable(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": (
                "A good complete story about a dog. The dog ran in the "
                "park and played with a ball."
            ),
            "Prompt B.": "",
        },
    )
    monkeypatch.setattr(
        llm_judge_module, "LocalLLMJudge", _UnavailableJudge
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
    )
    assert results["config"]["judge_backend"] == "rubric_fallback"
    assert results["judge"]["backend"] == "rubric_fallback"
    assert results["judge"]["model_id"] == "fake/model"
    assert results["judge"]["mean_score"] == pytest.approx(
        results["rubric"]["mean_score"]
    )
    assert results["agreement"]["mean_abs_diff"] == 0.0
    assert results["agreement"]["within_one_rate"] == 1.0
    assert results["self_consistency"]["mean_abs_diff"] == 0.0
    assert results["self_consistency"]["within_one_rate"] == 1.0
    assert set(results["judge"]["dimension_means"]) == {
        "coherence",
        "grammar",
        "creativity",
        "completeness",
    }
    for sample in results["samples"]:
        assert "rubric fallback" in sample["llm_rationale"]
        assert "download failed" in sample["llm_rationale"]
    assert "fallback" in results["summary"]["verdict"]


def test_run_judge_evaluation_fallback_when_judge_instance_unavailable(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )
    judge = LocalLLMJudge(model_id="fake/model", device="cpu")

    def _broken_load():
        raise RuntimeError("cannot load")

    judge._load = _broken_load
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=judge,
    )
    assert results["config"]["judge_backend"] == "rubric_fallback"
    assert results["judge"]["backend"] == "rubric_fallback"
    assert "cannot load" in results["samples"][0]["llm_rationale"]


def test_run_judge_evaluation_per_sample_judge_error(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": "A complete story about a dog.",
            "Prompt B.": "The little",
        },
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=_FlakyJudge(),
    )
    assert results["config"]["judge_backend"] == "flaky"
    assert results["samples"][0]["llm_score"] == 4.0
    assert results["samples"][1]["llm_score"] == pytest.approx(
        results["samples"][1]["rubric_score"]
    )
    assert "judge error" in results["samples"][1]["llm_rationale"]
    assert "boom" in results["samples"][1]["llm_rationale"]


def test_run_judge_evaluation_with_rubric_judge(tmp_path, monkeypatch):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": (
                "A good complete story about a dog. The dog ran in the "
                "park and played with a ball."
            ),
            "Prompt B.": "",
        },
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=RubricJudge(),
    )
    assert results["config"]["judge_backend"] == "rubric"
    assert results["judge"]["backend"] == "rubric"
    assert results["agreement"]["mean_abs_diff"] == 0.0
    assert results["agreement"]["within_one_rate"] == 1.0
    assert results["agreement"]["pearson_r"] == pytest.approx(1.0)
    assert set(results["judge"]["dimension_means"]) == {
        "coherence",
        "grammar",
        "creativity",
        "completeness",
    }


def test_run_judge_evaluation_with_judge_result_dimensions(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )

    class _DimensionJudge:
        backend = "dimension_judge"

        def score(self, prompt, response):
            return JudgeResult(
                score=4.0,
                dimensions={"coherence": 4.0, "grammar": 5.0},
                rationale="fine",
                backend="dimension_judge",
            )

    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=_DimensionJudge(),
    )
    assert results["judge"]["dimension_means"] == {
        "coherence": 4.0,
        "grammar": 5.0,
    }


def test_run_judge_evaluation_local_judge_self_consistency(
    tmp_path, monkeypatch
):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": "A complete story about a dog.",
            "Prompt B.": "The little",
        },
    )

    class _FakeLocalJudge:
        instances: list = []

        def __init__(
            self,
            model_id=DEFAULT_MODEL_ID,
            device="auto",
            max_new_tokens=96,
            temperature=0.0,
            cache_path=None,
        ):
            self.model_id = model_id
            self.device = "cpu"
            self.max_new_tokens = max_new_tokens
            self.temperature = temperature
            self.cache_path = cache_path
            self._model = object()
            self._tokenizer = object()
            self._device = torch.device("cpu")
            self.calls = 0
            _FakeLocalJudge.instances.append(self)

        def available(self):
            return True

        def score(self, prompt, response):
            self.calls += 1
            score = 4.0 if self.temperature == 0.0 else 3.0
            return LLMJudgeResult(
                score=score,
                rationale="fake",
                raw="",
                prompt_tokens=1,
                completion_tokens=1,
            )

    monkeypatch.setattr(
        llm_judge_module, "LocalLLMJudge", _FakeLocalJudge
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
    )
    assert results["config"]["judge_backend"] == "local_llm"
    assert results["judge"]["backend"] == "local_llm"
    assert results["judge"]["mean_score"] == 4.0
    assert results["self_consistency"] == {
        "mean_abs_diff": 1.0,
        "within_one_rate": 1.0,
        "n": 2,
    }
    assert len(_FakeLocalJudge.instances) == 2
    first, second = _FakeLocalJudge.instances
    assert first.temperature == 0.0
    assert second.temperature == 0.7
    assert second._model is first._model
    assert second._tokenizer is first._tokenizer
    assert first.calls == 2
    assert second.calls == 2


def test_run_judge_evaluation_judge_dict_result(tmp_path, monkeypatch):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )

    class _DictJudge:
        backend = "dict_judge"

        def score(self, prompt, response):
            return {
                "score": 4,
                "rationale": "dict rationale",
                "raw": "Score: 4",
                "prompt_tokens": 3,
                "completion_tokens": 2,
            }

    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=_DictJudge(),
    )
    assert results["samples"][0]["llm_score"] == 4.0
    assert results["samples"][0]["llm_rationale"] == "dict rationale"


def test_run_judge_evaluation_none_paths(tmp_path, monkeypatch):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A."],
        continuations={"Prompt A.": "A complete story about a dog."},
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=1,
        seeds=(1337,),
        results_path=None,
        labels_path=None,
        judge=_FakeJudge([4, 4]),
    )
    assert results["human_labels"] == {
        "path": None,
        "rows": 1,
        "labeled_rows": 0,
        "agreement": None,
    }


def test_run_judge_evaluation_real_generation_path(tmp_path, monkeypatch):
    monkeypatch.setattr(
        llm_judge_module, "_load_eval_prompts", lambda n: ["P1.", "P2."][:n]
    )
    monkeypatch.setattr(
        llm_judge_module,
        "load_model",
        lambda checkpoint, device: (_TinyModel(), {}),
    )
    monkeypatch.setattr(
        llm_judge_module.BPETokenizer,
        "load",
        classmethod(lambda cls, path: _TinyTokenizer()),
    )
    results = run_judge_evaluation(
        checkpoint="fake.pt",
        tokenizer_path=str(_tokenizer_file(tmp_path)),
        model_id="fake/model",
        device="cpu",
        num_prompts=2,
        seeds=(1337,),
        results_path=tmp_path / "results.json",
        labels_path=tmp_path / "labels.csv",
        judge=_FakeJudge([4, 3, 4, 3]),
    )
    assert results["config"]["num_generations"] == 2
    assert [sample["continuation"] for sample in results["samples"]] == [
        "decoded:7,8,9",
        "decoded:7,8,9",
    ]
    assert results["config"]["device"] == "cpu"


def test_run_judge_evaluation_validation(tmp_path):
    with pytest.raises(ValueError):
        run_judge_evaluation(num_prompts=0)
    with pytest.raises(ValueError):
        run_judge_evaluation(seeds=())
    with pytest.raises(ValueError):
        run_judge_evaluation(max_new_tokens=-1)


def test_run_judge_evaluation_missing_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(
        llm_judge_module,
        "load_model",
        lambda checkpoint, device: (object(), {}),
    )
    with pytest.raises(FileNotFoundError):
        run_judge_evaluation(
            checkpoint="fake.pt",
            tokenizer_path=str(tmp_path / "missing.json"),
            device="cpu",
            num_prompts=1,
            seeds=(1337,),
        )


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.model_id == DEFAULT_MODEL_ID
    assert args.device == "auto"
    assert args.num_prompts == 16
    assert args.max_new_tokens == 48
    assert args.results == DEFAULT_RESULTS
    assert args.labels == DEFAULT_LABELS
    assert args.no_llm is False


def test_build_parser_custom_flags():
    args = build_parser().parse_args(
        [
            "--checkpoint",
            "c.pt",
            "--tokenizer",
            "t.json",
            "--model-id",
            "m",
            "--device",
            "cpu",
            "--num-prompts",
            "4",
            "--max-new-tokens",
            "12",
            "--results",
            "r.json",
            "--labels",
            "l.csv",
            "--no-llm",
        ]
    )
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.model_id == "m"
    assert args.device == "cpu"
    assert args.num_prompts == 4
    assert args.max_new_tokens == 12
    assert args.results == "r.json"
    assert args.labels == "l.csv"
    assert args.no_llm is True


def test_main_no_llm_writes_outputs(tmp_path, monkeypatch, capsys):
    _patch_generation(
        monkeypatch,
        prompts=["Prompt A.", "Prompt B."],
        continuations={
            "Prompt A.": "A complete story about a dog.",
            "Prompt B.": "The little",
        },
    )
    results_path = tmp_path / "results.json"
    labels_path = tmp_path / "labels.csv"
    exit_code = main(
        [
            "--no-llm",
            "--num-prompts",
            "2",
            "--checkpoint",
            "fake.pt",
            "--tokenizer",
            str(_tokenizer_file(tmp_path)),
            "--device",
            "cpu",
            "--results",
            str(results_path),
            "--labels",
            str(labels_path),
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Judge backend: rubric_fallback" in output
    assert "Generations: 6" in output
    assert "Verdict:" in output
    assert "Wrote" in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["config"]["judge_backend"] == "rubric_fallback"
    assert payload["config"]["num_generations"] == 6
    assert payload["judge"]["backend"] == "rubric_fallback"
    assert labels_path.exists()


def test_main_no_llm_real_generation_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        llm_judge_module, "_load_eval_prompts", lambda n: ["P1.", "P2."][:n]
    )
    monkeypatch.setattr(
        llm_judge_module,
        "load_model",
        lambda checkpoint, device: (_TinyModel(), {}),
    )
    monkeypatch.setattr(
        llm_judge_module.BPETokenizer,
        "load",
        classmethod(lambda cls, path: _TinyTokenizer()),
    )
    results_path = tmp_path / "results.json"
    labels_path = tmp_path / "labels.csv"
    exit_code = main(
        [
            "--no-llm",
            "--num-prompts",
            "2",
            "--checkpoint",
            "fake.pt",
            "--tokenizer",
            str(_tokenizer_file(tmp_path)),
            "--device",
            "cpu",
            "--results",
            str(results_path),
            "--labels",
            str(labels_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["config"]["num_generations"] == 6
    assert payload["samples"][0]["continuation"] == "decoded:7,8,9"
    assert "Generations: 6" in capsys.readouterr().out


def test_main_missing_checkpoint_exits(monkeypatch):
    def _missing(checkpoint, device):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    monkeypatch.setattr(llm_judge_module, "load_model", _missing)
    with pytest.raises(SystemExit, match="error: checkpoint not found"):
        main(["--no-llm", "--checkpoint", "missing.pt", "--device", "cpu"])
