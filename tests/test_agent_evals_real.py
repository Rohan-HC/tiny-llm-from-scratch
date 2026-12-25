"""Tests for Phase 11 real-model agent evals (no network or real models)."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest
import torch

from tiny_llm import agent_evals_real as aer
from tiny_llm.agent import GenerationResult, GeneratorError
from tiny_llm.agent_evals import ToolAwareStubGenerator
from tiny_llm.agent_evals_real import (
    MODEL_SPECS,
    OllamaGenerator,
    RealModelCodingPlanner,
    TransformersGenerator,
    build_parser,
    check_ollama_model,
    extract_code_block,
    main,
    parse_fixed_mathops,
    run_real_agent_evals,
)
from tiny_llm.coding_agent import (
    CodingAgent,
    CodingTask,
    PythonSandbox,
    SandboxConfig,
    create_toy_repo,
)


# --- fake transformers objects ---------------------------------------------


class _FakeTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 0
        self.rendered: list[str] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.rendered.append(messages[0]["content"])
        return "RENDERED:" + messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        return {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        return "decoded:" + ",".join(str(int(i)) for i in ids.tolist())


class _FakeModel:
    def __init__(self, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls: list[dict] = []
        self.moved_to: list[str] = []
        self.eval_called = False

    def to(self, device):
        self.moved_to.append(str(device))
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, input_ids, **kwargs):
        self.calls.append(dict(kwargs))
        if self.fail_first and len(self.calls) == 1:
            raise _OutOfMemoryError("CUDA out of memory")
        new = torch.tensor([[7, 8]], dtype=torch.long)
        return torch.cat([input_ids, new], dim=1)


class _OutOfMemoryError(RuntimeError):
    pass


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


# --- transformers generator -------------------------------------------------


def test_transformers_generator_greedy_and_sampling():
    tokenizer = _FakeTokenizer()
    model = _FakeModel()
    generator = TransformersGenerator(
        "fake/model",
        device="cpu",
        seed=7,
        model=model,
        tokenizer=tokenizer,
    )
    result = generator.generate("hello", max_new_tokens=5, temperature=0.0)
    assert result.text == "decoded:7,8"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 2
    assert tokenizer.rendered == ["hello"]
    assert model.calls[0]["do_sample"] is False
    assert model.calls[0]["max_new_tokens"] == 5
    assert model.calls[0]["pad_token_id"] == 0

    sampled = generator.generate("hello", max_new_tokens=4, temperature=0.7)
    assert sampled.text == "decoded:7,8"
    assert model.calls[1]["do_sample"] is True
    assert model.calls[1]["temperature"] == pytest.approx(0.7)
    assert model.calls[1]["max_new_tokens"] == 4


def test_transformers_generator_oom_falls_back_to_cpu(monkeypatch):
    tokenizer = _FakeTokenizer()
    model = _FakeModel(fail_first=True)
    generator = TransformersGenerator(
        "fake/model",
        device="cpu",
        seed=7,
        model=model,
        tokenizer=tokenizer,
    )
    original_to = torch.Tensor.to

    def fake_to(self, *args, **kwargs):
        if args and str(args[0]) == "cuda":
            return self
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    generator._resolved_device = "cuda"
    result = generator.generate("hello", max_new_tokens=5, temperature=0.0)
    assert result.text == "decoded:7,8"
    assert generator._resolved_device == "cpu"
    assert "cpu" in model.moved_to
    assert len(model.calls) == 2


def test_transformers_generator_wraps_non_oom_error():
    class _BrokenModel(_FakeModel):
        def generate(self, input_ids, **kwargs):
            raise ValueError("bad input")

    generator = TransformersGenerator(
        "fake/model",
        device="cpu",
        model=_BrokenModel(),
        tokenizer=_FakeTokenizer(),
    )
    with pytest.raises(GeneratorError):
        generator.generate("hello")


# --- ollama generator -------------------------------------------------------


def test_ollama_generator_request_and_parse(monkeypatch):
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "response": "84.0",
                "prompt_eval_count": 12,
                "eval_count": 3,
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    generator = OllamaGenerator(
        "qwen3:1.7b",
        base_url="http://127.0.0.1:11434/",
        seed=1337,
        max_new_tokens=64,
        timeout=12.5,
    )
    result = generator.generate("What is 12 * 7?", max_new_tokens=32, temperature=0.0)
    assert result.text == "84.0"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 3
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["timeout"] == 12.5
    body = captured["body"]
    assert body["model"] == "qwen3:1.7b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["keep_alive"] == "30m"
    assert body["options"]["temperature"] == 0.0
    assert body["options"]["num_predict"] == 32
    assert body["options"]["seed"] == 1337


def test_ollama_generator_retries_and_errors(monkeypatch):
    calls = {"n": 0}

    def flaky_urlopen(request, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.URLError("connection refused")
        return _FakeResponse({"response": "ok", "prompt_eval_count": 1, "eval_count": 1})

    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)
    generator = OllamaGenerator("qwen3:1.7b", max_retries=1)
    assert generator.generate("hi").text == "ok"
    assert calls["n"] == 2

    def always_fail(request, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", always_fail)
    generator = OllamaGenerator("qwen3:1.7b", max_retries=1)
    with pytest.raises(GeneratorError):
        generator.generate("hi")

    def http_400(request, timeout=None):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/generate", 400, "bad", {}, None
        )

    monkeypatch.setattr("urllib.request.urlopen", http_400)
    generator = OllamaGenerator("qwen3:1.7b", max_retries=3)
    with pytest.raises(GeneratorError):
        generator.generate("hi")


def test_ollama_generator_rejects_malformed_payload(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout=None: _FakeResponse({"done": True}),
    )
    generator = OllamaGenerator("qwen3:1.7b")
    with pytest.raises(GeneratorError):
        generator.generate("hi")


def test_check_ollama_model(monkeypatch):
    def fake_urlopen(url, timeout=None):
        return _FakeResponse(
            {"models": [{"name": "qwen3:1.7b"}, {"name": "qwen3:4b"}]}
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert check_ollama_model("qwen3:1.7b") == (True, "")
    available, error = check_ollama_model("qwen3:8b")
    assert available is False
    assert "not found" in error

    def fail_urlopen(url, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
    available, error = check_ollama_model("qwen3:1.7b")
    assert available is False
    assert "tags request failed" in error


# --- coding planner ---------------------------------------------------------


def _toy_source(tmp_path: Path) -> str:
    repo = create_toy_repo(tmp_path / "repo", variant="add")
    return (repo / "mathops.py").read_text(encoding="utf-8")


def test_extract_code_block_and_parse_fixed_mathops(tmp_path):
    source = _toy_source(tmp_path)
    assert "return a - b" in source

    full = (
        "Here is the fix:\n```python\n"
        '"""Tiny math helpers."""\n\n'
        "def add(a, b):\n"
        "    return a + b\n\n"
        "def multiply(a, b):\n"
        "    return a * b\n"
        "```\n"
    )
    new_source, expr = parse_fixed_mathops(full, source)
    assert new_source is not None
    assert expr == "a + b"
    assert "return a + b" in new_source
    assert "def multiply" in new_source

    function_only = "```python\ndef add(a, b):\n    return a + b\n```"
    new_source, expr = parse_fixed_mathops(function_only, source)
    assert new_source is not None
    assert expr == "a + b"
    assert "return a + b" in new_source
    assert "def multiply(a, b):" in new_source
    assert "return a * b" in new_source

    unfenced = "def add(a, b):\n    return a + b\n"
    new_source, expr = parse_fixed_mathops(unfenced, source)
    assert new_source is not None
    assert expr == "a + b"

    assert parse_fixed_mathops("no code here", source) == (None, None)
    assert parse_fixed_mathops("```python\ndef add(:\n```", source) == (None, None)
    assert parse_fixed_mathops(source, source) == (None, None)
    assert extract_code_block("```python\nx = 1\n```") == "x = 1"


def test_real_model_coding_planner_solves_toy_repo(tmp_path):
    class _CodingFake:
        def generate(self, prompt, max_new_tokens=80, temperature=0.7):
            assert "mathops.py" in prompt
            assert "test_mathops.py" in prompt
            return GenerationResult(
                text="```python\ndef add(a, b):\n    return a + b\n```",
                prompt_tokens=10,
                completion_tokens=8,
            )

    repo = create_toy_repo(tmp_path / "repo", variant="add")
    sandbox = PythonSandbox(workdir=repo, config=SandboxConfig(timeout_s=60.0))
    planner = RealModelCodingPlanner(_CodingFake())
    agent = CodingAgent(sandbox, planner=planner, max_iterations=2)
    task = CodingTask(
        name="fix_add",
        description="Fix add",
        test_args=["-q"],
        max_iterations=2,
    )
    result = agent.solve(task)
    assert result["success"] is True
    assert result["iterations"] == 1
    assert result["edits"][0]["expr"] == "a + b"
    assert planner.last_parse_error == ""


def test_real_model_coding_planner_handles_bad_output(tmp_path):
    class _BadFake:
        def generate(self, prompt, max_new_tokens=80, temperature=0.7):
            return GenerationResult(text="I cannot fix this.", prompt_tokens=1, completion_tokens=4)

    repo = create_toy_repo(tmp_path / "repo", variant="add")
    sandbox = PythonSandbox(workdir=repo, config=SandboxConfig(timeout_s=60.0))
    planner = RealModelCodingPlanner(_BadFake())
    agent = CodingAgent(sandbox, planner=planner, max_iterations=1)
    task = CodingTask(name="fix_add", description="Fix add", max_iterations=1)
    result = agent.solve(task)
    assert result["success"] is False
    assert "could not parse" in planner.last_parse_error


# --- full pipeline with fake generators ------------------------------------


class _FakeRealGenerator:
    def __init__(self) -> None:
        self.calls = 0
        self._stub = ToolAwareStubGenerator()

    def generate(self, prompt, max_new_tokens=80, temperature=0.7):
        self.calls += 1
        if "mathops.py" in prompt and "def add" in prompt:
            return GenerationResult(
                text="```python\ndef add(a, b):\n    return a + b\n```",
                prompt_tokens=10,
                completion_tokens=8,
            )
        return self._stub.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )


def _write_corpus(corpus_dir: Path) -> None:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "story_001.txt").write_text(
        "Once upon a time there was a little dog named Max. The dog loved "
        "to play in the park with the children. Every day the dog ran "
        "through the grass and chased the ball.",
        encoding="utf-8",
    )
    (corpus_dir / "story_002.txt").write_text(
        "Once upon a time there was a rabbit named Ben. The rabbit liked "
        "to hop in the meadow. "
        + "The rabbit nibbled the clover and watched the clouds drift by. "
        * 40,
        encoding="utf-8",
    )
    (corpus_dir / "story_003.txt").write_text(
        "Once upon a time there was a cat named Lily. The cat liked to "
        "sleep by the warm fire and watch the birds outside.",
        encoding="utf-8",
    )


def test_run_real_agent_evals_with_fake_generator(tmp_path):
    corpus_dir = tmp_path / "corpus"
    _write_corpus(corpus_dir)
    results_path = tmp_path / "phase11_agent_evals_results.json"
    results = run_real_agent_evals(
        results_path=results_path,
        models=["tiny"],
        corpus_dir=corpus_dir,
        bootstrap_resamples=100,
        generator_factory=lambda key: _FakeRealGenerator(),
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert set(payload) >= {
        "verdict",
        "summary",
        "per_model",
        "pass_at_k",
        "trajectory_grading",
        "flaky_tools",
        "significance",
        "caveats",
    }
    assert payload["per_model"]["tiny"]["available"] is True
    row = payload["summary"]["per_model"]["tiny"]
    assert row["model"] == "tiny"
    assert row["agent_retry_pass_at_1"] == pytest.approx(1.0)
    assert row["agent_no_retry_pass_at_1"] == pytest.approx(9 / 15)
    assert row["agent_retry_pass_power_2"] == pytest.approx(1.0)
    assert row["agent_retry_argument_accuracy"] == pytest.approx(1.0)
    assert row["golden_guarded_pass_rate"] == pytest.approx(1.0)
    assert row["golden_unguarded_pass_rate"] == pytest.approx(9 / 18)
    assert row["retry_vs_no_retry_exact_p"] == pytest.approx(2 / 64)
    assert row["guarded_vs_unguarded_exact_p"] == pytest.approx(2 / 512)
    assert payload["pass_at_k"]["tiny"]["retry"]["mean_pass_at_k"]["1"] == pytest.approx(1.0)
    assert payload["pass_at_k"]["tiny"]["no_retry"]["mean_pass_at_k"]["1"] == pytest.approx(9 / 15)
    assert payload["significance"]["retry_vs_no_retry"]["tiny"]["mcnemar"]["a_only"] == 6
    assert payload["significance"]["guarded_vs_unguarded"]["tiny"]["mcnemar"]["a_only"] == 9
    assert payload["flaky_tools"]["tiny"]["retry"]["total_injected_failures"] > 0
    assert payload["trajectory_grading"]["tiny"]["golden_guarded"]["aggregate"]["pass_rate"] == pytest.approx(1.0)
    assert payload["coding_agent"] == {}
    assert isinstance(payload["caveats"], list) and payload["caveats"]


def test_run_real_agent_evals_resume_and_coding(tmp_path):
    corpus_dir = tmp_path / "corpus"
    _write_corpus(corpus_dir)
    results_path = tmp_path / "results.json"
    first = run_real_agent_evals(
        results_path=results_path,
        models=["tiny"],
        corpus_dir=corpus_dir,
        bootstrap_resamples=50,
        generator_factory=lambda key: _FakeRealGenerator(),
    )
    assert "tiny" in first["per_model"]
    calls: list[str] = []

    def factory(key):
        calls.append(key)
        return _FakeRealGenerator()

    second = run_real_agent_evals(
        results_path=results_path,
        models=["tiny", "qwen3-1.7b"],
        corpus_dir=corpus_dir,
        bootstrap_resamples=50,
        generator_factory=factory,
        resume=True,
    )
    assert calls == ["qwen3-1.7b"]
    assert set(second["per_model"]) == {"tiny", "qwen3-1.7b"}
    assert second["per_model"]["qwen3-1.7b"]["available"] is True
    coding = second["coding_agent"]["qwen3-1.7b"]
    assert coding["pass_at_k"]["mean_pass_at_k"]["1"] == pytest.approx(1.0)
    assert coding["aggregate"]["mean_argument_accuracy"] == pytest.approx(1.0)
    assert second["summary"]["models_run"] == ["tiny", "qwen3-1.7b"]
    assert second["significance"]["pooled"]["retry_vs_no_retry"]["n_pairs"] == 30


def test_run_real_agent_evals_records_blocked_model(tmp_path):
    corpus_dir = tmp_path / "corpus"
    _write_corpus(corpus_dir)
    results_path = tmp_path / "results.json"

    def factory(key):
        raise GeneratorError("ollama model not loaded")

    results = run_real_agent_evals(
        results_path=results_path,
        models=["qwen3-4b"],
        corpus_dir=corpus_dir,
        bootstrap_resamples=50,
        generator_factory=factory,
    )
    entry = results["per_model"]["qwen3-4b"]
    assert entry["available"] is False
    assert "ollama model not loaded" in entry["error"]
    assert "qwen3-4b" in results["summary"]["models_blocked"]
    assert "blocked" in results["verdict"]
    assert results["pass_at_k"]["qwen3-4b"]["available"] is False
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["per_model"]["qwen3-4b"]["available"] is False


def test_model_specs_and_trials():
    assert set(MODEL_SPECS) == {"tiny", "qwen2.5-0.5b", "qwen3-1.7b", "qwen3-4b"}
    assert MODEL_SPECS["tiny"]["trials"] == 3
    assert MODEL_SPECS["qwen3-4b"]["trials"] == 1
    assert MODEL_SPECS["qwen3-4b"]["golden"] is False
    assert MODEL_SPECS["qwen3-1.7b"]["coding"] is True
    assert len(aer.REAL_AGENT_TRIALS_3) == 3
    assert len(aer.REAL_AGENT_TRIALS_1) == 1
    assert aer.REAL_AGENT_TRIALS_1[0]["flaky"] == {"fail_first_n_per_tool": 1}


# --- CLI --------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == aer.DEFAULT_RESULTS
    assert args.seed == 1337
    assert args.bootstrap_resamples == 2000
    assert args.models == "tiny,qwen2.5-0.5b,qwen3-1.7b,qwen3-4b"
    assert args.ollama_url == aer.DEFAULT_OLLAMA_URL
    assert args.resume is False


def test_cli_main_writes_results(tmp_path, monkeypatch):
    captured: dict = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        payload = {
            "verdict": "fake verdict",
            "summary": {
                "per_model": {
                    "tiny": {
                        "model": "tiny",
                        "available": True,
                        "agent_retry_pass_at_1": 1.0,
                        "agent_retry_pass_power_2": 1.0,
                        "agent_no_retry_pass_at_1": 0.6,
                        "golden_guarded_pass_rate": 1.0,
                        "golden_unguarded_pass_rate": 0.5,
                        "coding_pass_at_1": None,
                    }
                }
            },
        }
        Path(kwargs["results_path"]).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(aer, "run_real_agent_evals", fake_run)
    out = tmp_path / "out.json"
    code = main(
        [
            "--results",
            str(out),
            "--models",
            "tiny,qwen3-1.7b",
            "--seed",
            "7",
            "--bootstrap-resamples",
            "50",
            "--ollama-timeout",
            "12.5",
            "--resume",
        ]
    )
    assert code == 0
    assert out.exists()
    assert captured["models"] == ["tiny", "qwen3-1.7b"]
    assert captured["seed"] == 7
    assert captured["bootstrap_resamples"] == 50
    assert captured["ollama_timeout"] == 12.5
    assert captured["resume"] is True
    assert captured["results_path"] == str(out)
