"""Tests for the Phase 10 eval harness."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiny_llm import eval_harness
from tiny_llm.eval_harness import (
    ALL_SUITES,
    DEFAULT_SUITES,
    EvalTier,
    JudgeCache,
    SimulatedJudge,
    agreement_metrics,
    apply_tier_overrides,
    benchmark_parallel_judge,
    build_tier_judge,
    canonical_params,
    dataset_version,
    estimate_api_cost_usd,
    get_tier,
    judge_cache_key,
    load_judge_items,
    records_version,
    run_harness,
    run_judge_batch,
    run_tier_tradeoff,
)
from tiny_llm.judge import RubricJudge


# --- helpers ---------------------------------------------------------------


class _SleepyJudge:
    backend = "sleepy"

    def __init__(self, delay_s: float = 0.0, variable_delay: bool = False):
        self.delay_s = float(delay_s)
        self.variable_delay = bool(variable_delay)
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def score(self, prompt: str, response: str) -> dict:
        with self._lock:
            self.calls.append((prompt, response))
            call_index = len(self.calls)
        if self.variable_delay:
            time.sleep(max(0.0, 0.01 * (8 - call_index)))
        elif self.delay_s > 0:
            time.sleep(self.delay_s)
        score = round(1.0 + (sum(ord(c) for c in prompt) % 40) / 10.0, 2)
        return {
            "score": score,
            "rationale": f"scored {prompt[:12]}",
            "raw": f"Score: {score}",
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(response.split()),
            "dimensions": {"coherence": score},
            "backend": self.backend,
        }


class _ScoreJudge:
    backend = "score"

    def __init__(self, offset: float = 0.0, model: str = "score-judge"):
        self.offset = float(offset)
        self.model = model
        self.calls = 0

    def score(self, prompt: str, response: str) -> dict:
        self.calls += 1
        index = int(prompt.rsplit(" ", 1)[-1]) if prompt else 0
        score = round(1.0 + (index % 4) * 0.5 + self.offset, 2)
        return {
            "score": score,
            "rationale": "deterministic",
            "raw": "",
            "prompt_tokens": 4,
            "completion_tokens": 3,
            "dimensions": {},
            "backend": self.backend,
        }


class _FlakyJudge:
    backend = "flaky"

    def score(self, prompt: str, response: str) -> dict:
        if prompt == "bad":
            raise RuntimeError("judge exploded")
        return {"score": 4.0, "rationale": "ok", "backend": "flaky"}


def _items(count: int) -> list[dict]:
    return [
        {
            "id": f"item_{index + 1:03d}",
            "prompt": f"Prompt {index}",
            "continuation": f"Continuation {index}",
        }
        for index in range(count)
    ]


def _write_labels_csv(path: Path, count: int = 6) -> Path:
    lines = [
        "id,prompt,continuation,rubric_score,llm_score,human_score,human_notes"
    ]
    for index in range(count):
        lines.append(
            f"gen_{index + 1:03d},\"Prompt {index}\","
            f"\"Continuation {index} is a nice story.\","
            f"{3.0 + (index % 3) * 0.25},{2.5 + (index % 2) * 0.5},,"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_dataset_dir(root: Path) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "val.bin").write_bytes(b"\x01\x02\x03\x04")
    (data_dir / "meta.json").write_text(
        json.dumps({"vocab_size": 32}), encoding="utf-8"
    )
    return data_dir


# --- tiers -----------------------------------------------------------------


def test_tier_configs_and_overrides():
    fast = get_tier("fast")
    full = get_tier("full")
    assert fast.name == "fast"
    assert full.name == "full"
    assert fast.judge_backend == "rubric"
    assert full.judge_backend == "local_llm"
    assert fast.max_items < full.max_items
    assert fast.golden_limit < full.golden_limit
    assert fast.max_new_tokens < full.max_new_tokens
    assert fast.rag_use_models is False
    assert full.rag_use_models is True
    assert get_tier(" FAST ") == fast
    with pytest.raises(ValueError):
        get_tier("turbo")

    overridden = apply_tier_overrides(
        fast,
        max_items=3,
        max_new_tokens=12,
        max_workers=2,
        judge_model="custom/model",
        judge_backend="local_llm",
    )
    assert overridden.max_items == 3
    assert overridden.max_new_tokens == 12
    assert overridden.max_workers == 2
    assert overridden.judge_model == "custom/model"
    assert overridden.judge_backend == "local_llm"
    assert fast.max_items == 8
    with pytest.raises(ValueError):
        apply_tier_overrides(fast, max_items=0)
    with pytest.raises(ValueError):
        apply_tier_overrides(fast, max_workers=0)
    with pytest.raises(ValueError):
        apply_tier_overrides(fast, judge_backend="bogus")


# --- cache keys and cache --------------------------------------------------


def test_judge_cache_key_components():
    base = judge_cache_key(
        "model-a", "prompt", "response", {"temperature": 0, "max_tokens": 8}
    )
    same = judge_cache_key(
        "model-a", "prompt", "response", {"max_tokens": 8, "temperature": 0}
    )
    assert base == same
    assert base != judge_cache_key(
        "model-b", "prompt", "response", {"temperature": 0, "max_tokens": 8}
    )
    assert base != judge_cache_key(
        "model-a", "other", "response", {"temperature": 0, "max_tokens": 8}
    )
    assert base != judge_cache_key(
        "model-a", "prompt", "other", {"temperature": 0, "max_tokens": 8}
    )
    assert base != judge_cache_key(
        "model-a", "prompt", "response", {"temperature": 1, "max_tokens": 8}
    )
    assert canonical_params({"b": 1, "a": 2}) == {"a": 2, "b": 1}
    assert canonical_params(None) == {}


def test_judge_cache_roundtrip_and_corrupt_file(tmp_path):
    cache_path = tmp_path / "nested" / "cache.json"
    cache = JudgeCache(cache_path)
    assert len(cache) == 0
    key = judge_cache_key("m", "p", "r", {"k": 1})
    cache.set(key, {"score": 4.0, "rationale": "good"})
    assert cache.get(key)["score"] == 4.0
    assert cache.hits == 1
    assert cache.get("missing") is None
    assert cache.misses == 1
    cache.save()
    assert cache_path.is_file()
    reloaded = JudgeCache(cache_path)
    assert reloaded.load_error is None
    assert reloaded.get(key)["rationale"] == "good"
    assert len(reloaded) == 1

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    broken = JudgeCache(corrupt)
    assert broken.load_error is not None
    assert len(broken) == 0
    non_object = tmp_path / "list.json"
    non_object.write_text("[1, 2, 3]", encoding="utf-8")
    assert JudgeCache(non_object).load_error is not None


# --- parallel batch runner -------------------------------------------------


def test_run_judge_batch_parallel_deterministic_and_cache(tmp_path):
    judge = _SleepyJudge(variable_delay=True)
    items = _items(6)
    cache_path = tmp_path / "judge_cache.json"
    cache = JudgeCache(cache_path)
    records = run_judge_batch(
        judge,
        items,
        model="sleepy-model",
        params={"max_new_tokens": 16},
        cache=cache,
        max_workers=4,
    )
    assert [record["index"] for record in records] == list(range(6))
    assert [record["prompt"] for record in records] == [
        item["prompt"] for item in items
    ]
    assert [record["input"] for record in records] == [
        item["continuation"] for item in items
    ]
    assert all(record["computed"] for record in records)
    assert all(not record["cached"] for record in records)
    assert all(record["error"] is None for record in records)
    assert all(1.0 <= record["score"] <= 5.0 for record in records)
    assert len(judge.calls) == 6
    assert cache_path.is_file()
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(saved) == 6
    entry = next(iter(saved.values()))
    assert entry["model"] == "sleepy-model"
    assert entry["params"] == {"max_new_tokens": 16}
    assert len(entry["prompt_hash"]) == 64
    assert len(entry["input_hash"]) == 64

    second = run_judge_batch(
        judge,
        items,
        model="sleepy-model",
        params={"max_new_tokens": 16},
        cache=cache,
        max_workers=4,
    )
    assert len(judge.calls) == 6
    assert all(record["cached"] for record in second)
    assert all(not record["computed"] for record in second)
    assert [record["score"] for record in second] == [
        record["score"] for record in records
    ]

    changed = run_judge_batch(
        judge,
        items[:2],
        model="sleepy-model",
        params={"max_new_tokens": 32},
        cache=cache,
        max_workers=2,
    )
    assert len(judge.calls) == 8
    assert all(record["computed"] for record in changed)


def test_run_judge_batch_dedupes_duplicate_items(tmp_path):
    judge = _SleepyJudge()
    items = [
        {"prompt": "same", "continuation": "same response"},
        {"prompt": "same", "continuation": "same response"},
        {"prompt": "other", "continuation": "other response"},
    ]
    cache = JudgeCache(tmp_path / "cache.json")
    records = run_judge_batch(
        judge, items, model="m", cache=cache, max_workers=3
    )
    assert len(judge.calls) == 2
    assert records[0]["key"] == records[1]["key"]
    assert records[0]["computed"] is True
    assert records[1]["computed"] is False
    assert records[1]["duplicate"] is True
    assert records[0]["score"] == records[1]["score"]
    assert records[2]["duplicate"] is False
    assert records[2]["computed"] is True


def test_run_judge_batch_error_modes():
    items = [
        {"prompt": "good", "continuation": "fine"},
        {"prompt": "bad", "continuation": "boom"},
    ]
    records = run_judge_batch(
        _FlakyJudge(), items, model="flaky", max_workers=2
    )
    assert records[0]["score"] == 4.0
    assert records[0]["error"] is None
    assert records[1]["score"] is None
    assert "judge exploded" in records[1]["error"]
    with pytest.raises(RuntimeError):
        run_judge_batch(
            _FlakyJudge(),
            items,
            model="flaky",
            max_workers=2,
            on_error="raise",
        )
    with pytest.raises(ValueError):
        run_judge_batch(_FlakyJudge(), items, on_error="ignore")
    with pytest.raises(ValueError):
        run_judge_batch(_FlakyJudge(), items, max_workers=0)


def test_benchmark_parallel_judge_speedup_and_cache():
    judge = _SleepyJudge(delay_s=0.04)
    items = _items(8)
    result = benchmark_parallel_judge(
        judge,
        items,
        model="sleepy-model",
        params={"max_new_tokens": 8},
        max_workers=4,
    )
    assert result["n_items"] == 8
    assert result["n_unique"] == 8
    assert result["max_workers"] == 4
    assert result["results_match"] is True
    assert result["sequential_errors"] == 0
    assert result["parallel_errors"] == 0
    assert result["sequential_s"] > result["parallel_s"]
    assert result["speedup"] > 1.3
    assert result["parallel_efficiency"] > 0.3
    assert result["cache_speedup"] > 1.0
    assert result["warm_cache_hits"] == 8
    assert result["warm_cache_hit_rate"] == 1.0
    assert result["sequential_latency_per_item_ms"] > 0
    assert result["parallel_latency_per_item_ms"] > 0
    assert result["warm_cache_latency_per_item_ms"] >= 0
    assert result["judge_backend"] == "sleepy"
    assert result["serialized"] is False
    assert result["repeats"] == 1
    assert result["warmup"] is True
    assert result["warmup_error"] is None
    assert len(result["sequential_times_s"]) == 1
    assert len(result["parallel_times_s"]) == 1


def test_benchmark_parallel_judge_repeats_uses_median():
    judge = _SleepyJudge(delay_s=0.01)
    result = benchmark_parallel_judge(
        judge,
        _items(4),
        model="sleepy-model",
        max_workers=4,
        repeats=2,
        warmup=False,
    )
    assert result["repeats"] == 2
    assert result["warmup"] is False
    assert len(result["sequential_times_s"]) == 2
    assert len(result["parallel_times_s"]) == 2
    ordered_seq = sorted(result["sequential_times_s"])
    assert result["sequential_s"] == pytest.approx(
        (ordered_seq[0] + ordered_seq[1]) / 2.0
    )
    ordered_par = sorted(result["parallel_times_s"])
    assert result["parallel_s"] == pytest.approx(
        (ordered_par[0] + ordered_par[1]) / 2.0
    )
    assert result["results_match"] is True
    assert result["speedup"] > 1.0


def test_simulated_judge_is_deterministic_and_thread_safe():
    judge = SimulatedJudge(delay_ms=0.0)
    first = judge.score("prompt", "response")
    second = judge.score("prompt", "response")
    assert first == second
    assert 1.0 <= first["score"] <= 5.0
    assert first["backend"] == "simulated"
    assert judge.calls == 2
    other = judge.score("prompt", "different response")
    assert other["score"] != first["score"]


# --- agreement and cost ----------------------------------------------------


def test_agreement_metrics_and_cost():
    metrics = agreement_metrics([1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5, 4.5])
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["mean_abs_diff"] == pytest.approx(0.5)
    assert metrics["within_one_rate"] == pytest.approx(1.0)
    assert metrics["n"] == 4
    empty = agreement_metrics([], [])
    assert empty["n"] == 0
    assert empty["pearson_r"] is None
    with pytest.raises(ValueError):
        agreement_metrics([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        agreement_metrics([float("nan")], [1.0])
    assert estimate_api_cost_usd("rubric", 1000, 1000) == 0.0
    assert estimate_api_cost_usd("Qwen/Qwen2.5-0.5B-Instruct", 1000, 1000) == 0.0
    cost = estimate_api_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.75)


# --- dataset versioning ----------------------------------------------------


def test_records_version_uses_dataset_versioning_and_fallback(monkeypatch):
    records = [
        {"id": "a", "prompt": "p1", "continuation": "c1"},
        {"id": "b", "prompt": "p2", "continuation": "c2"},
    ]
    monkeypatch.setattr(
        eval_harness, "_import_dataset_versioning", lambda: (None, None)
    )
    fallback = records_version(records)
    assert fallback["source"] == "fallback"
    assert fallback["version"].startswith("sha256:")
    assert fallback["n_records"] == 2
    assert fallback["content_hash"] == fallback["version"].split(":", 1)[1]
    assert records_version(records)["version"] == fallback["version"]
    changed = records_version(records[:1])
    assert changed["version"] != fallback["version"]

    fake_module = SimpleNamespace(
        __name__="tiny_llm.dataset_versioning",
        content_hash=lambda rows: "abc123",
    )
    monkeypatch.setattr(
        eval_harness,
        "_import_dataset_versioning",
        lambda: (fake_module, None),
    )
    integrated = records_version(records)
    assert integrated["source"] == "dataset_versioning"
    assert integrated["version"] == "sha256:abc123"
    assert integrated["content_hash"] == "abc123"
    assert integrated["function"] == "content_hash"
    assert integrated["algorithm"] == "dataset_versioning.content_hash"

    def _boom(rows):
        raise RuntimeError("hash failed")

    monkeypatch.setattr(
        eval_harness,
        "_import_dataset_versioning",
        lambda: (
            SimpleNamespace(
                __name__="tiny_llm.dataset_versioning", content_hash=_boom
            ),
            None,
        ),
    )
    broken = records_version(records)
    assert broken["source"] == "fallback"
    assert "hash failed" in broken["module_error"]


def test_dataset_version_files_and_jsonl_integration(tmp_path, monkeypatch):
    data_dir = _write_dataset_dir(tmp_path)
    monkeypatch.setattr(
        eval_harness, "_import_dataset_versioning", lambda: (None, None)
    )
    first = dataset_version([data_dir])
    assert first["source"] == "fallback"
    assert first["version"].startswith("sha256:")
    assert first["n_files"] == 2
    assert first["total_bytes"] > 0
    assert [entry["path"] for entry in first["files"]] == [
        "data/meta.json",
        "data/val.bin",
    ]
    assert dataset_version([data_dir])["version"] == first["version"]
    (data_dir / "val.bin").write_bytes(b"\x09\x09\x09\x09")
    second = dataset_version([data_dir])
    assert second["version"] != first["version"]
    with pytest.raises(FileNotFoundError):
        dataset_version([tmp_path / "missing"])

    jsonl_path = tmp_path / "eval.jsonl"
    jsonl_path.write_text(
        '{"id":"a","prompt":"p"}\n{"id":"b","prompt":"q"}\n',
        encoding="utf-8",
    )
    fake_module = SimpleNamespace(
        __name__="tiny_llm.dataset_versioning",
        read_jsonl=lambda path: [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ],
        content_hash=lambda rows: f"hash-{len(rows)}",
    )
    monkeypatch.setattr(
        eval_harness,
        "_import_dataset_versioning",
        lambda: (fake_module, None),
    )
    integrated = dataset_version([jsonl_path])
    assert integrated["source"] == "dataset_versioning"
    assert integrated["algorithm"] == (
        "sha256+dataset_versioning.content_hash"
    )
    assert integrated["files"][0]["method"] == (
        "dataset_versioning.content_hash"
    )
    assert integrated["files"][0]["sha256"] == "hash-2"
    assert integrated["files"][0]["records"] == 2


# --- tier tradeoff ---------------------------------------------------------


def test_tier_tradeoff_with_fake_judges(tmp_path):
    items = _items(10)
    cache_dir = tmp_path / "cache"

    def factory(tier_cfg: EvalTier):
        if tier_cfg.name == "fast":
            return _ScoreJudge(offset=0.0, model="fast-judge")
        return _ScoreJudge(offset=0.5, model="full-judge")

    result = run_tier_tradeoff(
        items,
        tiers=("fast", "full"),
        tier_overrides={
            "fast": {"max_items": 4, "max_new_tokens": 16},
            "full": {"max_items": 8, "max_new_tokens": 32},
        },
        cache_dir=cache_dir,
        judge_factory=factory,
        max_workers=2,
    )
    assert result["total_items"] == 10
    fast = result["tiers"]["fast"]["summary"]
    full = result["tiers"]["full"]["summary"]
    assert fast["n_items"] == 4
    assert full["n_items"] == 8
    assert fast["coverage"] == pytest.approx(0.4)
    assert full["coverage"] == pytest.approx(0.8)
    assert fast["judge_model"] == "fast-judge"
    assert full["judge_model"] == "full-judge"
    assert fast["api_cost_usd"] == 0.0
    assert full["api_cost_usd"] == 0.0
    assert fast["latency_per_item_ms"] is not None
    assert full["latency_per_item_ms"] is not None
    assert fast["n_computed"] == 4
    assert full["n_computed"] == 8
    assert fast["n_cache_hits"] == 0
    assert (cache_dir / "tier_fast.json").is_file()
    assert (cache_dir / "tier_full.json").is_file()
    overlap = result["overlap"]
    assert overlap["n_overlap"] == 4
    assert overlap["n_scored"] == 4
    assert overlap["mean_score_delta"] == pytest.approx(0.5)
    assert overlap["agreement"]["pearson_r"] == pytest.approx(1.0)
    assert overlap["agreement"]["mean_abs_diff"] == pytest.approx(0.5)
    assert overlap["agreement"]["within_one_rate"] == pytest.approx(1.0)
    assert len(result["tradeoff"]) == 2

    cached = run_tier_tradeoff(
        items,
        tiers=("fast", "full"),
        tier_overrides={
            "fast": {"max_items": 4, "max_new_tokens": 16},
            "full": {"max_items": 8, "max_new_tokens": 32},
        },
        cache_dir=cache_dir,
        judge_factory=factory,
        max_workers=2,
    )
    assert cached["tiers"]["fast"]["summary"]["n_cache_hits"] == 4
    assert cached["tiers"]["fast"]["summary"]["n_computed"] == 0
    assert cached["tiers"]["full"]["summary"]["n_cache_hits"] == 8
    assert cached["tiers"]["full"]["summary"]["n_computed"] == 0


def test_tier_tradeoff_records_blocked_fallback(tmp_path):
    def factory(tier_cfg: EvalTier):
        if tier_cfg.name == "fast":
            return RubricJudge(), {
                "backend": "rubric",
                "model": "rubric",
                "fallback": False,
                "blocked": False,
                "blocker": None,
            }
        return RubricJudge(), {
            "backend": "rubric",
            "model": "rubric",
            "requested_backend": "local_llm",
            "fallback": True,
            "blocked": True,
            "blocker": "CUDA out of memory",
        }

    result = run_tier_tradeoff(
        _items(3),
        tiers=("fast", "full"),
        tier_overrides={
            "fast": {"max_items": 2},
            "full": {"max_items": 3},
        },
        cache_dir=tmp_path / "cache",
        judge_factory=factory,
        max_workers=1,
    )
    full = result["tiers"]["full"]["summary"]
    assert full["fallback"] is True
    assert full["blocked"] is True
    assert full["blocker"] == "CUDA out of memory"
    assert result["tiers"]["fast"]["summary"]["blocked"] is False


# --- judge item loading ----------------------------------------------------


def test_load_judge_items_csv_and_json(tmp_path):
    csv_path = _write_labels_csv(tmp_path / "labels.csv", count=3)
    items = load_judge_items(csv_path)
    assert len(items) == 3
    assert items[0]["id"] == "gen_001"
    assert items[0]["prompt"] == "Prompt 0"
    assert items[0]["reference_rubric_score"] == 3.0
    assert items[0]["reference_llm_score"] == 2.5
    assert "reference_human_score" not in items[0]

    json_path = tmp_path / "labels.json"
    json_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "j1",
                        "prompt": "p",
                        "continuation": "c",
                        "rubric_score": 4,
                        "human_score": "3.5",
                    },
                    {"id": "j2", "prompt": "", "continuation": ""},
                ]
            }
        ),
        encoding="utf-8",
    )
    json_items = load_judge_items(json_path)
    assert len(json_items) == 1
    assert json_items[0]["reference_rubric_score"] == 4.0
    assert json_items[0]["reference_human_score"] == 3.5
    with pytest.raises(FileNotFoundError):
        load_judge_items(tmp_path / "missing.csv")


# --- judge construction ----------------------------------------------------


def test_build_tier_judge_rubric_and_local_fallback(monkeypatch):
    judge, info = build_tier_judge(get_tier("fast"))
    assert isinstance(judge, RubricJudge)
    assert info["backend"] == "rubric"
    assert info["blocked"] is False
    assert info["fallback"] is False

    class _UnavailableLocalJudge:
        backend = "local_llm"

        def __init__(self, *args, **kwargs):
            self.last_error = "CUDA out of memory"

        def available(self):
            return False

    fake_module = SimpleNamespace(LocalLLMJudge=_UnavailableLocalJudge)
    monkeypatch.setitem(sys.modules, "tiny_llm.llm_judge", fake_module)
    fallback_judge, fallback_info = build_tier_judge(get_tier("full"))
    assert isinstance(fallback_judge, RubricJudge)
    assert fallback_info["fallback"] is True
    assert fallback_info["blocked"] is True
    assert fallback_info["blocker"] == "CUDA out of memory"
    assert fallback_info["requested_backend"] == "local_llm"

    class _AvailableLocalJudge:
        backend = "local_llm"

        def __init__(self, *args, **kwargs):
            self.model_id = kwargs.get("model_id", "fake")
            self.device = "cpu"
            self.last_error = None

        def available(self):
            return True

    monkeypatch.setitem(
        sys.modules,
        "tiny_llm.llm_judge",
        SimpleNamespace(LocalLLMJudge=_AvailableLocalJudge),
    )
    local_judge, local_info = build_tier_judge(get_tier("full"))
    assert isinstance(local_judge, _AvailableLocalJudge)
    assert local_info["backend"] == "local_llm"
    assert local_info["blocked"] is False
    assert local_info["fallback"] is False


# --- unified runner --------------------------------------------------------


def test_run_harness_unified_with_fake_suites(tmp_path):
    data_dir = _write_dataset_dir(tmp_path)
    labels = _write_labels_csv(tmp_path / "labels.csv", count=6)
    results_path = tmp_path / "out" / "harness_results.json"
    cache_dir = tmp_path / "cache"
    calls: list[str] = []

    def make_runner(name: str, payload: dict):
        def runner(tier_cfg: EvalTier, context: dict) -> dict:
            calls.append(name)
            assert isinstance(tier_cfg, EvalTier)
            assert "dataset_version" in context
            assert context["cache_dir"] == str(cache_dir)
            return {"status": "ok", "summary": payload}

        return runner

    suite_runners = {
        "golden": make_runner(
            "golden", {"total": 18, "passed": 18, "pass_rate": 1.0}
        ),
        "golden_v2": make_runner(
            "golden_v2",
            {
                "total": 128,
                "passed": 128,
                "pass_rate": 1.0,
                "gate_passed": True,
                "dataset_hash": "abc",
            },
        ),
        "judge": make_runner(
            "judge",
            {
                "judge_backend": "fake",
                "judge_model": "fake-judge",
                "n_items": 6,
                "mean_score": 3.5,
                "cache_hit_rate": 0.0,
            },
        ),
        "agents": make_runner(
            "agents",
            {
                "mcp_roundtrip_ok": True,
                "memory_recall_hit_rate": 0.5,
                "multi_agent_completed": True,
            },
        ),
        "agent_evals": make_runner(
            "agent_evals",
            {
                "coding_pass_at_1": 0.75,
                "agent_retry_pass_at_1": 0.83,
                "agent_no_retry_pass_at_1": 0.47,
                "guarded_pass_rate": 1.0,
                "unguarded_pass_rate": 0.5,
            },
        ),
        "coding_agent": make_runner(
            "coding_agent", {"success_rate": 1.0, "tasks_solved": 2}
        ),
    }

    def judge_factory(tier_cfg: EvalTier):
        if tier_cfg.name == "fast":
            return _ScoreJudge(offset=0.0, model="fast-judge")
        return _ScoreJudge(offset=0.5, model="full-judge")

    results = run_harness(
        tier="fast",
        suites=list(DEFAULT_SUITES),
        results_path=results_path,
        cache_dir=cache_dir,
        labels_path=labels,
        dataset_paths=[data_dir],
        compare_tiers=True,
        benchmark_items=4,
        benchmark_delay_ms=10.0,
        benchmark_workers=4,
        real_judge_benchmark=False,
        suite_runners=suite_runners,
        judge_factory=judge_factory,
    )
    assert results_path.is_file()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert set(loaded) >= {
        "verdict",
        "summary",
        "config",
        "dataset_version",
        "parallel_benchmark",
        "real_judge_benchmark",
        "tier_tradeoff",
        "suites",
        "cache",
        "blocked",
        "blocker",
        "blocked_sections",
    }
    assert isinstance(loaded["verdict"], str)
    assert "\n" not in loaded["verdict"]
    assert loaded["verdict"].endswith(".")
    assert calls == list(DEFAULT_SUITES)
    summary = loaded["summary"]
    assert summary["tier"] == "fast"
    assert summary["suites_ok"] == 6
    assert summary["suites_error"] == 0
    assert summary["suite_status"] == {
        name: "ok" for name in DEFAULT_SUITES
    }
    assert summary["golden_passed"] == 18
    assert summary["golden_total"] == 18
    assert summary["golden_v2_passed"] == 128
    assert summary["judge_mean_score"] == 3.5
    assert summary["agents_mcp_roundtrip_ok"] is True
    assert summary["agent_evals_coding_pass_at_1"] == 0.75
    assert summary["agent_evals_guarded_pass_rate"] == 1.0
    assert summary["coding_agent_success_rate"] == 1.0
    assert summary["parallel_results_match"] is True
    assert summary["parallel_speedup"] > 1.0
    assert summary["fast_tier_items"] == 6
    assert summary["full_tier_items"] == 6
    assert summary["tier_agreement_pearson"] == pytest.approx(1.0)
    assert summary["dataset_version"].startswith("sha256:")
    assert summary["blocked_sections"] == []
    assert loaded["blocked"] is False
    assert loaded["blocker"] is None
    assert loaded["real_judge_benchmark"]["available"] is False
    assert loaded["real_judge_benchmark"]["blocked"] is False
    assert loaded["tier_tradeoff"]["overlap"]["n_overlap"] == 6
    assert loaded["dataset_version"]["judge_records"]["source"] in {
        "dataset_versioning",
        "fallback",
    }
    assert loaded["cache"]["total_entries"] >= 12
    assert loaded["config"]["tier"] == "fast"
    assert loaded["config"]["benchmark_repeats"] == 3
    assert loaded["config"]["reproduce"].startswith(
        "python -m tiny_llm.eval_harness"
    )
    assert "--benchmark-repeats 3" in loaded["config"]["reproduce"]
    assert "--no-compare-tiers" not in loaded["config"]["reproduce"]
    assert "--skip-real-judge-benchmark" in loaded["config"]["reproduce"]


def test_run_harness_records_skipped_and_error_suites(tmp_path):
    data_dir = _write_dataset_dir(tmp_path)
    labels = _write_labels_csv(tmp_path / "labels.csv", count=2)
    results_path = tmp_path / "results.json"

    def skipped_runner(tier_cfg, context):
        return {"status": "skipped", "available": False, "reason": "absent"}

    def broken_runner(tier_cfg, context):
        raise RuntimeError("suite exploded")

    def ok_runner(tier_cfg, context):
        return {"status": "ok", "summary": {"n_items": 2}}

    results = run_harness(
        tier="fast",
        suites=["golden_v2", "agents", "judge"],
        results_path=results_path,
        cache_dir=tmp_path / "cache",
        labels_path=labels,
        dataset_paths=[data_dir],
        compare_tiers=False,
        benchmark_items=2,
        benchmark_delay_ms=1.0,
        real_judge_benchmark=False,
        suite_runners={
            "golden_v2": skipped_runner,
            "agents": broken_runner,
            "judge": ok_runner,
        },
    )
    assert results["suites"]["golden_v2"]["status"] == "skipped"
    assert results["suites"]["golden_v2"]["available"] is False
    assert results["suites"]["agents"]["status"] == "error"
    assert results["suites"]["agents"]["blocked"] is True
    assert "suite exploded" in results["suites"]["agents"]["blocker"]
    assert results["suites"]["judge"]["status"] == "ok"
    assert results["summary"]["suites_ok"] == 1
    assert results["summary"]["suites_skipped"] == 1
    assert results["summary"]["suites_error"] == 1
    assert results["blocked"] is True
    assert "suite:agents" in results["blocked_sections"]
    assert "suite exploded" in results["blocker"]
    assert results["tier_tradeoff"] is None
    assert results_path.is_file()


def test_run_harness_real_judge_and_golden_v2_stub(tmp_path):
    data_dir = _write_dataset_dir(tmp_path)
    labels = _write_labels_csv(tmp_path / "labels.csv", count=5)
    results_path = tmp_path / "real_results.json"
    results = run_harness(
        tier="fast",
        suites=["judge", "golden_v2"],
        results_path=results_path,
        cache_dir=tmp_path / "cache",
        labels_path=labels,
        dataset_paths=[data_dir],
        compare_tiers=False,
        benchmark_items=4,
        benchmark_delay_ms=5.0,
        real_judge_benchmark=False,
    )
    judge_suite = results["suites"]["judge"]
    assert judge_suite["status"] == "ok"
    assert judge_suite["summary"]["judge_backend"] == "rubric"
    assert judge_suite["summary"]["n_items"] == 5
    assert 1.0 <= judge_suite["summary"]["mean_score"] <= 5.0
    assert judge_suite["summary"]["reference_rubric_rows"] == 5
    assert judge_suite["agreement"]["vs_reference_rubric"] is not None
    assert len(judge_suite["records"]) == 5
    assert judge_suite["cache"]["entries"] == 5

    golden_v2_suite = results["suites"]["golden_v2"]
    assert golden_v2_suite["status"] == "ok"
    assert golden_v2_suite["mode"] == "stub"
    assert golden_v2_suite["summary"]["total"] == 16
    assert golden_v2_suite["summary"]["passed"] == 16
    assert golden_v2_suite["summary"]["gate_passed"] is True
    assert golden_v2_suite["summary"]["dataset_hash"]
    assert results["summary"]["golden_v2_total"] == 16
    assert results["summary"]["judge_n_items"] == 5
    assert results["blocked"] is False
    assert results_path.is_file()


def test_golden_v2_discovery_skipped_when_missing(monkeypatch):
    monkeypatch.setattr(
        eval_harness, "_discover_golden_v2", lambda: None
    )
    result = eval_harness._run_golden_v2_suite(get_tier("fast"), {})
    assert result["status"] == "skipped"
    assert result["available"] is False
    assert "not present" in result["reason"]


def test_cli_main_writes_results(tmp_path, capsys):
    data_dir = _write_dataset_dir(tmp_path)
    labels = _write_labels_csv(tmp_path / "labels.csv", count=4)
    results_path = tmp_path / "cli_results.json"
    cache_dir = tmp_path / "cli_cache"
    code = eval_harness.main(
        [
            "--tier",
            "fast",
            "--suites",
            "judge",
            "--no-compare-tiers",
            "--skip-real-judge-benchmark",
            "--benchmark-items",
            "2",
            "--benchmark-delay-ms",
            "1",
            "--labels",
            str(labels),
            "--dataset-path",
            str(data_dir),
            "--results",
            str(results_path),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert code == 0
    assert results_path.is_file()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["suites_ok"] == 1
    assert loaded["suites"]["judge"]["summary"]["n_items"] == 4
    assert loaded["summary"]["tier"] == "fast"
    output = capsys.readouterr().out
    assert "Verdict:" in output
    assert "Wrote" in output
    assert "Suite judge: ok" in output


def test_cli_unknown_suite_errors(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        eval_harness.main(
            [
                "--suites",
                "not_a_suite",
                "--no-compare-tiers",
                "--skip-real-judge-benchmark",
                "--results",
                str(tmp_path / "results.json"),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    assert "unknown suite" in str(excinfo.value)
