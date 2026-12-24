"""Tests for the Phase 10 cross-session memory evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tiny_llm.memory_eval import (
    DISTRACTOR_FACTS,
    EXTRA_DISTRACTORS,
    QUERIES,
    TARGET_FACTS,
    CrossSessionMemory,
    MemoryRecord,
    evaluate_queries,
    main,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_cross_session_eval,
    run_forgetting_curve,
    run_memory_eval,
)
from tiny_llm.rag_v2 import HashingEmbedder


class _DictEmbedder:
    """Maps exact texts to fixed vectors; unknown texts hash to a fallback."""

    backend = "fake"

    def __init__(self, mapping: dict[str, list[float]], dim: int = 3) -> None:
        self.mapping = {
            str(text): np.asarray(vector, dtype=np.float32)
            for text, vector in mapping.items()
        }
        self.dim = int(dim)
        self._fallback = HashingEmbedder(dim=self.dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = self.mapping.get(str(text))
            if vector is None:
                vector = self._fallback.embed([str(text)])[0]
            norm = float(np.linalg.norm(vector))
            if norm > 0.0:
                vector = vector / norm
            rows.append(vector.astype(np.float32))
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(rows).astype(np.float32)


def test_precision_recall_mrr():
    assert precision_at_k(["a", "b", "c"], ["b"], 3) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "b", "c"], ["b"], 3) == pytest.approx(1.0)
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == pytest.approx(0.5)
    assert precision_at_k(["a", "b", "c"], ["a", "b"], 3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "b", "c"], ["a", "b"], 3) == pytest.approx(1.0)
    assert reciprocal_rank(["a", "b", "c"], ["a", "b"]) == pytest.approx(1.0)
    assert precision_at_k(["a"], ["b"], 3) == 0.0
    assert recall_at_k(["a"], ["b"], 3) == 0.0
    assert reciprocal_rank(["a"], ["b"]) == 0.0
    assert precision_at_k(["a"], ["a"], 0) == 0.0
    assert recall_at_k(["a"], ["a"], 0) == 0.0
    assert recall_at_k(["a"], [], 3) == 0.0


def test_memory_record_to_dict():
    record = MemoryRecord(
        memory_id="mem_0001",
        text="The user likes tea.",
        session=2,
        category="drink",
        fact_id="fact_01",
        created_at=1.5,
        metadata={"kind": "target"},
    )
    payload = record.to_dict()
    assert payload["memory_id"] == "mem_0001"
    assert payload["session"] == 2
    assert payload["fact_id"] == "fact_01"
    assert payload["metadata"] == {"kind": "target"}


def test_cross_session_memory_search_and_persistence(tmp_path):
    mapping = {
        "The user adopted a golden retriever puppy named Max in October.": [1.0, 0.0, 0.0],
        "The user's neighbor adopted a beagle puppy named Bella in June.": [0.2, 0.2, 0.9],
        "The user's cat, Luna, is a gray tabby.": [0.0, 1.0, 0.0],
        "When did the user get their new dog?": [1.0, 0.0, 0.0],
        "Describe the pet feline.": [0.0, 1.0, 0.0],
        "What pets does the user have?": [0.7, 0.7, 0.0],
    }
    embedder = _DictEmbedder(mapping, dim=3)
    path = tmp_path / "nested" / "memory.json"
    memory = CrossSessionMemory(embedder=embedder, path=path)
    dog = memory.add(
        "The user adopted a golden retriever puppy named Max in October.",
        session=0,
        category="pet",
        fact_id="fact_01",
        metadata={"kind": "target"},
    )
    distractor = memory.add(
        "The user's neighbor adopted a beagle puppy named Bella in June.",
        session=1,
        category="pet",
        fact_id="dist_01",
        metadata={"kind": "distractor"},
    )
    cat = memory.add(
        "The user's cat, Luna, is a gray tabby.",
        session=2,
        category="pet",
        fact_id="fact_07",
        metadata={"kind": "target"},
    )
    assert len(memory) == 3
    assert memory.backend == "fake"
    assert path.exists()

    semantic = memory.search_semantic("When did the user get their new dog?", k=2)
    assert semantic[0][0].fact_id == "fact_01"
    assert semantic[0][1] > semantic[1][1]
    assert memory.search("When did the user get their new dog?", k=1) == [dog]
    keyword = memory.search_keyword("golden retriever Max", k=2)
    assert keyword[0][0].fact_id == "fact_01"
    hybrid = memory.search_hybrid("Describe the pet feline.", k=2)
    assert hybrid[0][0].fact_id == "fact_07"
    assert memory.search("Describe the pet feline.", k=1, method="hybrid") == [cat]
    with pytest.raises(ValueError):
        memory.search("query", method="unknown")
    assert memory.search_semantic("query", k=0) == []
    assert memory.search_keyword("the and of", k=2) == []

    decay_mapping = {
        "Old fact about the user.": [1.0, 0.0, 0.0],
        "New fact about the user.": [1.0, 0.0, 0.0],
        "Tell me about the user.": [1.0, 0.0, 0.0],
    }
    decay_memory = CrossSessionMemory(
        embedder=_DictEmbedder(decay_mapping, dim=3)
    )
    decay_memory.add("Old fact about the user.", session=0, fact_id="old")
    decay_memory.add("New fact about the user.", session=5, fact_id="new")
    decayed = decay_memory.search_semantic(
        "Tell me about the user.",
        k=2,
        now_session=5,
        decay_rate=1.0,
    )
    assert decayed[0][0].fact_id == "new"
    assert decayed[1][0].fact_id == "old"

    reloaded = CrossSessionMemory(embedder=embedder, path=path)
    assert len(reloaded) == 3
    assert [record.fact_id for record in reloaded.all()] == [
        "fact_01",
        "dist_01",
        "fact_07",
    ]
    assert reloaded.all()[0].metadata == {"kind": "target"}
    assert reloaded.search("Describe the pet feline.", k=1) == [cat]
    reloaded.clear()
    assert len(CrossSessionMemory(embedder=embedder, path=path)) == 0


def test_evaluate_queries_with_fake_memory():
    mapping = {
        "The user adopted a golden retriever puppy named Max in October.": [1.0, 0.0, 0.0],
        "The user's neighbor adopted a beagle puppy named Bella in June.": [0.2, 0.2, 0.9],
        "The user's cat, Luna, is a gray tabby.": [0.0, 1.0, 0.0],
        "When did the user get their new dog?": [1.0, 0.0, 0.0],
        "Describe the pet feline.": [0.0, 1.0, 0.0],
        "What pets does the user have?": [0.7, 0.7, 0.0],
    }
    embedder = _DictEmbedder(mapping, dim=3)
    memory = CrossSessionMemory(embedder=embedder)
    memory.add(
        "The user adopted a golden retriever puppy named Max in October.",
        session=0,
        fact_id="fact_01",
    )
    memory.add(
        "The user's neighbor adopted a beagle puppy named Bella in June.",
        session=0,
        fact_id="dist_01",
    )
    memory.add(
        "The user's cat, Luna, is a gray tabby.",
        session=0,
        fact_id="fact_07",
    )
    queries = [
        {
            "id": "q_01",
            "query": "When did the user get their new dog?",
            "target_ids": ["fact_01"],
        },
        {
            "id": "q_07",
            "query": "Describe the pet feline.",
            "target_ids": ["fact_07"],
        },
        {
            "id": "q_20",
            "query": "What pets does the user have?",
            "target_ids": ["fact_01", "fact_07"],
        },
    ]
    semantic = evaluate_queries(memory, queries, k=2, method="semantic")
    assert semantic["num_queries"] == 3
    assert semantic["recall_at_k"] == pytest.approx(1.0)
    assert semantic["mrr"] == pytest.approx(1.0)
    assert semantic["hit_rate_at_k"] == pytest.approx(1.0)
    assert semantic["precision_at_k"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert len(semantic["per_query"]) == 3
    assert semantic["per_query"][2]["target_ids"] == ["fact_01", "fact_07"]

    keyword = evaluate_queries(memory, queries, k=2, method="keyword")
    assert 0.0 <= keyword["recall_at_k"] <= 1.0
    hybrid = evaluate_queries(memory, queries, k=2, method="hybrid")
    assert hybrid["recall_at_k"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        evaluate_queries(memory, queries, k=2, method="unknown")


def test_run_cross_session_eval_with_hashing_embedder(tmp_path):
    embedder = HashingEmbedder(dim=128)
    store_path = tmp_path / "store.json"
    result = run_cross_session_eval(
        embedder=embedder, k=3, seed=1337, store_path=store_path
    )
    assert store_path.exists()
    assert result["num_target_facts"] == len(TARGET_FACTS) == 20
    assert result["num_distractors"] == len(DISTRACTOR_FACTS) == 20
    assert result["num_queries"] == len(QUERIES) == 20
    assert result["k"] == 3
    assert result["embedder_backend"] == "hashing"
    assert result["persistence_ok"] is True
    assert len(result["persistence_checks"]) == 3
    assert all(check["ok"] for check in result["persistence_checks"])
    assert len(result["sessions"]) == 3
    assert result["sessions"][-1]["total_items"] == 40
    assert set(result["methods"]) == {
        "keyword",
        "semantic",
        "hybrid",
        "semantic_decay",
    }
    for method, metrics in result["methods"].items():
        assert metrics["num_queries"] == 20
        assert 0.0 <= metrics["precision_at_k"] <= 1.0
        assert 0.0 <= metrics["recall_at_k"] <= 1.0
        assert 0.0 <= metrics["mrr"] <= 1.0
        assert 0.0 <= metrics["hit_rate_at_k"] <= 1.0
        assert len(metrics["per_query"]) == 20
    assert len(result["queries"]) == 20


def test_run_forgetting_curve_with_hashing_embedder():
    embedder = HashingEmbedder(dim=128)
    result = run_forgetting_curve(
        embedder=embedder,
        k=3,
        delays=(0, 1, 2),
        decay_rates=(0.0, 0.1),
    )
    assert result["delays"] == [0, 1, 2]
    assert result["decay_rates"] == [0.0, 0.1]
    assert result["num_facts"] == 12
    assert result["num_queries"] == 12
    assert set(result["by_decay_rate"]) == {"0.0", "0.1"}
    for rate_key in ("0.0", "0.1"):
        block = result["by_decay_rate"][rate_key]
        assert len(block["curve"]) == 3
        assert [point["delay"] for point in block["curve"]] == [0, 1, 2]
        assert block["curve"][0]["num_items"] == 32
        assert block["curve"][-1]["num_items"] == 40
        for point in block["curve"]:
            assert 0.0 <= point["recall_at_k"] <= 1.0
            assert 0.0 <= point["precision_at_k"] <= 1.0
            assert 0.0 <= point["mrr"] <= 1.0
        assert "half_life_sessions" in block
        assert "retention_ratio" in block
    assert (
        result["by_decay_rate"]["0.1"]["curve"][-1]["recall_at_k"]
        <= result["by_decay_rate"]["0.0"]["curve"][-1]["recall_at_k"] + 1e-9
    )


def test_run_memory_eval_offline_and_deterministic(tmp_path):
    results_path = tmp_path / "memory.json"
    results = run_memory_eval(
        results_path=results_path,
        seed=1337,
        k=3,
        use_models=False,
        device="cpu",
        decay_rate=0.1,
        delays=(0, 1, 2),
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    summary = results["summary"]
    assert summary["num_target_facts"] == 20
    assert summary["num_distractors"] == 20
    assert summary["num_queries"] == 20
    assert summary["k"] == 3
    assert summary["embedder_backend"] == "hashing_fallback"
    assert summary["persistence_ok"] is True
    assert summary["persistence_reloads"] == 3
    for prefix in ("keyword", "semantic", "hybrid", "semantic_decay"):
        assert 0.0 <= summary[f"{prefix}_precision_at_k"] <= 1.0
        assert 0.0 <= summary[f"{prefix}_recall_at_k"] <= 1.0
        assert 0.0 <= summary[f"{prefix}_mrr"] <= 1.0
    assert summary["forgetting_headline_decay_rate"] == pytest.approx(0.1)
    assert 0.0 <= summary["forgetting_initial_recall"] <= 1.0
    assert 0.0 <= summary["forgetting_final_recall"] <= 1.0
    assert results["forgetting_curve"]["delays"] == [0, 1, 2]
    assert results["config"]["use_models"] is False
    assert results["caveats"]

    second_path = tmp_path / "memory_2.json"
    second = run_memory_eval(
        results_path=second_path,
        seed=1337,
        k=3,
        use_models=False,
        device="cpu",
        decay_rate=0.1,
        delays=(0, 1, 2),
    )
    assert second["summary"] == results["summary"]
    for method in ("keyword", "semantic", "hybrid", "semantic_decay"):
        assert (
            second["cross_session"]["methods"][method]["recall_at_k"]
            == results["cross_session"]["methods"][method]["recall_at_k"]
        )
        assert (
            second["cross_session"]["methods"][method]["mrr"]
            == results["cross_session"]["methods"][method]["mrr"]
        )


def test_main_cli_tiny(tmp_path):
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--results", str(results_path),
            "--no-models",
            "--delays", "0,1",
            "--k", "3",
            "--seed", "1337",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["embedder_backend"] == "hashing_fallback"
    assert loaded["forgetting_curve"]["delays"] == [0, 1]
