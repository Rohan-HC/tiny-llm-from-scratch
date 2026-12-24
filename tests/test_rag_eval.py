from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from tiny_llm.rag import Document, DocumentStore
from tiny_llm.rag_eval import (
    DEFAULT_RESULTS,
    build_parser,
    build_qa_set,
    main,
    ragas_style_metrics,
    retrieval_metrics,
    run_rag_evaluation,
)
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    OFFLINE_ENV_VAR,
    HashingEmbedder,
)

STORIES = [
    "Once upon a time a little girl named Lucy found a shiny red ball in the green garden while she was playing with her friends.",
    "A brave little dog named Max ran through the sunny park and chased a yellow butterfly around the tall trees.",
    "A clever robot named Bolt loved to bake warm chocolate cookies for all of his friends in the cozy kitchen.",
    "A tiny blue bird sang a happy song on the old oak branch while the morning sun rose over the quiet hills.",
    "A young boy named Sam built a wooden boat and sailed it across the calm lake with his smiling sister.",
]

METHODS = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")


def _write_val(path: Path, stories: list[str]) -> Path:
    path.write_text("<|endoftext|>".join(stories), encoding="utf-8")
    return path


def _store(stories: list[str] | None = None) -> DocumentStore:
    stories = STORIES if stories is None else stories
    return DocumentStore(
        [
            Document(f"story_{index:03d}", story)
            for index, story in enumerate(stories, start=1)
        ]
    )


# --- retrieval_metrics -----------------------------------------------------


def test_retrieval_metrics_perfect_hit():
    metrics = retrieval_metrics(["a", "b", "c"], ["a"], k=3)
    assert metrics == {
        "recall_at_k": 1.0,
        "mrr": 1.0,
        "ndcg_at_k": 1.0,
    }


def test_retrieval_metrics_hit_at_rank_two():
    metrics = retrieval_metrics(["x", "a", "y"], ["a"], k=3)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["ndcg_at_k"] == pytest.approx(1.0 / math.log2(3))


def test_retrieval_metrics_cutoff_at_k():
    metrics = retrieval_metrics(["x", "y", "a"], ["a"], k=2)
    assert metrics == {
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "ndcg_at_k": 0.0,
    }


def test_retrieval_metrics_multiple_relevant():
    metrics = retrieval_metrics(["a", "x", "b"], ["a", "b"], k=3)
    expected_ndcg = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(expected_ndcg)


def test_retrieval_metrics_partial_recall():
    metrics = retrieval_metrics(["a", "x", "y"], ["a", "b"], k=3)
    expected_ndcg = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert metrics["recall_at_k"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(expected_ndcg)


def test_retrieval_metrics_empty_and_zero_k():
    zeros = {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    assert retrieval_metrics([], ["a"], k=3) == zeros
    assert retrieval_metrics(["a"], [], k=3) == zeros
    assert retrieval_metrics(["a"], ["a"], k=0) == zeros
    assert retrieval_metrics([], [], k=3) == zeros


def test_retrieval_metrics_duplicates_do_not_double_count():
    metrics = retrieval_metrics(["a", "a", "b"], ["a", "b"], k=3)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(1.0)


# --- ragas_style_metrics ---------------------------------------------------


def test_ragas_style_metrics_relevant_context():
    embedder = HashingEmbedder(dim=256)
    question = "Which story mentions shiny red ball?"
    contexts = [
        "Once upon a time a little girl named Lucy found a shiny red ball in the green garden.",
        "A brave little dog named Max ran through the sunny park.",
    ]
    answer = "a little girl named Lucy found a shiny red ball in the green garden"
    metrics = ragas_style_metrics(question, answer, contexts, embedder)
    assert set(metrics) == {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    }
    assert metrics["faithfulness"] == pytest.approx(1.0)
    assert 0.0 < metrics["answer_relevancy"] <= 1.0
    assert metrics["context_precision"] == pytest.approx(0.5)
    assert metrics["context_recall"] == pytest.approx(1.0)


def test_ragas_style_metrics_missing_relevant_context():
    embedder = HashingEmbedder(dim=256)
    question = "Which story mentions shiny red ball?"
    contexts = ["A brave little dog named Max ran through the sunny park."]
    answer = "A brave little dog named Max ran through the sunny park."
    metrics = ragas_style_metrics(question, answer, contexts, embedder)
    assert metrics["faithfulness"] == pytest.approx(1.0)
    assert metrics["context_precision"] == pytest.approx(0.0)
    assert metrics["context_recall"] == pytest.approx(0.0)
    assert 0.0 <= metrics["answer_relevancy"] <= 1.0


def test_ragas_style_metrics_partial_faithfulness():
    embedder = HashingEmbedder(dim=256)
    question = "Which story mentions shiny red ball?"
    contexts = ["the shiny red ball rolled away"]
    answer = "the shiny red ball was blue"
    metrics = ragas_style_metrics(question, answer, contexts, embedder)
    assert metrics["faithfulness"] == pytest.approx(0.75)
    assert metrics["context_precision"] == pytest.approx(1.0)
    assert metrics["context_recall"] == pytest.approx(1.0)


def test_ragas_style_metrics_identical_question_and_answer():
    embedder = HashingEmbedder(dim=256)
    question = "Which story mentions shiny red ball?"
    metrics = ragas_style_metrics(
        question, question, [question], embedder
    )
    assert metrics["faithfulness"] == pytest.approx(1.0)
    assert metrics["answer_relevancy"] == pytest.approx(1.0)
    assert metrics["context_precision"] == pytest.approx(1.0)
    assert metrics["context_recall"] == pytest.approx(1.0)


def test_ragas_style_metrics_clamped_and_empty_contexts():
    embedder = HashingEmbedder(dim=256)
    question = "Which story mentions shiny red ball?"
    metrics = ragas_style_metrics(
        question, "zebra quantum xylophone", ["nothing here"], embedder
    )
    assert metrics["faithfulness"] == pytest.approx(0.0)
    assert 0.0 <= metrics["answer_relevancy"] <= 1.0
    assert metrics["context_precision"] == pytest.approx(0.0)
    assert metrics["context_recall"] == pytest.approx(0.0)
    empty = ragas_style_metrics(question, "shiny red ball", [], embedder)
    assert empty["faithfulness"] == pytest.approx(0.0)
    assert empty["context_precision"] == pytest.approx(0.0)
    assert empty["context_recall"] == pytest.approx(0.0)
    assert 0.0 <= empty["answer_relevancy"] <= 1.0
    blank = ragas_style_metrics(
        question, "", ["shiny red ball"], embedder
    )
    assert blank["faithfulness"] == pytest.approx(0.0)
    assert blank["answer_relevancy"] == pytest.approx(0.0)


def test_ragas_style_metrics_fallback_without_mentions_phrase():
    embedder = HashingEmbedder(dim=256)
    question = "What did Lucy find in the garden?"
    contexts = [
        "Lucy found a shiny red ball in the garden.",
        "A dog ran in the park.",
    ]
    answer = "Lucy found a shiny red ball in the garden."
    metrics = ragas_style_metrics(question, answer, contexts, embedder)
    assert metrics["faithfulness"] == pytest.approx(1.0)
    assert metrics["context_precision"] == pytest.approx(0.5)
    assert metrics["context_recall"] == pytest.approx(1.0)


# --- build_qa_set ----------------------------------------------------------


def test_build_qa_set_is_deterministic_and_grounded():
    store = _store()
    qa_set = build_qa_set(store, num_questions=5, seed=1337)
    assert len(qa_set) == 5
    for item in qa_set:
        assert set(item) == {"question", "relevant_doc_ids", "answer"}
        assert item["question"].startswith("Which story mentions ")
        assert item["question"].endswith("?")
        assert len(item["relevant_doc_ids"]) == 1
        doc_id = item["relevant_doc_ids"][0]
        assert doc_id in store
        document = store.get(doc_id)
        assert item["answer"]
        assert item["answer"] in document.text
        phrase = item["question"][len("Which story mentions ") : -1]
        phrase_words = phrase.lower().split()
        assert phrase_words
        assert all(word in item["answer"].lower() for word in phrase_words)
    assert build_qa_set(store, num_questions=5, seed=1337) == qa_set
    assert build_qa_set(store, num_questions=5, seed=7) != qa_set


def test_build_qa_set_phrases_are_distinctive():
    store = _store()
    qa_set = build_qa_set(store, num_questions=5, seed=1337)
    for item in qa_set:
        phrase = item["question"][len("Which story mentions ") : -1]
        relevant = item["relevant_doc_ids"][0]
        for document in store.documents:
            if document.doc_id == relevant:
                continue
            assert phrase.lower() not in document.text.lower()


def test_build_qa_set_more_questions_than_docs():
    store = _store()
    qa_set = build_qa_set(store, num_questions=8, seed=1337)
    assert len(qa_set) == 8
    for item in qa_set:
        assert item["relevant_doc_ids"][0] in store
        assert item["answer"] in store.get(item["relevant_doc_ids"][0]).text


def test_build_qa_set_empty_store_and_zero_questions():
    assert build_qa_set(DocumentStore([]), num_questions=5) == []
    assert build_qa_set(_store(), num_questions=0) == []
    assert build_qa_set(_store(), num_questions=-1) == []


# --- run_rag_evaluation ----------------------------------------------------


def test_run_rag_evaluation_offline_schema(tmp_path, monkeypatch):
    monkeypatch.delenv(OFFLINE_ENV_VAR, raising=False)
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "reports" / "phase8_rag_results.json"
    results = run_rag_evaluation(
        corpus_source=val,
        max_docs=5,
        corpus_dir=tmp_path / "corpus",
        top_k=2,
        num_questions=5,
        seed=1337,
        results_path=results_path,
        use_models=False,
    )
    assert OFFLINE_ENV_VAR not in os.environ
    assert set(results) == {
        "config",
        "retrieval",
        "ragas_style",
        "latency_ms",
        "summary",
    }
    config = results["config"]
    assert set(config) == {
        "corpus_source",
        "max_docs",
        "embedding_model",
        "embedding_backend",
        "reranker_model",
        "reranker_backend",
        "vector_store",
        "top_k",
        "num_questions",
        "seed",
    }
    assert config["corpus_source"] == str(val)
    assert config["max_docs"] == 5
    assert config["embedding_model"] == DEFAULT_EMBEDDING_MODEL
    assert config["embedding_backend"] == "hashing_fallback"
    assert config["reranker_model"] == DEFAULT_RERANKER_MODEL
    assert config["reranker_backend"] == "lexical_fallback"
    assert config["vector_store"] == "chromadb"
    assert config["top_k"] == 2
    assert config["num_questions"] == 5
    assert config["seed"] == 1337
    assert set(results["retrieval"]) == set(METHODS)
    for method in METHODS:
        metrics = results["retrieval"][method]
        assert set(metrics) == {"recall_at_k", "mrr", "ndcg_at_k"}
        for value in metrics.values():
            assert 0.0 <= value <= 1.0
    ragas = results["ragas_style"]
    assert set(ragas) == {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "n",
    }
    assert ragas["n"] == 5
    for key in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ):
        assert 0.0 <= ragas[key] <= 1.0
    assert set(results["latency_ms"]) == set(METHODS)
    for value in results["latency_ms"].values():
        assert value >= 0.0
    summary = results["summary"]
    assert set(summary) == {
        "best_retriever",
        "best_recall_at_k",
        "best_mrr",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    }
    assert summary["best_retriever"] in METHODS
    best = results["retrieval"][summary["best_retriever"]]
    assert summary["best_recall_at_k"] == pytest.approx(best["recall_at_k"])
    assert summary["best_mrr"] == pytest.approx(best["mrr"])
    for key in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ):
        assert summary[key] == pytest.approx(ragas[key])
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results


def test_run_rag_evaluation_is_deterministic(tmp_path):
    val = _write_val(tmp_path / "val.txt", STORIES)
    first = run_rag_evaluation(
        corpus_source=val,
        max_docs=5,
        corpus_dir=tmp_path / "corpus_a",
        top_k=2,
        num_questions=5,
        seed=1337,
        results_path=tmp_path / "a.json",
        use_models=False,
    )
    second = run_rag_evaluation(
        corpus_source=val,
        max_docs=5,
        corpus_dir=tmp_path / "corpus_b",
        top_k=2,
        num_questions=5,
        seed=1337,
        results_path=tmp_path / "b.json",
        use_models=False,
    )
    assert first["retrieval"] == second["retrieval"]
    assert first["ragas_style"] == second["ragas_style"]
    assert first["summary"] == second["summary"]
    assert first["config"] == second["config"]


def test_run_rag_evaluation_empty_corpus(tmp_path):
    val = _write_val(tmp_path / "empty.txt", [])
    results = run_rag_evaluation(
        corpus_source=val,
        max_docs=5,
        corpus_dir=tmp_path / "corpus",
        top_k=2,
        num_questions=5,
        seed=1337,
        results_path=tmp_path / "empty.json",
        use_models=False,
    )
    assert results["ragas_style"]["n"] == 0
    for method in METHODS:
        assert results["retrieval"][method] == {
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
        }
        assert results["latency_ms"][method] == 0.0
    for key in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ):
        assert results["ragas_style"][key] == 0.0
        assert results["summary"][key] == 0.0
    assert results["summary"]["best_recall_at_k"] == 0.0
    assert results["summary"]["best_mrr"] == 0.0


def test_run_rag_evaluation_restores_offline_env(tmp_path, monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "0")
    val = _write_val(tmp_path / "val.txt", STORIES)
    run_rag_evaluation(
        corpus_source=val,
        max_docs=3,
        corpus_dir=tmp_path / "corpus",
        top_k=2,
        num_questions=2,
        seed=1337,
        results_path=tmp_path / "results.json",
        use_models=False,
    )
    assert os.environ[OFFLINE_ENV_VAR] == "0"


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.corpus_source == "data/cleaned/val.txt"
    assert args.max_docs == 40
    assert args.corpus_dir == "data/phase7/corpus"
    assert args.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert args.reranker_model == DEFAULT_RERANKER_MODEL
    assert args.device == "auto"
    assert args.top_k == 3
    assert args.num_questions == 20
    assert args.seed == 1337
    assert args.results == DEFAULT_RESULTS
    assert args.no_models is False


def test_main_no_models_writes_results(tmp_path, capsys):
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "out" / "rag_results.json"
    code = main(
        [
            "--corpus-source",
            str(val),
            "--max-docs",
            "5",
            "--corpus-dir",
            str(tmp_path / "corpus"),
            "--top-k",
            "2",
            "--num-questions",
            "5",
            "--seed",
            "1337",
            "--results",
            str(results_path),
            "--no-models",
        ]
    )
    assert code == 0
    assert results_path.exists()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["config"]["embedding_backend"] == "hashing_fallback"
    assert data["config"]["reranker_backend"] == "lexical_fallback"
    assert data["ragas_style"]["n"] == 5
    output = capsys.readouterr().out
    assert "hashing_fallback" in output
    assert "lexical_fallback" in output
    assert "best retriever:" in output
    assert "ragas-style:" in output
    assert str(results_path) in output


def test_main_passes_cli_flags(monkeypatch, tmp_path, capsys):
    captured: dict = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "config": {
                "embedding_backend": "hashing_fallback",
                "embedding_model": "em",
                "reranker_backend": "lexical_fallback",
                "reranker_model": "rm",
                "num_questions": 3,
                "top_k": 2,
                "seed": 7,
            },
            "retrieval": {
                method: {
                    "recall_at_k": 0.0,
                    "mrr": 0.0,
                    "ndcg_at_k": 0.0,
                }
                for method in METHODS
            },
            "ragas_style": {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
                "n": 3,
            },
            "latency_ms": {method: 0.0 for method in METHODS},
            "summary": {
                "best_retriever": "bm25",
                "best_recall_at_k": 0.0,
                "best_mrr": 0.0,
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
            },
        }

    monkeypatch.setattr("tiny_llm.rag_eval.run_rag_evaluation", fake_run)
    results_path = tmp_path / "r.json"
    code = main(
        [
            "--corpus-source",
            "x.txt",
            "--max-docs",
            "4",
            "--corpus-dir",
            "c",
            "--embedding-model",
            "em",
            "--reranker-model",
            "rm",
            "--device",
            "cpu",
            "--top-k",
            "2",
            "--num-questions",
            "3",
            "--seed",
            "7",
            "--results",
            str(results_path),
            "--no-models",
        ]
    )
    assert code == 0
    assert captured == {
        "corpus_source": "x.txt",
        "max_docs": 4,
        "corpus_dir": "c",
        "embedding_model": "em",
        "reranker_model": "rm",
        "device": "cpu",
        "top_k": 2,
        "num_questions": 3,
        "seed": 7,
        "results_path": str(results_path),
        "use_models": False,
    }
    assert str(results_path) in capsys.readouterr().out
