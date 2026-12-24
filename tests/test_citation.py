from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from tiny_llm.citation import (
    Claim,
    CitedAnswer,
    CitationVerifier,
    FABRICATED_CLAIMS,
    UNANSWERABLE_QUESTIONS,
    build_parser,
    build_unanswerable_questions,
    lexical_overlap,
    main,
    run_citation_evaluation,
    select_threshold,
    split_claims,
    sweep_thresholds,
)
from tiny_llm.rag import SearchResult
from tiny_llm.rag_advanced import Chunk
from tiny_llm.rag_v2 import OFFLINE_ENV_VAR, HashingEmbedder, Reranker

STORIES = [
    "Once upon a time a little girl named Lucy found a shiny red ball in the green garden while she was playing with her friends.",
    "A brave little dog named Max ran through the sunny park and chased a yellow butterfly around the tall trees.",
    "A clever robot named Bolt loved to bake warm chocolate cookies for all of his friends in the cozy kitchen.",
    "A tiny blue bird sang a happy song on the old oak branch while the morning sun rose over the quiet hills.",
    "A young boy named Sam built a wooden boat and sailed it across the calm lake with his smiling sister.",
    "A little cat named Mia found a purple box in the cold attic and shared the toys inside with her brother.",
]

CHUNKS = {
    "c1": "A little girl named Lucy found a shiny red ball in the green garden.",
    "c2": "A brave little dog named Max ran through the sunny park.",
    "c3": "A clever robot named Bolt baked warm chocolate cookies in the kitchen.",
}


def _write_val(path: Path, stories: list[str]) -> Path:
    path.write_text("<|endoftext|>".join(stories), encoding="utf-8")
    return path


class FixedReranker:
    backend = "cross_encoder"

    def __init__(self, score: float) -> None:
        self.score = float(score)

    def rerank(self, query, results, top_k=None):
        ranked = [
            SearchResult(
                doc_id=result.doc_id,
                score=self.score,
                text=result.text,
                source=result.source,
            )
            for result in results
        ]
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


def _offline_verifier(monkeypatch, threshold: float = 0.5) -> CitationVerifier:
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    return CitationVerifier(
        embedder=HashingEmbedder(dim=128),
        reranker=Reranker(),
        support_threshold=threshold,
    )


# --- claim splitting and lexical overlap -----------------------------------


def test_split_claims_sentences_and_lines():
    assert split_claims("The girl found a ball. The dog ran!") == [
        "The girl found a ball.",
        "The dog ran!",
    ]
    assert split_claims("No punctuation here") == ["No punctuation here"]
    assert split_claims("First line\nSecond line.") == [
        "First line",
        "Second line.",
    ]
    assert split_claims("") == []
    assert split_claims("   \n  ") == []
    assert split_claims("Can we play with you?") == ["Can we play with you?"]


def test_lexical_overlap_stems_and_stopwords():
    assert lexical_overlap(
        "The girl found a shiny red ball.",
        "A little girl found a shiny red ball in the garden.",
    ) == pytest.approx(1.0)
    assert lexical_overlap(
        "The girl found a shiny red ball.",
        "A brave dog ran through the sunny park.",
    ) == pytest.approx(0.0)
    assert lexical_overlap(
        "The girl found a shiny red ball.",
        "A little girl discovered a bright crimson sphere.",
    ) == pytest.approx(0.2)
    assert lexical_overlap("sharing is better", "they share the toys") > 0.0
    assert lexical_overlap("", "anything") == 0.0
    assert lexical_overlap("the and of", "the and of") == 0.0


# --- citation verification -------------------------------------------------


def test_score_pair_offline_fallback(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    assert verifier.backend == {
        "embedder": "hashing",
        "reranker": "lexical_fallback",
    }
    assert "lexical reranker fallback" in verifier.method
    relevant = verifier.score_pair(
        "The girl found a shiny red ball.",
        "A little girl named Lucy found a shiny red ball in the garden.",
    )
    unrelated = verifier.score_pair(
        "The girl found a shiny red ball.",
        "A brave dog ran through the sunny park.",
    )
    assert relevant["cross_encoder_score"] is None
    assert relevant["cross_encoder_raw"] is None
    assert relevant["lexical_overlap"] == pytest.approx(1.0)
    assert 0.0 <= relevant["embedding_similarity"] <= 1.0
    assert relevant["score"] == pytest.approx(
        0.55 * relevant["embedding_similarity"]
        + 0.45 * relevant["lexical_overlap"]
    )
    assert relevant["score"] > unrelated["score"]
    assert relevant["score"] >= 0.5
    assert unrelated["score"] < 0.5
    empty = verifier.score_pair("", "text")
    assert empty["score"] == 0.0
    assert empty["lexical_overlap"] == 0.0
    assert empty["embedding_similarity"] == 0.0
    assert verifier.score_pair("text", "")["score"] == 0.0


def test_score_pair_cross_encoder_formula(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    verifier = CitationVerifier(
        embedder=HashingEmbedder(dim=128),
        reranker=FixedReranker(2.0),
        support_threshold=0.5,
    )
    assert verifier.backend["reranker"] == "cross_encoder"
    assert "sigmoid" in verifier.method
    scored = verifier.score_pair(
        "The girl found a shiny red ball.",
        "A little girl named Lucy found a shiny red ball in the garden.",
    )
    expected_ce = 1.0 / (1.0 + math.exp(-2.0))
    assert scored["cross_encoder_raw"] == pytest.approx(2.0)
    assert scored["cross_encoder_score"] == pytest.approx(expected_ce)
    assert scored["score"] == pytest.approx(
        0.60 * expected_ce
        + 0.25 * scored["embedding_similarity"]
        + 0.15 * scored["lexical_overlap"]
    )
    assert scored["score"] >= 0.5


def test_verify_supported_and_wrong_citations(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    supported = verifier.verify(
        CitedAnswer(
            text="Lucy found a shiny red ball.", citation_ids=["c1"]
        ),
        CHUNKS,
    )
    assert supported.all_supported is True
    assert supported.claim_support_rate == pytest.approx(1.0)
    assert supported.citation_support_rate == pytest.approx(1.0)
    assert supported.unsupported_citations == []
    assert supported.unsupported_claims == []
    assert supported.mean_score >= 0.5
    assert supported.min_score >= 0.5
    assert supported.support_threshold == pytest.approx(0.5)
    assert supported.claims == ["Lucy found a shiny red ball."]
    assert len(supported.verdicts) == 1
    assert supported.verdicts[0].citation_id == "c1"
    assert supported.verdicts[0].supported is True
    assert supported.verdicts[0].reason == ""

    wrong = verifier.verify(
        CitedAnswer(
            text="Lucy found a shiny red ball.", citation_ids=["c2"]
        ),
        CHUNKS,
    )
    assert wrong.all_supported is False
    assert wrong.claim_support_rate == pytest.approx(0.0)
    assert wrong.citation_support_rate == pytest.approx(0.0)
    assert wrong.unsupported_claims == ["Lucy found a shiny red ball."]
    assert len(wrong.unsupported_citations) == 1
    assert wrong.unsupported_citations[0]["citation_id"] == "c2"
    assert wrong.unsupported_citations[0]["reason"] == "low_entailment"
    assert wrong.verdicts[0].supported is False


def test_verify_missing_chunk_and_missing_citation(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    missing = verifier.verify(
        CitedAnswer(text="Lucy found a ball.", citation_ids=["ghost"]),
        CHUNKS,
    )
    assert missing.all_supported is False
    assert missing.verdicts[0].reason == "missing_chunk"
    assert missing.verdicts[0].score == 0.0
    assert missing.unsupported_citations[0]["reason"] == "missing_chunk"
    no_citation = verifier.verify(
        CitedAnswer(
            text="Lucy found a ball.",
            claims=[Claim("Lucy found a ball.", [])],
        ),
        CHUNKS,
    )
    assert no_citation.all_supported is False
    assert no_citation.verdicts == []
    assert no_citation.unsupported_claims == ["Lucy found a ball."]
    assert no_citation.unsupported_citations[0]["reason"] == "no_citation"
    assert no_citation.claim_support_rate == pytest.approx(0.0)
    assert no_citation.citation_support_rate == pytest.approx(0.0)
    empty = verifier.verify("", CHUNKS)
    assert empty.claims == []
    assert empty.all_supported is False
    assert empty.claim_support_rate == 0.0
    assert empty.citation_support_rate == 0.0


def test_verify_plain_string_and_multiple_citations(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    only_relevant = verifier.verify(
        "Lucy found a shiny red ball.", {"c1": CHUNKS["c1"]}
    )
    assert only_relevant.all_supported is True
    both = verifier.verify(
        "Lucy found a shiny red ball.", {"c1": CHUNKS["c1"], "c2": CHUNKS["c2"]}
    )
    assert both.claim_support_rate == pytest.approx(1.0)
    assert both.citation_support_rate == pytest.approx(0.5)
    assert both.all_supported is False
    assert len(both.verdicts) == 2
    assert both.unsupported_citations[0]["citation_id"] == "c2"
    list_chunks = [
        Chunk("c1", "d1", "d1.pdf", "family", CHUNKS["c1"]),
        Chunk("c2", "d2", "d2.pdf", "animals", CHUNKS["c2"]),
    ]
    from_list = verifier.verify(
        CitedAnswer(text="Lucy found a shiny red ball.", citation_ids=["c1"]),
        list_chunks,
    )
    assert from_list.all_supported is True
    tuple_chunks = [("c1", CHUNKS["c1"])]
    from_tuples = verifier.verify(
        CitedAnswer(text="Lucy found a shiny red ball.", citation_ids=["c1"]),
        tuple_chunks,
    )
    assert from_tuples.all_supported is True


def test_verify_multi_claim_mixed_and_serialization(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    fabricated = "The dog drove a red car to the moon."
    result = verifier.verify(
        CitedAnswer(
            text=f"Lucy found a shiny red ball. {fabricated}",
            claims=[
                Claim("Lucy found a shiny red ball.", ["c1"]),
                Claim(fabricated, ["c1"]),
            ],
        ),
        CHUNKS,
    )
    assert result.claim_support_rate == pytest.approx(0.5)
    assert result.citation_support_rate == pytest.approx(0.5)
    assert result.all_supported is False
    assert result.unsupported_claims == [fabricated]
    assert len(result.unsupported_citations) == 1
    assert result.unsupported_citations[0]["claim"] == fabricated
    payload = result.to_dict()
    assert payload["claims"] == ["Lucy found a shiny red ball.", fabricated]
    assert len(payload["verdicts"]) == 2
    assert json.loads(json.dumps(payload)) == payload
    plain = verifier.verify(
        f"Lucy found a shiny red ball. {fabricated}",
        {"c1": CHUNKS["c1"]},
    )
    assert len(plain.claims) == 2
    assert plain.claim_support_rate == pytest.approx(0.5)
    assert plain.all_supported is False


def test_verify_claims_against_chunks_picks_best(monkeypatch):
    verifier = _offline_verifier(monkeypatch)
    result = verifier.verify_claims_against_chunks(
        "Lucy found a shiny red ball.", CHUNKS
    )
    assert result.all_supported is True
    assert result.verdicts[0].citation_id == "c1"
    assert result.verdicts[0].supported is True
    empty = verifier.verify_claims_against_chunks("Lucy found a ball.", {})
    assert empty.all_supported is False
    assert empty.unsupported_citations[0]["reason"] == "no_citation"
    multi = verifier.verify_claims_against_chunks(
        "Lucy found a shiny red ball. Max ran through the park.", CHUNKS
    )
    assert multi.claim_support_rate == pytest.approx(1.0)
    assert [verdict.citation_id for verdict in multi.verdicts] == ["c1", "c2"]


# --- abstention ------------------------------------------------------------


def test_build_unanswerable_questions():
    items = build_unanswerable_questions()
    assert len(items) == 10
    assert len(UNANSWERABLE_QUESTIONS) >= 10
    assert len({item["question"] for item in items}) == 10
    for item in items:
        assert item["question"].endswith("?")
        assert item["question_type"] == "unanswerable"
        assert item["answer"] == ""
        assert item["answer_keywords"] == []
        assert item["relevant_chunk_ids"] == []
    assert len(build_unanswerable_questions(4)) == 4
    assert build_unanswerable_questions(0) == []
    assert build_unanswerable_questions(-1) == []
    assert len(FABRICATED_CLAIMS) == 10


def _abstention_records() -> list[dict]:
    return [
        {
            "is_answerable": True,
            "correct": True,
            "scores": {"combined_score": 0.9},
        },
        {
            "is_answerable": True,
            "correct": False,
            "scores": {"combined_score": 0.8},
        },
        {
            "is_answerable": True,
            "correct": True,
            "scores": {"combined_score": 0.4},
        },
        {
            "is_answerable": False,
            "correct": False,
            "scores": {"combined_score": 0.7},
        },
        {
            "is_answerable": False,
            "correct": False,
            "scores": {"combined_score": 0.2},
        },
    ]


def test_sweep_thresholds_math():
    records = _abstention_records()
    curve = sweep_thresholds(
        records, "combined_score", [0.0, 0.5, 0.85, 1.0]
    )
    assert len(curve) == 4
    by_threshold = {point["threshold"]: point for point in curve}
    at_zero = by_threshold[0.0]
    assert at_zero["n_answered"] == 5
    assert at_zero["n_correct"] == 2
    assert at_zero["coverage"] == pytest.approx(1.0)
    assert at_zero["accuracy_on_answered"] == pytest.approx(0.4)
    assert at_zero["false_answer_rate"] == pytest.approx(1.0)
    assert at_zero["answerable_coverage"] == pytest.approx(1.0)
    assert at_zero["answerable_accuracy"] == pytest.approx(2.0 / 3.0)
    at_half = by_threshold[0.5]
    assert at_half["n_answered"] == 3
    assert at_half["n_correct"] == 1
    assert at_half["coverage"] == pytest.approx(0.6)
    assert at_half["accuracy_on_answered"] == pytest.approx(1.0 / 3.0)
    assert at_half["false_answer_rate"] == pytest.approx(0.5)
    assert at_half["answerable_coverage"] == pytest.approx(2.0 / 3.0)
    assert at_half["precision"] == pytest.approx(1.0 / 3.0)
    assert at_half["recall"] == pytest.approx(1.0 / 3.0)
    assert at_half["f1"] == pytest.approx(1.0 / 3.0)
    at_high = by_threshold[0.85]
    assert at_high["n_answered"] == 1
    assert at_high["n_correct"] == 1
    assert at_high["coverage"] == pytest.approx(0.2)
    assert at_high["accuracy_on_answered"] == pytest.approx(1.0)
    assert at_high["false_answer_rate"] == pytest.approx(0.0)
    assert at_high["answerable_coverage"] == pytest.approx(1.0 / 3.0)
    at_one = by_threshold[1.0]
    assert at_one["n_answered"] == 0
    assert at_one["coverage"] == 0.0
    assert at_one["accuracy_on_answered"] == 0.0
    assert at_one["false_answer_rate"] == 0.0
    default_curve = sweep_thresholds(records, "combined_score")
    assert len(default_curve) == 21
    assert default_curve[0]["threshold"] == 0.0
    assert default_curve[-1]["threshold"] == 1.0
    assert sweep_thresholds([], "combined_score", [0.0, 0.5]) == [
        {
            "threshold": 0.0,
            "n_answered": 0,
            "n_correct": 0,
            "coverage": 0.0,
            "accuracy_on_answered": 0.0,
            "false_answer_rate": 0.0,
            "answerable_coverage": 0.0,
            "answerable_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        },
        {
            "threshold": 0.5,
            "n_answered": 0,
            "n_correct": 0,
            "coverage": 0.0,
            "accuracy_on_answered": 0.0,
            "false_answer_rate": 0.0,
            "answerable_coverage": 0.0,
            "answerable_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        },
    ]


def test_select_threshold_rule_and_tie_breaks():
    records = _abstention_records()
    curve = sweep_thresholds(
        records, "combined_score", [0.0, 0.5, 0.85, 1.0]
    )
    strict = select_threshold(curve, max_false_answer_rate=0.1)
    assert strict["eligible"] is True
    assert strict["threshold"] == pytest.approx(0.85)
    assert strict["coverage"] == pytest.approx(0.2)
    assert strict["false_answer_rate"] == pytest.approx(0.0)
    relaxed = select_threshold(curve, max_false_answer_rate=0.5)
    assert relaxed["eligible"] is True
    assert relaxed["threshold"] == pytest.approx(0.5)
    assert relaxed["coverage"] == pytest.approx(0.6)
    impossible = select_threshold(curve, max_false_answer_rate=-0.1)
    assert impossible["eligible"] is False
    assert impossible["threshold"] == pytest.approx(0.85)
    assert impossible["false_answer_rate"] == pytest.approx(0.0)
    assert impossible["coverage"] == pytest.approx(0.2)
    tie_curve = [
        {
            "threshold": 0.2,
            "coverage": 0.5,
            "accuracy_on_answered": 0.8,
            "false_answer_rate": 0.0,
        },
        {
            "threshold": 0.4,
            "coverage": 0.5,
            "accuracy_on_answered": 0.9,
            "false_answer_rate": 0.0,
        },
        {
            "threshold": 0.6,
            "coverage": 0.5,
            "accuracy_on_answered": 0.9,
            "false_answer_rate": 0.0,
        },
    ]
    chosen = select_threshold(tie_curve, max_false_answer_rate=0.1)
    assert chosen["threshold"] == pytest.approx(0.6)
    empty = select_threshold([], max_false_answer_rate=0.1)
    assert empty["eligible"] is False
    assert empty["threshold"] == 0.0
    assert empty["coverage"] == 0.0


# --- full pipeline ---------------------------------------------------------


def test_run_citation_evaluation_offline_schema(tmp_path, monkeypatch):
    monkeypatch.delenv(OFFLINE_ENV_VAR, raising=False)
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "reports" / "phase9_citation_results.json"
    results = run_citation_evaluation(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs",
        top_k=2,
        num_questions=4,
        num_unanswerable=4,
        seed=1337,
        results_path=results_path,
        use_models=False,
    )
    assert OFFLINE_ENV_VAR not in os.environ
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "pdf_corpus",
        "citation_verification",
        "abstention",
    }
    assert isinstance(results["verdict"], str)
    assert "Citation verification" in results["verdict"]
    config = results["config"]
    assert config["embedding_backend"] == "hashing_fallback"
    assert config["reranker_backend"] == "lexical_fallback"
    assert config["num_pdfs"] == 6
    assert config["top_k"] == 2
    assert config["num_unanswerable"] == 4
    assert config["support_threshold"] == pytest.approx(0.5)
    summary = results["summary"]
    assert summary["pdf_count"] == 6
    assert summary["chunk_count"] == results["pdf_corpus"]["chunk_count"]
    assert summary["n_answerable"] == 8
    assert summary["n_unanswerable"] == 4
    for key in (
        "citation_supported_rate",
        "wrong_citation_detection_rate",
        "fabricated_claim_detection_rate",
        "mixed_claim_flagged_rate",
        "abstention_coverage",
        "abstention_accuracy_on_answered",
        "abstention_false_answer_rate",
        "abstention_answerable_coverage",
        "abstention_answerable_accuracy",
    ):
        assert 0.0 <= summary[key] <= 1.0
    citation = results["citation_verification"]
    assert "sigmoid" not in citation["method"]
    assert "lexical reranker fallback" in citation["method"]
    assert citation["backend"] == {
        "embedder": "hashing_fallback",
        "reranker": "lexical_fallback",
    }
    assert citation["supported_cases"]["n"] == 8
    assert citation["wrong_citation_cases"]["n"] == 8
    assert citation["fabricated_claim_cases"]["n"] == 10
    assert citation["mixed_claim_cases"]["n"] == 8
    for section in (
        "supported_cases",
        "wrong_citation_cases",
        "fabricated_claim_cases",
        "mixed_claim_cases",
    ):
        for key, value in citation[section].items():
            if key in {"n", "mean_score", "min_score", "mean_claim_support_rate", "mean_unsupported_claims"}:
                assert value >= 0.0
            else:
                assert 0.0 <= value <= 1.0
    assert set(citation["examples"]) == {
        "supported",
        "wrong_citation",
        "fabricated_claim",
        "mixed_claim",
    }
    abstention = results["abstention"]
    assert abstention["n_total"] == 12
    assert abstention["n_answerable"] == 8
    assert abstention["n_unanswerable"] == 4
    assert len(abstention["thresholds"]) == 21
    assert set(abstention["signals"]) == {
        "retrieval_score",
        "entailment_score",
        "combined_score",
    }
    for signal in abstention["signals"]:
        curve = abstention["signals"][signal]["curve"]
        assert len(curve) == 21
        for point in curve:
            assert 0.0 <= point["coverage"] <= 1.0
            assert 0.0 <= point["accuracy_on_answered"] <= 1.0
            assert 0.0 <= point["false_answer_rate"] <= 1.0
            assert 0.0 <= point["answerable_coverage"] <= 1.0
            assert 0.0 <= point["answerable_accuracy"] <= 1.0
            assert 0.0 <= point["precision"] <= 1.0
            assert 0.0 <= point["recall"] <= 1.0
            assert 0.0 <= point["f1"] <= 1.0
        selected = abstention["signals"][signal]["selected"]
        assert selected["threshold"] in abstention["thresholds"]
        assert "eligible" in selected
    assert abstention["selected_signal"] in abstention["signals"]
    assert abstention["selected_threshold"] in abstention["thresholds"]
    assert abstention["selected_metrics"]["threshold"] == pytest.approx(
        abstention["selected_threshold"]
    )
    assert set(abstention["per_subset_at_selected"]) == {
        "paraphrased",
        "phrase",
        "unanswerable",
    }
    assert abstention["per_subset_at_selected"]["paraphrased"]["n"] == 4
    assert abstention["per_subset_at_selected"]["phrase"]["n"] == 4
    assert abstention["per_subset_at_selected"]["unanswerable"]["n"] == 4
    assert len(abstention["records"]) == 12
    for record in abstention["records"]:
        assert set(record["scores"]) == {
            "retrieval_score",
            "entailment_score",
            "combined_score",
        }
        for value in record["scores"].values():
            assert 0.0 <= value <= 1.0
        assert isinstance(record["correct"], bool)
        assert isinstance(record["is_answerable"], bool)
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results


def test_run_citation_evaluation_is_deterministic(tmp_path):
    val = _write_val(tmp_path / "val.txt", STORIES)
    first = run_citation_evaluation(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs_a",
        top_k=2,
        num_questions=4,
        num_unanswerable=4,
        seed=1337,
        results_path=tmp_path / "a.json",
        use_models=False,
    )
    second = run_citation_evaluation(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs_b",
        top_k=2,
        num_questions=4,
        num_unanswerable=4,
        seed=1337,
        results_path=tmp_path / "b.json",
        use_models=False,
    )
    assert first["summary"] == second["summary"]
    assert first["citation_verification"] == second["citation_verification"]
    assert first["abstention"] == second["abstention"]


def test_run_citation_evaluation_restores_offline_env(tmp_path, monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "0")
    val = _write_val(tmp_path / "val.txt", STORIES[:3])
    run_citation_evaluation(
        corpus_source=val,
        num_pdfs=3,
        pdf_dir=tmp_path / "pdfs",
        top_k=2,
        num_questions=2,
        num_unanswerable=2,
        seed=1337,
        results_path=tmp_path / "out.json",
        use_models=False,
    )
    assert os.environ[OFFLINE_ENV_VAR] == "0"


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.corpus_source == "data/cleaned/val.txt"
    assert args.num_pdfs == 20
    assert args.pdf_dir is None
    assert args.chunk_tokens == 90
    assert args.overlap_ratio == 0.2
    assert args.top_k == 3
    assert args.num_questions == 20
    assert args.num_unanswerable == 10
    assert args.seed == 1337
    assert args.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert args.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert args.device == "auto"
    assert args.support_threshold == 0.5
    assert args.max_false_answer_rate == 0.1
    assert args.results == "reports/phase9_citation_results.json"
    assert args.no_models is False


def test_main_no_models_writes_results(tmp_path, capsys):
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "out" / "citation.json"
    code = main(
        [
            "--corpus-source",
            str(val),
            "--num-pdfs",
            "6",
            "--pdf-dir",
            str(tmp_path / "pdfs"),
            "--top-k",
            "2",
            "--num-questions",
            "4",
            "--num-unanswerable",
            "4",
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
    assert data["abstention"]["n_total"] == 12
    output = capsys.readouterr().out
    assert "hashing_fallback" in output
    assert "lexical_fallback" in output
    assert "citation method:" in output
    assert "abstention selected:" in output
    assert "verdict:" in output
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
            },
            "summary": {
                "abstention_coverage": 0.0,
                "abstention_accuracy_on_answered": 0.0,
                "abstention_false_answer_rate": 0.0,
            },
            "citation_verification": {
                "method": "m",
                "supported_cases": {
                    "supported_rate": 0.0,
                    "n": 0,
                    "mean_score": 0.0,
                },
                "wrong_citation_cases": {"detection_rate": 0.0, "n": 0},
                "fabricated_claim_cases": {"detection_rate": 0.0, "n": 0},
                "mixed_claim_cases": {"flagged_rate": 0.0, "n": 0},
            },
            "abstention": {
                "selected_signal": "combined_score",
                "selected_threshold": 0.0,
            },
            "verdict": "test verdict",
        }

    monkeypatch.setattr("tiny_llm.citation.run_citation_evaluation", fake_run)
    results_path = tmp_path / "r.json"
    code = main(
        [
            "--corpus-source",
            "x.txt",
            "--num-pdfs",
            "4",
            "--pdf-dir",
            "pdfs",
            "--chunk-tokens",
            "60",
            "--overlap-ratio",
            "0.25",
            "--top-k",
            "2",
            "--num-questions",
            "3",
            "--num-unanswerable",
            "5",
            "--seed",
            "7",
            "--embedding-model",
            "em",
            "--reranker-model",
            "rm",
            "--device",
            "cpu",
            "--support-threshold",
            "0.6",
            "--max-false-answer-rate",
            "0.2",
            "--results",
            str(results_path),
            "--no-models",
        ]
    )
    assert code == 0
    assert captured == {
        "corpus_source": "x.txt",
        "num_pdfs": 4,
        "pdf_dir": "pdfs",
        "chunk_tokens": 60,
        "overlap_ratio": 0.25,
        "top_k": 2,
        "num_questions": 3,
        "num_unanswerable": 5,
        "seed": 7,
        "embedding_model": "em",
        "reranker_model": "rm",
        "device": "cpu",
        "support_threshold": 0.6,
        "max_false_answer_rate": 0.2,
        "results_path": str(results_path),
        "use_models": False,
    }
    assert str(results_path) in capsys.readouterr().out
