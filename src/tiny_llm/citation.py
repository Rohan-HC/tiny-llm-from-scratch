"""Phase 9: citation verification and abstention tuning.

This module adds two trustworthiness layers on top of the Phase 9 PDF/chunk
retrieval stack:

* Citation verification -- split an answer into claims, score each
  claim/citation pair for entailment, and flag unsupported citations. The
  entailment score combines a cross-encoder reranker (ms-marco-MiniLM-L-6-v2,
  logit mapped through a sigmoid), sentence-embedding cosine similarity
  (all-MiniLM-L6-v2), and lexical content-stem overlap. When the reranker
  falls back to its lexical scorer, the score is ``0.55 * embedding +
  0.45 * lexical``; with the cross-encoder it is ``0.60 * cross_encoder +
  0.25 * embedding + 0.15 * lexical``.
* Abstention tuning -- sweep a confidence threshold over retrieval score,
  entailment score, and their geometric mean to decide answer vs abstain.
  Coverage, accuracy on answered questions, and false-answer rate on
  unanswerable questions are reported as a precision/coverage curve, and a
  threshold is selected by maximizing coverage subject to a false-answer
  rate budget.

Run ``python -m tiny_llm.citation`` to write
``reports/phase9_citation_results.json``. Pass ``--no-models`` to force the
deterministic hashing embedder and lexical reranker fallbacks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tiny_llm.rag import SearchResult, split_stories
from tiny_llm.rag_advanced import (
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_CORPUS_SOURCE,
    DEFAULT_NUM_PDFS,
    DEFAULT_NUM_QUESTIONS,
    DEFAULT_OVERLAP_RATIO,
    DEFAULT_SEED,
    DEFAULT_TOP_K,
    Chunk,
    ChunkIndex,
    _offline_mode,
    _search_method,
    _STOPWORDS,
    _tokenize,
    answer_correct,
    build_paraphrased_qa_set,
    build_pdf_chunk_corpus,
    build_phrase_qa_set,
    extractive_answer,
)
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    Embedder,
    Reranker,
)

DEFAULT_RESULTS = "reports/phase9_citation_results.json"
DEFAULT_SUPPORT_THRESHOLD = 0.5
DEFAULT_MAX_FALSE_ANSWER_RATE = 0.1
DEFAULT_NUM_UNANSWERABLE = 10

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")

UNANSWERABLE_QUESTIONS: list[str] = [
    "What is the capital city of France?",
    "Who invented the telephone?",
    "Which planet is known as the Red Planet?",
    "What is the boiling point of water in Celsius at sea level?",
    "Who wrote the play Romeo and Juliet?",
    "What is the largest ocean on Earth?",
    "How many bones are in the adult human body?",
    "What gas do plants absorb from the atmosphere during photosynthesis?",
    "In which year did the first human land on the Moon?",
    "What is the chemical symbol for gold?",
    "What is the speed of light in a vacuum?",
    "Which element has the atomic number 6?",
]

FABRICATED_CLAIMS: list[str] = [
    "The little girl flew to the moon on a purple dragon.",
    "The king built a spaceship in the garden.",
    "The dog cooked a pizza in the kitchen.",
    "The bird drove a red car to the city.",
    "The baby bought a castle with gold coins.",
    "The squirrel sailed a ship across the ocean.",
    "The robot painted a rainbow on the ceiling.",
    "The cat played the piano at the concert.",
    "The boy climbed a mountain of ice cream.",
    "The pumpkin danced on the roof at midnight.",
]


# --- claim splitting and lexical helpers -----------------------------------


def split_claims(text: str) -> list[str]:
    """Split an answer into sentence-level claims."""
    raw = str(text).strip()
    if not raw:
        return []
    claims: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = _SENTENCE_RE.findall(line)
        if not parts:
            parts = [line]
        for part in parts:
            cleaned = " ".join(part.split()).strip()
            if cleaned:
                claims.append(cleaned)
    return claims


def _stem(word: str) -> str:
    w = str(word).lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, replacement in (
        ("ies", "y"),
        ("ing", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            w = w[: -len(suffix)] + replacement
            break
    if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "aeiou":
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _content_stems(text: str) -> list[str]:
    return [
        _stem(token)
        for token in _tokenize(text)
        if token not in _STOPWORDS and len(token) > 1
    ]


def lexical_overlap(claim: str, chunk: str) -> float:
    """Fraction of claim content stems present in the chunk."""
    claim_stems = set(_content_stems(claim))
    if not claim_stems:
        return 0.0
    chunk_stems = set(_content_stems(chunk))
    return float(len(claim_stems & chunk_stems) / len(claim_stems))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return float(1.0 / (1.0 + math.exp(-value)))
    exp_value = math.exp(value)
    return float(exp_value / (1.0 + exp_value))


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


# --- citation verification -------------------------------------------------


@dataclass
class Claim:
    """One answer claim with the chunk ids it cites."""

    text: str
    citation_ids: list[str] = field(default_factory=list)


@dataclass
class CitedAnswer:
    """An answer with optional per-claim citations."""

    text: str
    citation_ids: list[str] = field(default_factory=list)
    claims: list[Claim] | None = None


@dataclass
class CitationVerdict:
    """Entailment verdict for one claim/citation pair."""

    claim: str
    citation_id: str
    score: float
    supported: bool
    lexical_overlap: float
    embedding_similarity: float
    cross_encoder_score: float | None
    cross_encoder_raw: float | None
    method: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "citation_id": self.citation_id,
            "score": float(self.score),
            "supported": bool(self.supported),
            "lexical_overlap": float(self.lexical_overlap),
            "embedding_similarity": float(self.embedding_similarity),
            "cross_encoder_score": (
                float(self.cross_encoder_score)
                if self.cross_encoder_score is not None
                else None
            ),
            "cross_encoder_raw": (
                float(self.cross_encoder_raw)
                if self.cross_encoder_raw is not None
                else None
            ),
            "method": self.method,
            "reason": self.reason,
        }


@dataclass
class VerificationResult:
    """Aggregate citation verification result for one answer."""

    answer: str
    claims: list[str]
    verdicts: list[CitationVerdict]
    unsupported_citations: list[dict[str, Any]]
    unsupported_claims: list[str]
    claim_support_rate: float
    citation_support_rate: float
    mean_score: float
    min_score: float
    all_supported: bool
    support_threshold: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "claims": list(self.claims),
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
            "unsupported_citations": list(self.unsupported_citations),
            "unsupported_claims": list(self.unsupported_claims),
            "claim_support_rate": float(self.claim_support_rate),
            "citation_support_rate": float(self.citation_support_rate),
            "mean_score": float(self.mean_score),
            "min_score": float(self.min_score),
            "all_supported": bool(self.all_supported),
            "support_threshold": float(self.support_threshold),
            "method": self.method,
        }


def _normalize_chunks(
    chunks: (
        dict[str, str]
        | list[Chunk]
        | list[dict[str, Any]]
        | list[tuple[str, str]]
        | None
    ),
) -> dict[str, str]:
    if chunks is None:
        return {}
    if isinstance(chunks, dict):
        return {str(key): str(value) for key, value in chunks.items()}
    mapping: dict[str, str] = {}
    for item in chunks:
        if isinstance(item, Chunk):
            mapping[item.chunk_id] = item.text
        elif isinstance(item, dict):
            chunk_id = item.get("chunk_id", item.get("id"))
            if chunk_id is not None:
                mapping[str(chunk_id)] = str(item.get("text", ""))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            mapping[str(item[0])] = str(item[1])
        elif hasattr(item, "chunk_id") and hasattr(item, "text"):
            mapping[str(item.chunk_id)] = str(item.text)
    return mapping


class CitationVerifier:
    """Score whether claims are entailed by their cited chunks."""

    def __init__(
        self,
        embedder: Any | None = None,
        reranker: Any | None = None,
        support_threshold: float = DEFAULT_SUPPORT_THRESHOLD,
        device: str = "auto",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.embedder = (
            embedder
            if embedder is not None
            else Embedder(model_id=embedding_model, device=device)
        )
        self.reranker = (
            reranker
            if reranker is not None
            else Reranker(model_id=reranker_model, device=device)
        )
        self.support_threshold = float(support_threshold)

    @property
    def backend(self) -> dict[str, str]:
        return {
            "embedder": str(self.embedder.backend),
            "reranker": str(self.reranker.backend),
        }

    @property
    def method(self) -> str:
        if self.reranker.backend == "cross_encoder":
            return (
                "0.60*sigmoid(cross_encoder_logit) + "
                "0.25*embedding_cosine + 0.15*lexical_stem_overlap"
            )
        return (
            "0.55*embedding_cosine + 0.45*lexical_stem_overlap "
            "(lexical reranker fallback)"
        )

    def _embedding_similarity(self, claim: str, chunk_text: str) -> float:
        if not claim.strip() or not chunk_text.strip():
            return 0.0
        try:
            vectors = np.asarray(
                self.embedder.embed([claim, chunk_text]), dtype=np.float32
            )
        except Exception:
            return 0.0
        if vectors.ndim != 2 or vectors.shape[0] < 2:
            return 0.0
        first, second = vectors[0], vectors[1]
        first_norm = float(np.linalg.norm(first))
        second_norm = float(np.linalg.norm(second))
        if first_norm <= 0.0 or second_norm <= 0.0:
            return 0.0
        similarity = float(np.dot(first, second) / (first_norm * second_norm))
        return _clamp01(similarity)

    def score_pair(self, claim: str, chunk_text: str) -> dict[str, Any]:
        """Score entailment of one claim by one chunk."""
        claim = str(claim).strip()
        chunk_text = str(chunk_text).strip()
        if not claim or not chunk_text:
            return {
                "score": 0.0,
                "lexical_overlap": 0.0,
                "embedding_similarity": 0.0,
                "cross_encoder_score": None,
                "cross_encoder_raw": None,
                "method": self.method,
            }
        lexical = lexical_overlap(claim, chunk_text)
        embedding = self._embedding_similarity(claim, chunk_text)
        cross_encoder_raw: float | None = None
        cross_encoder_score: float | None = None
        if self.reranker.backend == "cross_encoder":
            ranked = self.reranker.rerank(
                claim, [SearchResult("chunk", 0.0, chunk_text)]
            )
            if self.reranker.backend == "cross_encoder" and ranked:
                cross_encoder_raw = float(ranked[0].score)
                cross_encoder_score = _sigmoid(cross_encoder_raw)
        if cross_encoder_score is not None:
            score = (
                0.60 * cross_encoder_score
                + 0.25 * embedding
                + 0.15 * lexical
            )
        else:
            score = 0.55 * embedding + 0.45 * lexical
        return {
            "score": _clamp01(score),
            "lexical_overlap": float(lexical),
            "embedding_similarity": float(embedding),
            "cross_encoder_score": cross_encoder_score,
            "cross_encoder_raw": cross_encoder_raw,
            "method": self.method,
        }

    def verify(
        self,
        answer: str | CitedAnswer,
        chunks: (
            dict[str, str]
            | list[Chunk]
            | list[dict[str, Any]]
            | list[tuple[str, str]]
            | None
        ),
        support_threshold: float | None = None,
    ) -> VerificationResult:
        """Verify each claim against its cited chunks and flag failures."""
        threshold = (
            self.support_threshold
            if support_threshold is None
            else float(support_threshold)
        )
        chunk_map = _normalize_chunks(chunks)
        if isinstance(answer, CitedAnswer):
            answer_text = str(answer.text)
            if answer.claims is not None:
                claims = [
                    Claim(str(claim.text), [str(cid) for cid in claim.citation_ids])
                    for claim in answer.claims
                ]
            else:
                default_citations = (
                    [str(cid) for cid in answer.citation_ids]
                    if answer.citation_ids
                    else list(chunk_map.keys())
                )
                claims = [
                    Claim(claim_text, list(default_citations))
                    for claim_text in split_claims(answer_text)
                ]
        else:
            answer_text = str(answer)
            claims = [
                Claim(claim_text, list(chunk_map.keys()))
                for claim_text in split_claims(answer_text)
            ]
        verdicts: list[CitationVerdict] = []
        unsupported_citations: list[dict[str, Any]] = []
        unsupported_claims: list[str] = []
        supported_claims = 0
        for claim in claims:
            if not claim.citation_ids:
                unsupported_claims.append(claim.text)
                unsupported_citations.append(
                    {
                        "claim": claim.text,
                        "citation_id": None,
                        "score": 0.0,
                        "reason": "no_citation",
                    }
                )
                continue
            claim_supported = False
            for citation_id in claim.citation_ids:
                if citation_id not in chunk_map:
                    verdict = CitationVerdict(
                        claim=claim.text,
                        citation_id=citation_id,
                        score=0.0,
                        supported=False,
                        lexical_overlap=0.0,
                        embedding_similarity=0.0,
                        cross_encoder_score=None,
                        cross_encoder_raw=None,
                        method=self.method,
                        reason="missing_chunk",
                    )
                    verdicts.append(verdict)
                    unsupported_citations.append(
                        {
                            "claim": claim.text,
                            "citation_id": citation_id,
                            "score": 0.0,
                            "reason": "missing_chunk",
                        }
                    )
                    continue
                scored = self.score_pair(claim.text, chunk_map[citation_id])
                supported = float(scored["score"]) >= threshold
                verdict = CitationVerdict(
                    claim=claim.text,
                    citation_id=citation_id,
                    score=float(scored["score"]),
                    supported=bool(supported),
                    lexical_overlap=float(scored["lexical_overlap"]),
                    embedding_similarity=float(
                        scored["embedding_similarity"]
                    ),
                    cross_encoder_score=scored["cross_encoder_score"],
                    cross_encoder_raw=scored["cross_encoder_raw"],
                    method=str(scored["method"]),
                    reason="" if supported else "low_entailment",
                )
                verdicts.append(verdict)
                if supported:
                    claim_supported = True
                else:
                    unsupported_citations.append(
                        {
                            "claim": claim.text,
                            "citation_id": citation_id,
                            "score": float(scored["score"]),
                            "reason": "low_entailment",
                        }
                    )
            if claim_supported:
                supported_claims += 1
            else:
                unsupported_claims.append(claim.text)
        total_claims = len(claims)
        total_verdicts = len(verdicts)
        supported_verdicts = sum(1 for verdict in verdicts if verdict.supported)
        claim_support_rate = (
            float(supported_claims / total_claims) if total_claims else 0.0
        )
        citation_support_rate = (
            float(supported_verdicts / total_verdicts)
            if total_verdicts
            else 0.0
        )
        mean_score = (
            float(sum(v.score for v in verdicts) / total_verdicts)
            if total_verdicts
            else 0.0
        )
        min_score = (
            float(min(v.score for v in verdicts)) if total_verdicts else 0.0
        )
        all_supported = bool(
            total_claims > 0
            and supported_claims == total_claims
            and all(verdict.supported for verdict in verdicts)
        )
        return VerificationResult(
            answer=answer_text,
            claims=[claim.text for claim in claims],
            verdicts=verdicts,
            unsupported_citations=unsupported_citations,
            unsupported_claims=list(dict.fromkeys(unsupported_claims)),
            claim_support_rate=claim_support_rate,
            citation_support_rate=citation_support_rate,
            mean_score=mean_score,
            min_score=min_score,
            all_supported=all_supported,
            support_threshold=float(threshold),
            method=self.method,
        )

    def verify_claims_against_chunks(
        self,
        answer: str | CitedAnswer,
        chunks: (
            dict[str, str]
            | list[Chunk]
            | list[dict[str, Any]]
            | list[tuple[str, str]]
            | None
        ),
        support_threshold: float | None = None,
    ) -> VerificationResult:
        """Pick the best supporting chunk per claim, then verify citations."""
        chunk_map = _normalize_chunks(chunks)
        if isinstance(answer, CitedAnswer):
            answer_text = str(answer.text)
            claim_texts = (
                [str(claim.text) for claim in answer.claims]
                if answer.claims is not None
                else split_claims(answer_text)
            )
        else:
            answer_text = str(answer)
            claim_texts = split_claims(answer_text)
        claims: list[Claim] = []
        for claim_text in claim_texts:
            best_id: str | None = None
            best_score = -1.0
            for chunk_id, chunk_text in chunk_map.items():
                score = float(self.score_pair(claim_text, chunk_text)["score"])
                if score > best_score or (
                    score == best_score
                    and (best_id is None or chunk_id < best_id)
                ):
                    best_score = score
                    best_id = chunk_id
            claims.append(
                Claim(claim_text, [best_id] if best_id is not None else [])
            )
        return self.verify(
            CitedAnswer(text=answer_text, claims=claims),
            chunk_map,
            support_threshold=support_threshold,
        )


# --- abstention ------------------------------------------------------------


def build_unanswerable_questions(
    num_questions: int = DEFAULT_NUM_UNANSWERABLE,
) -> list[dict[str, Any]]:
    """Return curated questions that cannot be answered from the corpus."""
    if num_questions <= 0:
        return []
    items: list[dict[str, Any]] = []
    for question in UNANSWERABLE_QUESTIONS[:num_questions]:
        items.append(
            {
                "question": question,
                "answer": "",
                "answer_keywords": [],
                "relevant_chunk_ids": [],
                "doc_id": "",
                "category": "",
                "story_id": "",
                "question_type": "unanswerable",
            }
        )
    return items


def sweep_thresholds(
    records: list[dict[str, Any]],
    signal: str,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute coverage/accuracy/false-answer points across thresholds."""
    if thresholds is None:
        thresholds = [round(index * 0.05, 2) for index in range(21)]
    n_total = len(records)
    n_answerable = sum(1 for record in records if record["is_answerable"])
    n_unanswerable = n_total - n_answerable
    curve: list[dict[str, Any]] = []
    for threshold in thresholds:
        answered = [
            record
            for record in records
            if float(record["scores"][signal]) >= float(threshold)
        ]
        answered_answerable = [
            record for record in answered if record["is_answerable"]
        ]
        answered_unanswerable = [
            record for record in answered if not record["is_answerable"]
        ]
        correct_answered = sum(
            1 for record in answered if record["correct"]
        )
        coverage = len(answered) / n_total if n_total else 0.0
        accuracy_on_answered = (
            correct_answered / len(answered) if answered else 0.0
        )
        false_answer_rate = (
            len(answered_unanswerable) / n_unanswerable
            if n_unanswerable
            else 0.0
        )
        answerable_coverage = (
            len(answered_answerable) / n_answerable
            if n_answerable
            else 0.0
        )
        answerable_accuracy = (
            sum(1 for record in answered_answerable if record["correct"])
            / n_answerable
            if n_answerable
            else 0.0
        )
        precision = accuracy_on_answered
        recall = answerable_accuracy
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        )
        curve.append(
            {
                "threshold": float(threshold),
                "n_answered": int(len(answered)),
                "n_correct": int(correct_answered),
                "coverage": float(coverage),
                "accuracy_on_answered": float(accuracy_on_answered),
                "false_answer_rate": float(false_answer_rate),
                "answerable_coverage": float(answerable_coverage),
                "answerable_accuracy": float(answerable_accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    return curve


def select_threshold(
    curve: list[dict[str, Any]],
    max_false_answer_rate: float = DEFAULT_MAX_FALSE_ANSWER_RATE,
) -> dict[str, Any]:
    """Pick max coverage subject to the false-answer-rate budget."""
    if not curve:
        return {
            "threshold": 0.0,
            "eligible": False,
            "coverage": 0.0,
            "accuracy_on_answered": 0.0,
            "false_answer_rate": 0.0,
            "answerable_coverage": 0.0,
            "answerable_accuracy": 0.0,
            "n_answered": 0,
            "n_correct": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    eligible = [
        point
        for point in curve
        if point["false_answer_rate"] <= max_false_answer_rate + 1e-12
    ]
    if eligible:
        chosen = max(
            eligible,
            key=lambda point: (
                point["coverage"],
                point["accuracy_on_answered"],
                point["threshold"],
            ),
        )
        result = dict(chosen)
        result["eligible"] = True
        return result
    chosen = min(
        curve,
        key=lambda point: (
            point["false_answer_rate"],
            -point["coverage"],
            -point["accuracy_on_answered"],
            -point["threshold"],
        ),
    )
    result = dict(chosen)
    result["eligible"] = False
    return result


def _normalized_rerank_score(
    index: ChunkIndex, question: str, text: str
) -> tuple[float, float]:
    raw = index.rerank_score(question, text)
    if index.reranker.backend == "cross_encoder":
        return _sigmoid(raw), float(raw)
    normalized = raw / (1.0 + raw) if raw > 0.0 else 0.0
    return _clamp01(normalized), float(raw)


def _subset_metrics(
    records: list[dict[str, Any]],
    signal: str,
    threshold: float,
) -> dict[str, Any]:
    subset = list(records)
    answered = [
        record
        for record in subset
        if float(record["scores"][signal]) >= float(threshold)
    ]
    correct = sum(1 for record in answered if record["correct"])
    return {
        "n": int(len(subset)),
        "n_answered": int(len(answered)),
        "coverage": (
            float(len(answered) / len(subset)) if subset else 0.0
        ),
        "accuracy_on_answered": (
            float(correct / len(answered)) if answered else 0.0
        ),
        "correct": int(correct),
    }


# --- orchestration ---------------------------------------------------------


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def run_citation_evaluation(
    corpus_source: str | Path = DEFAULT_CORPUS_SOURCE,
    num_pdfs: int = DEFAULT_NUM_PDFS,
    pdf_dir: str | Path | None = None,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    top_k: int = DEFAULT_TOP_K,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    num_unanswerable: int = DEFAULT_NUM_UNANSWERABLE,
    seed: int = DEFAULT_SEED,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    device: str = "auto",
    support_threshold: float = DEFAULT_SUPPORT_THRESHOLD,
    max_false_answer_rate: float = DEFAULT_MAX_FALSE_ANSWER_RATE,
    results_path: str | Path | None = DEFAULT_RESULTS,
    use_models: bool = True,
) -> dict[str, Any]:
    """Run citation verification and abstention tuning, then write JSON."""
    with _offline_mode(not use_models):
        source = Path(corpus_source)
        if not source.exists():
            raise FileNotFoundError(f"story corpus not found: {source}")
        stories = split_stories(
            source.read_text(encoding="utf-8"), min_words=20
        )[: max(0, int(num_pdfs))]
        chunks, pdf_stats = build_pdf_chunk_corpus(
            stories,
            pdf_dir=pdf_dir,
            chunk_tokens=chunk_tokens,
            overlap_ratio=overlap_ratio,
        )
        embedder = Embedder(model_id=embedding_model, device=device)
        reranker = Reranker(model_id=reranker_model, device=device)
        index = ChunkIndex(
            chunks,
            embedder=embedder,
            reranker=reranker,
            top_k=top_k,
            rrf_k=60,
        )
        verifier = CitationVerifier(
            embedder=embedder,
            reranker=reranker,
            support_threshold=support_threshold,
        )
        chunk_map = {chunk.chunk_id: chunk.text for chunk in chunks}
        paraphrased_qa = build_paraphrased_qa_set(
            chunks, num_questions=num_questions, seed=seed
        )
        phrase_qa = build_phrase_qa_set(
            chunks, num_questions=num_questions, seed=seed
        )
        unanswerable_qa = build_unanswerable_questions(num_unanswerable)
        answerable_qa = paraphrased_qa + phrase_qa
        all_qa = answerable_qa + unanswerable_qa

        # --- citation verification benchmark ---
        supported_cases: list[dict[str, Any]] = []
        wrong_cases: list[dict[str, Any]] = []
        fabricated_cases: list[dict[str, Any]] = []
        mixed_cases: list[dict[str, Any]] = []
        answerable_records: list[dict[str, Any]] = []
        for index_num, item in enumerate(answerable_qa):
            question = item["question"]
            results = _search_method(
                index, "hybrid_rerank", question, top_k
            )
            if not results:
                continue
            top = results[0]
            top_chunk = index.store.get(top.doc_id)
            answer = extractive_answer(
                question,
                [top.text],
                embedder=index.embedder,
                reranker=index.reranker,
            )
            answerable_records.append(
                {
                    "item": item,
                    "top": top,
                    "top_chunk": top_chunk,
                    "answer": answer,
                }
            )
            result = verifier.verify(
                CitedAnswer(text=answer, citation_ids=[top.doc_id]),
                chunk_map,
            )
            supported_cases.append(
                {
                    "question": question,
                    "question_type": item.get("question_type", ""),
                    "answer": answer[:240],
                    "citation_id": top.doc_id,
                    "all_supported": bool(result.all_supported),
                    "claim_support_rate": float(result.claim_support_rate),
                    "mean_score": float(result.mean_score),
                    "min_score": float(result.min_score),
                    "unsupported_citations": result.unsupported_citations,
                }
            )
            wrong_candidates = [
                chunk
                for chunk in chunks
                if chunk.doc_id != top.doc_id
                and (
                    top_chunk is None
                    or chunk.category != top_chunk.category
                )
            ]
            if not wrong_candidates:
                wrong_candidates = [
                    chunk for chunk in chunks if chunk.doc_id != top.doc_id
                ]
            if wrong_candidates:
                rng = random.Random(seed + index_num)
                wrong = rng.choice(wrong_candidates)
                wrong_result = verifier.verify(
                    CitedAnswer(text=answer, citation_ids=[wrong.chunk_id]),
                    chunk_map,
                )
                wrong_cases.append(
                    {
                        "question": question,
                        "answer": answer[:240],
                        "citation_id": wrong.chunk_id,
                        "flagged": bool(not wrong_result.all_supported),
                        "claim_support_rate": float(
                            wrong_result.claim_support_rate
                        ),
                        "mean_score": float(wrong_result.mean_score),
                    }
                )
        for index_num, claim in enumerate(FABRICATED_CLAIMS):
            if not chunks:
                break
            chunk = chunks[index_num % len(chunks)]
            result = verifier.verify(
                CitedAnswer(text=claim, citation_ids=[chunk.chunk_id]),
                chunk_map,
            )
            fabricated_cases.append(
                {
                    "claim": claim,
                    "citation_id": chunk.chunk_id,
                    "flagged": bool(not result.all_supported),
                    "mean_score": float(result.mean_score),
                    "claim_support_rate": float(result.claim_support_rate),
                }
            )
        for index_num, record in enumerate(answerable_records[:10]):
            item = record["item"]
            top = record["top"]
            answer = record["answer"]
            fabricated = FABRICATED_CLAIMS[
                index_num % len(FABRICATED_CLAIMS)
            ]
            result = verifier.verify(
                CitedAnswer(
                    text=f"{answer} {fabricated}",
                    claims=[
                        Claim(answer, [top.doc_id]),
                        Claim(fabricated, [top.doc_id]),
                    ],
                ),
                chunk_map,
            )
            mixed_cases.append(
                {
                    "question": item["question"],
                    "supported_claim": answer[:200],
                    "fabricated_claim": fabricated,
                    "citation_id": top.doc_id,
                    "flagged": bool(not result.all_supported),
                    "claim_support_rate": float(result.claim_support_rate),
                    "n_unsupported_claims": int(
                        len(result.unsupported_claims)
                    ),
                }
            )
        citation_verification = {
            "method": verifier.method,
            "backend": verifier.backend,
            "support_threshold": float(support_threshold),
            "supported_cases": {
                "n": len(supported_cases),
                "supported_rate": _mean(
                    [1.0 if case["all_supported"] else 0.0 for case in supported_cases]
                ),
                "mean_score": _mean(
                    [case["mean_score"] for case in supported_cases]
                ),
                "min_score": (
                    float(min(case["min_score"] for case in supported_cases))
                    if supported_cases
                    else 0.0
                ),
                "mean_claim_support_rate": _mean(
                    [case["claim_support_rate"] for case in supported_cases]
                ),
            },
            "wrong_citation_cases": {
                "n": len(wrong_cases),
                "detection_rate": _mean(
                    [1.0 if case["flagged"] else 0.0 for case in wrong_cases]
                ),
                "mean_score": _mean(
                    [case["mean_score"] for case in wrong_cases]
                ),
                "mean_claim_support_rate": _mean(
                    [case["claim_support_rate"] for case in wrong_cases]
                ),
            },
            "fabricated_claim_cases": {
                "n": len(fabricated_cases),
                "detection_rate": _mean(
                    [
                        1.0 if case["flagged"] else 0.0
                        for case in fabricated_cases
                    ]
                ),
                "mean_score": _mean(
                    [case["mean_score"] for case in fabricated_cases]
                ),
            },
            "mixed_claim_cases": {
                "n": len(mixed_cases),
                "flagged_rate": _mean(
                    [1.0 if case["flagged"] else 0.0 for case in mixed_cases]
                ),
                "mean_claim_support_rate": _mean(
                    [case["claim_support_rate"] for case in mixed_cases]
                ),
                "mean_unsupported_claims": _mean(
                    [
                        float(case["n_unsupported_claims"])
                        for case in mixed_cases
                    ]
                ),
            },
            "examples": {
                "supported": supported_cases[:3],
                "wrong_citation": wrong_cases[:3],
                "fabricated_claim": fabricated_cases[:3],
                "mixed_claim": mixed_cases[:3],
            },
        }

        # --- abstention sweep ---
        records: list[dict[str, Any]] = []
        for item in all_qa:
            question = item["question"]
            results = _search_method(
                index, "hybrid_rerank", question, top_k
            )
            if not results:
                answer = ""
                citation_id = ""
                rerank_norm = 0.0
                rerank_raw = 0.0
                dense_similarity = 0.0
                retrieval_score = 0.0
                entailment_score = 0.0
            else:
                top = results[0]
                citation_id = top.doc_id
                answer = extractive_answer(
                    question,
                    [top.text],
                    embedder=index.embedder,
                    reranker=index.reranker,
                )
                rerank_norm, rerank_raw = _normalized_rerank_score(
                    index, question, top.text
                )
                dense_similarity = _clamp01(
                    index.dense_score(question, top.text)
                )
                retrieval_score = _clamp01(
                    0.7 * rerank_norm + 0.3 * dense_similarity
                )
                entailment_score = (
                    float(verifier.score_pair(answer, top.text)["score"])
                    if answer
                    else 0.0
                )
            combined_score = math.sqrt(
                max(0.0, retrieval_score) * max(0.0, entailment_score)
            )
            is_answerable = item.get("question_type") != "unanswerable"
            correct = bool(answer_correct(item, answer))
            records.append(
                {
                    "question": question,
                    "question_type": item.get("question_type", ""),
                    "is_answerable": bool(is_answerable),
                    "answer": answer[:240],
                    "citation_id": citation_id,
                    "scores": {
                        "retrieval_score": float(retrieval_score),
                        "entailment_score": float(entailment_score),
                        "combined_score": float(combined_score),
                    },
                    "dense_similarity": float(dense_similarity),
                    "rerank_score": float(rerank_norm),
                    "rerank_raw": float(rerank_raw),
                    "correct": correct,
                }
            )
        thresholds = [round(index_num * 0.05, 2) for index_num in range(21)]
        signals = ("retrieval_score", "entailment_score", "combined_score")
        curves = {
            signal: sweep_thresholds(records, signal, thresholds)
            for signal in signals
        }
        selections = {
            signal: select_threshold(
                curves[signal], max_false_answer_rate
            )
            for signal in signals
        }
        priority = {
            "combined_score": 2,
            "retrieval_score": 1,
            "entailment_score": 0,
        }
        selected_signal = max(
            signals,
            key=lambda signal: (
                selections[signal]["coverage"],
                -selections[signal]["false_answer_rate"],
                selections[signal]["accuracy_on_answered"],
                priority[signal],
            ),
        )
        selected = selections[selected_signal]
        selected_threshold = float(selected["threshold"])
        paraphrased_records = [
            record
            for record in records
            if record["question_type"] == "paraphrased"
        ]
        phrase_records = [
            record for record in records if record["question_type"] == "phrase"
        ]
        unanswerable_records = [
            record
            for record in records
            if record["question_type"] == "unanswerable"
        ]
        abstention = {
            "n_total": len(records),
            "n_answerable": sum(
                1 for record in records if record["is_answerable"]
            ),
            "n_unanswerable": sum(
                1 for record in records if not record["is_answerable"]
            ),
            "thresholds": thresholds,
            "max_false_answer_rate": float(max_false_answer_rate),
            "selection_rule": (
                "maximize coverage subject to false_answer_rate <= "
                "max_false_answer_rate; tie-break by accuracy_on_answered, "
                "then threshold; if no threshold is eligible, minimize "
                "false_answer_rate then maximize coverage"
            ),
            "signals": {
                signal: {
                    "curve": curves[signal],
                    "selected": selections[signal],
                }
                for signal in signals
            },
            "selected_signal": selected_signal,
            "selected_threshold": selected_threshold,
            "selected_metrics": selected,
            "per_subset_at_selected": {
                "paraphrased": _subset_metrics(
                    paraphrased_records, selected_signal, selected_threshold
                ),
                "phrase": _subset_metrics(
                    phrase_records, selected_signal, selected_threshold
                ),
                "unanswerable": _subset_metrics(
                    unanswerable_records,
                    selected_signal,
                    selected_threshold,
                ),
            },
            "records": records,
        }
        summary = {
            "pdf_count": int(pdf_stats["pdf_count"]),
            "chunk_count": int(pdf_stats["chunk_count"]),
            "n_answerable": int(abstention["n_answerable"]),
            "n_unanswerable": int(abstention["n_unanswerable"]),
            "citation_supported_rate": float(
                citation_verification["supported_cases"]["supported_rate"]
            ),
            "wrong_citation_detection_rate": float(
                citation_verification["wrong_citation_cases"][
                    "detection_rate"
                ]
            ),
            "fabricated_claim_detection_rate": float(
                citation_verification["fabricated_claim_cases"][
                    "detection_rate"
                ]
            ),
            "mixed_claim_flagged_rate": float(
                citation_verification["mixed_claim_cases"]["flagged_rate"]
            ),
            "abstention_signal": selected_signal,
            "abstention_threshold": selected_threshold,
            "abstention_coverage": float(selected["coverage"]),
            "abstention_accuracy_on_answered": float(
                selected["accuracy_on_answered"]
            ),
            "abstention_false_answer_rate": float(
                selected["false_answer_rate"]
            ),
            "abstention_answerable_coverage": float(
                selected["answerable_coverage"]
            ),
            "abstention_answerable_accuracy": float(
                selected["answerable_accuracy"]
            ),
        }
        verdict = (
            f"Citation verification supported "
            f"{summary['citation_supported_rate']:.3f} of "
            f"{citation_verification['supported_cases']['n']} grounded "
            f"answers and flagged "
            f"{summary['wrong_citation_detection_rate']:.3f} of wrong "
            f"citations / "
            f"{summary['fabricated_claim_detection_rate']:.3f} of fabricated "
            f"claims; abstention ({selected_signal} >= "
            f"{selected_threshold:.2f}) covers "
            f"{summary['abstention_coverage']:.3f} of "
            f"{abstention['n_total']} questions at "
            f"{summary['abstention_accuracy_on_answered']:.3f} accuracy on "
            f"answered with "
            f"{summary['abstention_false_answer_rate']:.3f} false-answer rate "
            f"on {abstention['n_unanswerable']} unanswerable questions."
        )
        results = {
            "verdict": verdict,
            "summary": summary,
            "config": {
                "corpus_source": str(corpus_source),
                "num_pdfs": int(num_pdfs),
                "chunk_tokens": int(chunk_tokens),
                "overlap_ratio": float(overlap_ratio),
                "top_k": int(top_k),
                "num_questions": int(num_questions),
                "num_unanswerable": int(num_unanswerable),
                "seed": int(seed),
                "embedding_model": embedding_model,
                "embedding_backend": embedder.backend,
                "reranker_model": reranker_model,
                "reranker_backend": reranker.backend,
                "support_threshold": float(support_threshold),
                "max_false_answer_rate": float(max_false_answer_rate),
                "use_models": bool(use_models),
            },
            "pdf_corpus": pdf_stats,
            "citation_verification": citation_verification,
            "abstention": abstention,
        }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    return results


# --- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 9: citation verification and abstention threshold tuning."
        )
    )
    parser.add_argument("--corpus-source", default=DEFAULT_CORPUS_SOURCE)
    parser.add_argument("--num-pdfs", type=int, default=DEFAULT_NUM_PDFS)
    parser.add_argument("--pdf-dir", default=None)
    parser.add_argument("--chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument(
        "--overlap-ratio", type=float, default=DEFAULT_OVERLAP_RATIO
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--num-questions", type=int, default=DEFAULT_NUM_QUESTIONS
    )
    parser.add_argument(
        "--num-unanswerable", type=int, default=DEFAULT_NUM_UNANSWERABLE
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--support-threshold", type=float, default=DEFAULT_SUPPORT_THRESHOLD
    )
    parser.add_argument(
        "--max-false-answer-rate",
        type=float,
        default=DEFAULT_MAX_FALSE_ANSWER_RATE,
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--no-models",
        action="store_true",
        help=(
            "force the hashing embedder and lexical reranker fallbacks "
            "for a fast offline run"
        ),
    )
    return parser


def _print_summary(results: dict[str, Any], results_path: Path) -> None:
    config = results["config"]
    summary = results["summary"]
    citation = results["citation_verification"]
    abstention = results["abstention"]
    print(
        f"embedding backend: {config['embedding_backend']} "
        f"({config['embedding_model']})"
    )
    print(
        f"reranker backend: {config['reranker_backend']} "
        f"({config['reranker_model']})"
    )
    print(f"citation method: {citation['method']}")
    print(
        f"supported cases: "
        f"{citation['supported_cases']['supported_rate']:.3f} "
        f"(n={citation['supported_cases']['n']}, "
        f"mean score={citation['supported_cases']['mean_score']:.3f})"
    )
    print(
        f"wrong citation detection: "
        f"{citation['wrong_citation_cases']['detection_rate']:.3f} "
        f"(n={citation['wrong_citation_cases']['n']})"
    )
    print(
        f"fabricated claim detection: "
        f"{citation['fabricated_claim_cases']['detection_rate']:.3f} "
        f"(n={citation['fabricated_claim_cases']['n']})"
    )
    print(
        f"mixed claim flagged: "
        f"{citation['mixed_claim_cases']['flagged_rate']:.3f} "
        f"(n={citation['mixed_claim_cases']['n']})"
    )
    print(
        f"abstention selected: {abstention['selected_signal']} >= "
        f"{abstention['selected_threshold']:.2f} "
        f"(coverage={summary['abstention_coverage']:.3f}, "
        f"accuracy_on_answered="
        f"{summary['abstention_accuracy_on_answered']:.3f}, "
        f"false_answer_rate={summary['abstention_false_answer_rate']:.3f})"
    )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    results = run_citation_evaluation(
        corpus_source=args.corpus_source,
        num_pdfs=args.num_pdfs,
        pdf_dir=args.pdf_dir,
        chunk_tokens=args.chunk_tokens,
        overlap_ratio=args.overlap_ratio,
        top_k=args.top_k,
        num_questions=args.num_questions,
        num_unanswerable=args.num_unanswerable,
        seed=args.seed,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        support_threshold=args.support_threshold,
        max_false_answer_rate=args.max_false_answer_rate,
        results_path=args.results,
        use_models=not args.no_models,
    )
    _print_summary(results, Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
