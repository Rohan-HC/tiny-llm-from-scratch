"""Evaluate the Phase 8 hybrid RAG stack with RAGAS-style metrics.

The evaluation builds a small QA set directly from the story corpus, runs
four retrieval pipelines (BM25, dense, hybrid RRF, and hybrid + rerank),
computes recall@k, MRR, and nDCG@k against the known relevant story, and
scores extractive answers with deterministic RAGAS-style faithfulness,
answer relevancy, context precision, and context recall metrics.

Run with ``python -m tiny_llm.rag_eval --no-models`` for a fast offline
evaluation using the hashing embedder and lexical reranker fallbacks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tiny_llm.rag import Document, DocumentStore, SearchResult
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    OFFLINE_ENV_VAR,
    Embedder,
    HybridRetriever,
    Reranker,
    build_rag_stack,
)

DEFAULT_RESULTS = "reports/phase8_rag_results.json"

_METHODS = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_EDGE_PUNCT_RE = re.compile(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9']+")
_MENTIONS_RE = re.compile(r"mentions\s+(.+?)\s*\??\s*$", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "mentions",
        "of",
        "on",
        "or",
        "she",
        "so",
        "story",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _content_words(text: str) -> list[str]:
    return [token for token in _tokenize(text) if token not in _STOPWORDS]


def _normalize_for_match(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", str(text).lower()).strip()


def _contains_phrase(normalized_text: str, normalized_phrase: str) -> bool:
    if not normalized_phrase:
        return False
    return f" {normalized_phrase} " in f" {normalized_text} "


def _clean_word(word: str) -> str:
    return _EDGE_PUNCT_RE.sub("", word)


def _extract_relevant_phrase(question: str) -> str:
    match = _MENTIONS_RE.search(str(question).strip())
    if not match:
        return ""
    return match.group(1).strip().strip("\"'“”‘’")


def _doc_candidates(
    document: Document,
    doc_lowers: dict[str, str],
    df: Counter[str],
) -> list[dict]:
    sentences = [
        " ".join(sentence.split())
        for sentence in _SENTENCE_RE.findall(document.text)
        if sentence.strip()
    ]
    scored: list[tuple[float, str, str]] = []
    for sentence in sentences:
        words = [_clean_word(word) for word in sentence.split()]
        words = [word for word in words if word]
        if len(words) < 4:
            continue
        best: tuple[float, str, str] | None = None
        for size in (5, 4):
            if len(words) < size:
                continue
            for start in range(len(words) - size + 1):
                window = words[start : start + size]
                content = [
                    word for word in window if word.lower() not in _STOPWORDS
                ]
                if len(content) < 2:
                    continue
                phrase = " ".join(window)
                phrase_norm = _normalize_for_match(phrase)
                if not phrase_norm:
                    continue
                unique = all(
                    not _contains_phrase(other, phrase_norm)
                    for other_id, other in doc_lowers.items()
                    if other_id != document.doc_id
                )
                rarity = sum(
                    1.0 / max(1, df.get(word.lower(), 1)) for word in content
                )
                score = rarity + 0.1 * size + (5.0 if unique else 0.0)
                if best is None or score > best[0]:
                    best = (score, phrase, sentence)
        if best is not None:
            scored.append(best)
    scored.sort(key=lambda item: (-item[0], item[1]))
    candidates: list[dict] = []
    seen: set[str] = set()
    for score, phrase, sentence in scored:
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {"phrase": phrase, "sentence": sentence, "score": score}
        )
        if len(candidates) >= 3:
            break
    if not candidates:
        words = [_clean_word(word) for word in document.text.split()]
        words = [word for word in words if word]
        phrase = " ".join(words[: min(6, len(words))]) or document.doc_id
        sentence = sentences[0] if sentences else document.text.strip()
        candidates.append(
            {"phrase": phrase, "sentence": sentence, "score": 0.0}
        )
    return candidates


def build_qa_set(
    store: DocumentStore,
    num_questions: int = 20,
    seed: int = 1337,
) -> list[dict]:
    """Build a deterministic QA set from distinctive corpus phrases."""
    documents = list(store.documents)
    if not documents or num_questions <= 0:
        return []
    rng = random.Random(seed)
    doc_lowers = {
        document.doc_id: _normalize_for_match(document.text)
        for document in documents
    }
    df: Counter[str] = Counter()
    for document in documents:
        for token in set(_tokenize(document.text)):
            df[token] += 1
    candidates_by_doc = {
        document.doc_id: _doc_candidates(document, doc_lowers, df)
        for document in documents
    }
    order = list(range(len(documents)))
    rng.shuffle(order)
    qa_set: list[dict] = []
    used_phrases: set[str] = set()
    for index in range(num_questions):
        cycle = index // len(order)
        document = documents[order[index % len(order)]]
        candidates = candidates_by_doc[document.doc_id]
        choice = None
        for offset in range(len(candidates)):
            candidate = candidates[(cycle + offset) % len(candidates)]
            if candidate["phrase"].lower() not in used_phrases:
                choice = candidate
                break
        if choice is None:
            choice = candidates[cycle % len(candidates)]
        used_phrases.add(choice["phrase"].lower())
        qa_set.append(
            {
                "question": f"Which story mentions {choice['phrase']}?",
                "relevant_doc_ids": [document.doc_id],
                "answer": choice["sentence"],
            }
        )
    return qa_set


def retrieval_metrics(
    ranked_ids: list[str],
    relevant_ids: list[str],
    k: int = 3,
) -> dict:
    """Compute recall@k, MRR@k, and nDCG@k for one ranked list."""
    relevant = set(relevant_ids)
    if k <= 0 or not relevant:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    deduped: list[str] = []
    seen: set[str] = set()
    for doc_id in ranked_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        deduped.append(doc_id)
    top = deduped[:k]
    hits = [doc_id for doc_id in top if doc_id in relevant]
    recall = len(hits) / len(relevant)
    mrr = 0.0
    for rank, doc_id in enumerate(top, start=1):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(top, start=1)
        if doc_id in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    ndcg = dcg / idcg if idcg > 0.0 else 0.0
    return {
        "recall_at_k": float(recall),
        "mrr": float(mrr),
        "ndcg_at_k": float(ndcg),
    }


def _embedding_similarity(
    question: str, answer: str, embedder: Embedder
) -> float:
    if not str(question).strip() or not str(answer).strip():
        return 0.0
    embeddings = np.asarray(
        embedder.embed([question, answer]), dtype=np.float32
    )
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        return 0.0
    q_vec = embeddings[0]
    a_vec = embeddings[1]
    q_norm = float(np.linalg.norm(q_vec))
    a_norm = float(np.linalg.norm(a_vec))
    if q_norm <= 0.0 or a_norm <= 0.0:
        return 0.0
    similarity = float(np.dot(q_vec, a_vec) / (q_norm * a_norm))
    return max(0.0, min(1.0, similarity))


def ragas_style_metrics(
    question: str,
    answer: str,
    contexts: list[str],
    embedder: Embedder,
) -> dict:
    """Compute deterministic RAGAS-style answer and context metrics."""
    context_texts = [str(context) for context in contexts]
    normalized_contexts = [
        _normalize_for_match(context) for context in context_texts
    ]
    answer_terms = set(_content_words(answer))
    if answer_terms:
        context_vocab: set[str] = set()
        for context in context_texts:
            context_vocab.update(_tokenize(context))
        present = sum(1 for term in answer_terms if term in context_vocab)
        faithfulness = present / len(answer_terms)
    else:
        faithfulness = 0.0
    answer_relevancy = _embedding_similarity(question, answer, embedder)
    phrase = _extract_relevant_phrase(question)
    if phrase:
        phrase_norm = _normalize_for_match(phrase)
        relevant_flags = [
            _contains_phrase(context, phrase_norm)
            for context in normalized_contexts
        ]
    else:
        question_terms = set(_content_words(question))
        if question_terms:
            threshold = max(1, math.ceil(len(question_terms) / 2))
            relevant_flags = []
            for context in context_texts:
                vocab = set(_tokenize(context))
                relevant_flags.append(
                    len(question_terms & vocab) >= threshold
                )
        else:
            relevant_flags = [False] * len(context_texts)
    context_precision = (
        sum(1 for flag in relevant_flags if flag) / len(relevant_flags)
        if relevant_flags
        else 0.0
    )
    context_recall = 1.0 if any(relevant_flags) else 0.0
    return {
        "faithfulness": float(faithfulness),
        "answer_relevancy": float(answer_relevancy),
        "context_precision": float(context_precision),
        "context_recall": float(context_recall),
    }


def _extractive_answer(question: str, contexts: list[str]) -> str:
    if not contexts:
        return ""
    top = str(contexts[0]).strip()
    if not top:
        return ""
    sentences = [
        " ".join(sentence.split())
        for sentence in _SENTENCE_RE.findall(top)
        if sentence.strip()
    ]
    if not sentences:
        return top
    question_terms = set(_content_words(question))
    phrase_norm = _normalize_for_match(_extract_relevant_phrase(question))
    best_sentence = sentences[0]
    best_score = -1.0
    for sentence in sentences:
        vocab = set(_tokenize(sentence))
        score = float(len(question_terms & vocab))
        if _contains_phrase(_normalize_for_match(sentence), phrase_norm):
            score += 10.0
        if score > best_score:
            best_score = score
            best_sentence = sentence
    return best_sentence


@contextmanager
def _offline_mode(enabled: bool):
    if not enabled:
        yield
        return
    previous = os.environ.get(OFFLINE_ENV_VAR)
    os.environ[OFFLINE_ENV_VAR] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(OFFLINE_ENV_VAR, None)
        else:
            os.environ[OFFLINE_ENV_VAR] = previous


def _select_best(retrieval: dict) -> str:
    """Pick the best method by recall, MRR, then nDCG; ties favor hybrid."""
    order = ("hybrid_rerank", "hybrid_rrf", "dense", "bm25")
    best = order[0]
    best_key: tuple[float, float, float] | None = None
    for method in order:
        metrics = retrieval[method]
        key = (
            metrics["recall_at_k"],
            metrics["mrr"],
            metrics["ndcg_at_k"],
        )
        if best_key is None or key > best_key:
            best_key = key
            best = method
    return best


def run_rag_evaluation(
    corpus_source="data/cleaned/val.txt",
    max_docs=40,
    corpus_dir="data/phase7/corpus",
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    reranker_model=DEFAULT_RERANKER_MODEL,
    device="auto",
    top_k=3,
    num_questions=20,
    seed=1337,
    results_path=DEFAULT_RESULTS,
    use_models=True,
) -> dict:
    """Run the full retrieval and RAGAS-style evaluation and write JSON."""
    with _offline_mode(not use_models):
        store, retriever, reranker = build_rag_stack(
            corpus_source=corpus_source,
            max_docs=max_docs,
            corpus_dir=corpus_dir,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            device=device,
            top_k=top_k,
        )
        qa_set = build_qa_set(store, num_questions=num_questions, seed=seed)
        searchers = {
            "bm25": lambda question: retriever.search_bm25(
                question, k=top_k
            ),
            "dense": lambda question: retriever.search_dense(
                question, k=top_k
            ),
            "hybrid_rrf": lambda question: retriever.search_hybrid(
                question, k=top_k
            ),
            "hybrid_rerank": lambda question: retriever.search(
                question, k=top_k, rerank=True
            ),
        }
        metric_sums = {
            method: {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
            for method in _METHODS
        }
        latency_sums = {method: 0.0 for method in _METHODS}
        hybrid_results: list[list[SearchResult]] = []
        for qa in qa_set:
            question = qa["question"]
            relevant_ids = qa["relevant_doc_ids"]
            for method in _METHODS:
                start = time.perf_counter()
                results = searchers[method](question)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                latency_sums[method] += elapsed_ms
                ranked_ids = [result.doc_id for result in results]
                metrics = retrieval_metrics(
                    ranked_ids, relevant_ids, k=top_k
                )
                for key in metric_sums[method]:
                    metric_sums[method][key] += metrics[key]
                if method == "hybrid_rerank":
                    hybrid_results.append(results)
        n = len(qa_set)
        retrieval = {
            method: {
                key: (
                    metric_sums[method][key] / n if n else 0.0
                )
                for key in ("recall_at_k", "mrr", "ndcg_at_k")
            }
            for method in _METHODS
        }
        latency_ms = {
            method: (latency_sums[method] / n if n else 0.0)
            for method in _METHODS
        }
        ragas_sums = {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }
        for qa, results in zip(qa_set, hybrid_results):
            contexts = [result.text for result in results]
            answer = _extractive_answer(qa["question"], contexts)
            metrics = ragas_style_metrics(
                qa["question"], answer, contexts, retriever.embedder
            )
            for key in ragas_sums:
                ragas_sums[key] += metrics[key]
        ragas_style = {
            key: (ragas_sums[key] / n if n else 0.0)
            for key in ragas_sums
        }
        ragas_style["n"] = n
        best_retriever = _select_best(retrieval)
        summary = {
            "best_retriever": best_retriever,
            "best_recall_at_k": retrieval[best_retriever]["recall_at_k"],
            "best_mrr": retrieval[best_retriever]["mrr"],
            "faithfulness": ragas_style["faithfulness"],
            "answer_relevancy": ragas_style["answer_relevancy"],
            "context_precision": ragas_style["context_precision"],
            "context_recall": ragas_style["context_recall"],
        }
        config = {
            "corpus_source": str(corpus_source),
            "max_docs": int(max_docs),
            "embedding_model": embedding_model,
            "embedding_backend": retriever.embedder.backend,
            "reranker_model": reranker_model,
            "reranker_backend": reranker.backend,
            "vector_store": "chromadb",
            "top_k": int(top_k),
            "num_questions": int(num_questions),
            "seed": int(seed),
        }
        results = {
            "config": config,
            "retrieval": retrieval,
            "ragas_style": ragas_style,
            "latency_ms": latency_ms,
            "summary": summary,
        }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Phase 8 hybrid RAG stack with RAGAS-style metrics."
        )
    )
    parser.add_argument("--corpus-source", default="data/cleaned/val.txt")
    parser.add_argument("--max-docs", type=int, default=40)
    parser.add_argument("--corpus-dir", default="data/phase7/corpus")
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL
    )
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--num-questions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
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


def _print_summary(results: dict, results_path: Path) -> None:
    config = results["config"]
    top_k = config["top_k"]
    print(
        f"embedding backend: {config['embedding_backend']} "
        f"({config['embedding_model']})"
    )
    print(
        f"reranker backend: {config['reranker_backend']} "
        f"({config['reranker_model']})"
    )
    print(
        f"questions: {config['num_questions']} "
        f"(top_k={top_k}, seed={config['seed']})"
    )
    for method in _METHODS:
        metrics = results["retrieval"][method]
        latency = results["latency_ms"][method]
        print(
            f"{method}: recall@{top_k}={metrics['recall_at_k']:.3f} "
            f"mrr={metrics['mrr']:.3f} "
            f"ndcg@{top_k}={metrics['ndcg_at_k']:.3f} "
            f"latency={latency:.2f}ms"
        )
    ragas = results["ragas_style"]
    print(
        f"ragas-style: faithfulness={ragas['faithfulness']:.3f} "
        f"answer_relevancy={ragas['answer_relevancy']:.3f} "
        f"context_precision={ragas['context_precision']:.3f} "
        f"context_recall={ragas['context_recall']:.3f} "
        f"(n={ragas['n']})"
    )
    summary = results["summary"]
    print(
        f"best retriever: {summary['best_retriever']} "
        f"(recall@{top_k}={summary['best_recall_at_k']:.3f}, "
        f"mrr={summary['best_mrr']:.3f})"
    )
    print(f"results: {results_path}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    results = run_rag_evaluation(
        corpus_source=args.corpus_source,
        max_docs=args.max_docs,
        corpus_dir=args.corpus_dir,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        top_k=args.top_k,
        num_questions=args.num_questions,
        seed=args.seed,
        results_path=args.results,
        use_models=not args.no_models,
    )
    _print_summary(results, Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
