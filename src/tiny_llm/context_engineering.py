"""Phase 9 context engineering: trimming, compaction, and dynamic retrieval.

Long conversations and retrieved documents compete for the same context
window. This module implements three context strategies on top of the
Phase 7/8 story corpus and retrievers:

* :func:`trim_messages` -- drop the oldest messages until a token budget is
  met, keeping the system prompt and the latest turn.
* :func:`compact_messages` -- summarize older turns (extractive by default,
  or with a pluggable LLM summarizer) and keep only the most recent turns.
* :class:`DynamicRetriever` -- skip retrieval for chit-chat and pack only
  the most relevant, sentence-compressed documents into a token budget.
* :class:`ContextEngine` -- assemble a prompt with one of the strategies
  (``trimming_only``, ``compaction``, ``dynamic_retrieval``).

The CLI evaluates the strategies on a small QA set built from the story
corpus and writes ``reports/phase9_context_results.json`` with token usage,
token savings, retrieval hit rate, and extractive answer quality.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .rag import BM25Retriever, Document, DocumentStore, build_corpus
from .rag_eval import build_qa_set

DEFAULT_RESULTS = "reports/phase9_context_results.json"
DEFAULT_CORPUS_DIR = "data/phase7/corpus"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_WORD_RE = re.compile(r"[a-z0-9']+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9']+")

_STOPWORDS = frozenset(
    {
        "a", "about", "after", "again", "all", "also", "am", "an", "and",
        "answer", "any", "are", "as", "asked", "at", "be", "because",
        "been", "before", "being", "between", "both", "but", "by", "can",
        "could", "did", "do", "does", "doing", "done", "down", "during",
        "each", "explain", "few", "find", "for", "from", "further", "get",
        "give", "go", "going", "got", "had", "has", "have", "having", "he",
        "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just",
        "know", "like", "list", "look", "made", "make", "me", "more",
        "most", "my", "myself", "new", "no", "nor", "not", "now", "of",
        "off", "old", "on", "once", "one", "only", "or", "other", "our",
        "ours", "ourselves", "out", "over", "own", "please", "regarding",
        "said", "same", "saw", "say", "says", "search", "see", "seen",
        "she", "should", "show", "so", "some", "story", "stories", "such",
        "take", "tell", "than", "that", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those",
        "through", "time", "to", "took", "too", "under", "until", "up",
        "user", "very", "want", "wanted", "was", "we", "went", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why",
        "will", "with", "would", "you", "your", "yours", "yourself",
        "yourselves",
    }
)


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(str(text).lower())


def _content_words(text: str) -> list[str]:
    return [token for token in _tokenize(text) if token not in _STOPWORDS]


def _normalize(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", str(text).lower()).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into whitespace-normalized sentences."""
    sentences: list[str] = []
    for match in _SENTENCE_RE.findall(str(text)):
        sentence = " ".join(match.split())
        if sentence:
            sentences.append(sentence)
    return sentences


def count_tokens(text: str, tokenizer=None) -> int:
    """Count tokens with a BPE tokenizer, falling back to whitespace words."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(str(text)))
        except Exception:
            pass
    return len(str(text).split())


def count_messages_tokens(messages: list[dict], tokenizer=None) -> int:
    """Count tokens in chat messages, including a small per-message overhead."""
    total = 0
    for message in messages:
        content = str(message.get("content", ""))
        total += count_tokens(content, tokenizer) + 2
    return total


def truncate_text(text: str, max_tokens: int, tokenizer=None) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens (word boundary)."""
    if max_tokens <= 0:
        return ""
    text = str(text)
    if count_tokens(text, tokenizer) <= max_tokens:
        return text
    words = text.split()
    low, high = 0, len(words)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = " ".join(words[:mid])
        if count_tokens(candidate, tokenizer) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    if low == 0 and tokenizer is not None:
        chars = list(text)
        char_low, char_high = 0, len(chars)
        while char_low < char_high:
            mid = (char_low + char_high + 1) // 2
            if count_tokens("".join(chars[:mid]), tokenizer) <= max_tokens:
                char_low = mid
            else:
                char_high = mid - 1
        return "".join(chars[:char_low])
    return " ".join(words[:low])


def _as_segments(messages) -> list[tuple[str, str]]:
    if isinstance(messages, str):
        return [("assistant", messages)]
    segments: list[tuple[str, str]] = []
    for item in messages or []:
        if isinstance(item, dict):
            segments.append(
                (str(item.get("role", "assistant")), str(item.get("content", "")))
            )
        else:
            segments.append(("assistant", str(item)))
    return segments


def extractive_summary(
    messages,
    max_words: int = 60,
    query: str | None = None,
) -> str:
    """Deterministically summarize messages by selecting salient sentences.

    Sentences are scored by overlap with ``query`` content words, role
    weight (user turns slightly higher), and recency. Selected sentences are
    emitted in their original order up to ``max_words`` words.
    """
    if max_words <= 0:
        return ""
    segments = _as_segments(messages)
    query_terms = set(_content_words(query or ""))
    candidates: list[tuple[float, int, str]] = []
    order = 0
    total_segments = max(1, len(segments))
    for segment_index, (role, text) in enumerate(segments):
        for sentence in split_sentences(text):
            words = sentence.split()
            if len(words) < 3:
                continue
            terms = set(_content_words(sentence))
            overlap = len(terms & query_terms) if query_terms else 0.0
            role_weight = 1.2 if role == "user" else 1.0
            recency = 0.5 * (segment_index + 1) / total_segments
            score = 2.0 * overlap + role_weight + recency
            candidates.append((score, order, sentence))
            order += 1
    if not candidates:
        joined = " ".join(
            " ".join(text.split()) for _, text in segments if str(text).strip()
        )
        return truncate_text(joined, max_words, tokenizer=None)
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, str]] = []
    used = 0
    for _, position, sentence in candidates:
        words = sentence.split()
        if used + len(words) <= max_words:
            chosen.append((position, sentence))
            used += len(words)
        elif not chosen:
            chosen.append((position, " ".join(words[:max_words])))
            used = max_words
            break
        if used >= max_words:
            break
    chosen.sort(key=lambda item: item[0])
    summary = " ".join(sentence for _, sentence in chosen).strip()
    if not summary:
        first = segments[0][1] if segments else ""
        summary = truncate_text(first, max_words, tokenizer=None)
    return summary


def summarize_turns(
    messages,
    max_words: int = 60,
    query: str | None = None,
) -> str:
    """Alias for :func:`extractive_summary` used by memory v2."""
    return extractive_summary(messages, max_words=max_words, query=query)


@dataclass
class ExtractiveSummarizer:
    """Deterministic extractive summarizer for chat turns."""

    max_words: int = 60

    def summarize(
        self,
        messages,
        query: str | None = None,
        max_words: int | None = None,
    ) -> str:
        limit = self.max_words if max_words is None else int(max_words)
        return extractive_summary(messages, max_words=limit, query=query)


class LLMSummarizer:
    """Summarize turns with a generator callable, falling back to extractive.

    ``generator`` may be a callable taking a prompt string and returning a
    string or an object with a ``text`` attribute, or an object exposing
    ``generate(prompt)``. Any error or empty response falls back to
    :class:`ExtractiveSummarizer`.
    """

    def __init__(
        self,
        generator,
        max_words: int = 60,
        fallback: ExtractiveSummarizer | None = None,
    ) -> None:
        self.generator = generator
        self.max_words = int(max_words)
        self.fallback = fallback or ExtractiveSummarizer(max_words=self.max_words)

    def _call(self, prompt: str) -> str:
        if callable(self.generator):
            result = self.generator(prompt)
        else:
            result = self.generator.generate(prompt)
        text = getattr(result, "text", result)
        return " ".join(str(text or "").split())

    def summarize(
        self,
        messages,
        query: str | None = None,
        max_words: int | None = None,
    ) -> str:
        limit = self.max_words if max_words is None else int(max_words)
        segments = _as_segments(messages)
        transcript = "\n".join(
            f"{role}: {text}" for role, text in segments if str(text).strip()
        )
        prompt = (
            "Summarize the conversation below in at most "
            f"{limit} words. Keep names, facts, and decisions.\n"
            f"Conversation:\n{transcript}\nSummary:"
        )
        try:
            summary = self._call(prompt)
        except Exception:
            summary = ""
        if not summary:
            return self.fallback.summarize(
                messages, query=query, max_words=limit
            )
        return truncate_text(summary, limit, tokenizer=None)


def trim_messages(
    messages: list[dict],
    max_tokens: int,
    tokenizer=None,
    keep_system: bool = True,
    min_messages: int = 1,
) -> list[dict]:
    """Drop the oldest messages until the token budget is met."""
    if max_tokens <= 0:
        return []
    msgs = [dict(message) for message in messages]
    system: list[dict] = []
    rest: list[dict] = []
    for message in msgs:
        if keep_system and message.get("role") == "system":
            system.append(message)
        else:
            rest.append(message)
    kept = list(rest)
    while (
        len(kept) > max(0, min_messages)
        and count_messages_tokens(system + kept, tokenizer) > max_tokens
    ):
        kept.pop(0)
    result = system + kept
    if result and count_messages_tokens(result, tokenizer) > max_tokens:
        system_tokens = count_messages_tokens(system, tokenizer)
        remaining = max(0, max_tokens - system_tokens)
        if kept:
            last = dict(kept[-1])
            last["content"] = truncate_text(
                str(last.get("content", "")),
                max(0, remaining - 2),
                tokenizer,
            )
            result = system + kept[:-1] + [last]
        else:
            result = system
    return result


@dataclass
class CompactionResult:
    """Result of compacting a message list to a token budget."""

    messages: list[dict]
    summary: str
    tokens_before: int
    tokens_after: int
    compacted: bool
    dropped_messages: int = 0

    def to_dict(self) -> dict:
        return {
            "messages": [dict(message) for message in self.messages],
            "summary": self.summary,
            "tokens_before": int(self.tokens_before),
            "tokens_after": int(self.tokens_after),
            "compacted": bool(self.compacted),
            "dropped_messages": int(self.dropped_messages),
        }


def compact_messages(
    messages: list[dict],
    max_tokens: int,
    tokenizer=None,
    summarizer=None,
    keep_recent: int = 2,
    keep_system: bool = True,
) -> CompactionResult:
    """Summarize older turns and keep the most recent turns within budget."""
    msgs = [dict(message) for message in messages]
    before = count_messages_tokens(msgs, tokenizer)
    if max_tokens <= 0:
        return CompactionResult([], "", before, 0, True, len(msgs))
    if before <= max_tokens:
        return CompactionResult(msgs, "", before, before, False, 0)
    system: list[dict] = []
    rest: list[dict] = []
    for message in msgs:
        if keep_system and message.get("role") == "system":
            system.append(message)
        else:
            rest.append(message)
    keep_recent = max(0, int(keep_recent))
    recent = rest[-keep_recent:] if keep_recent > 0 else []
    older = rest[:-keep_recent] if keep_recent > 0 else rest
    summarizer = summarizer or ExtractiveSummarizer()
    summary = summarizer.summarize(older) if older else ""
    summary_msg = (
        {"role": "system", "content": f"Summary of earlier conversation: {summary}"}
        if summary
        else None
    )
    result = system + ([summary_msg] if summary_msg is not None else []) + recent
    while (
        len(recent) > 1
        and count_messages_tokens(result, tokenizer) > max_tokens
    ):
        recent = recent[1:]
        result = (
            system
            + ([summary_msg] if summary_msg is not None else [])
            + recent
        )
    if count_messages_tokens(result, tokenizer) > max_tokens and summary_msg:
        available = (
            max_tokens
            - count_messages_tokens(system + recent, tokenizer)
            - 2
            - count_tokens("Summary of earlier conversation: ", tokenizer)
        )
        if available <= 0:
            result = system + recent
        else:
            shortened = truncate_text(summary, available, tokenizer)
            summary_msg = {
                "role": "system",
                "content": f"Summary of earlier conversation: {shortened}",
            }
            result = system + [summary_msg] + recent
    if result and count_messages_tokens(result, tokenizer) > max_tokens:
        system_tokens = count_messages_tokens(system, tokenizer)
        remaining = max(0, max_tokens - system_tokens)
        if recent:
            last = dict(recent[-1])
            last["content"] = truncate_text(
                str(last.get("content", "")),
                max(0, remaining - 2),
                tokenizer,
            )
            result = system + recent[:-1] + [last]
    after = count_messages_tokens(result, tokenizer)
    return CompactionResult(
        messages=result,
        summary=summary,
        tokens_before=before,
        tokens_after=after,
        compacted=True,
        dropped_messages=len(older),
    )


def compress_document(
    text: str,
    query: str,
    max_tokens: int,
    tokenizer=None,
) -> str:
    """Select the query-relevant sentences of a document within a budget."""
    if max_tokens <= 0:
        return ""
    text = str(text)
    if count_tokens(text, tokenizer) <= max_tokens:
        return text
    sentences = split_sentences(text)
    if not sentences:
        return truncate_text(text, max_tokens, tokenizer)
    query_terms = set(_content_words(query))
    query_norm = _normalize(query)
    query_tokens = _tokenize(query)
    scored: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        terms = set(_content_words(sentence))
        overlap = len(terms & query_terms) if query_terms else 0.0
        bonus = 0.0
        if query_norm and len(query_norm) >= 4:
            if query_norm in _normalize(sentence):
                bonus += 4.0
        sentence_norm = " " + " ".join(_tokenize(sentence)) + " "
        for size, weight in ((2, 0.5), (3, 1.0)):
            if len(query_tokens) < size:
                continue
            seen: set[str] = set()
            for start in range(len(query_tokens) - size + 1):
                gram = " ".join(query_tokens[start : start + size])
                if gram in seen:
                    continue
                seen.add(gram)
                if f" {gram} " in sentence_norm:
                    bonus += weight
        position = 0.2 * (1.0 - index / max(1, len(sentences)))
        scored.append((2.0 * overlap + bonus + position, index, sentence))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, str]] = []
    used = 0
    for _, index, sentence in scored:
        tokens = count_tokens(sentence, tokenizer)
        if used + tokens <= max_tokens:
            chosen.append((index, sentence))
            used += tokens
        elif not chosen:
            chosen.append((index, truncate_text(sentence, max_tokens, tokenizer)))
            break
    chosen.sort(key=lambda item: item[0])
    return " ".join(sentence for _, sentence in chosen).strip()


def needs_retrieval(query: str) -> bool:
    """Heuristic: return False for greetings, thanks, and history questions."""
    text = " ".join(str(query or "").strip().lower().split())
    if not text:
        return False
    if text in {
        "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "yes",
        "no", "bye", "goodbye", "great", "nice", "cool",
    }:
        return False
    if re.search(
        r"\b(we (just )?(discuss(ed)?|talk(ed)? about|said)|earlier|"
        r"previous(ly)?|just said|so far)\b",
        text,
    ):
        return False
    if re.fullmatch(r"(what is|calculate|compute)\s+[\d\s+\-*/().%?]+", text):
        return False
    if len(text.split()) <= 2 and not re.search(
        r"\b(story|stories|who|what|where|when|why|how|which)\b", text
    ):
        return False
    return True


@dataclass
class RetrievedDocument:
    """One document packed into a context window."""

    doc_id: str
    text: str
    score: float
    tokens: int

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "score": float(self.score),
            "tokens": int(self.tokens),
        }


class DynamicRetriever:
    """Retrieve, compress, and pack documents into a token budget."""

    def __init__(
        self,
        retriever,
        tokenizer=None,
        top_k: int = 3,
        max_doc_tokens: int = 120,
        compress: bool = True,
    ) -> None:
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.top_k = int(top_k)
        self.max_doc_tokens = int(max_doc_tokens)
        self.compress = bool(compress)

    def retrieve(
        self,
        query: str,
        budget_tokens: int,
        k: int | None = None,
        force: bool = False,
    ) -> dict:
        if budget_tokens <= 0:
            return {
                "documents": [],
                "tokens": 0,
                "skipped": True,
                "reason": "zero_budget",
                "candidates": 0,
            }
        if not force and not needs_retrieval(query):
            return {
                "documents": [],
                "tokens": 0,
                "skipped": True,
                "reason": "no_retrieval_needed",
                "candidates": 0,
            }
        limit = self.top_k if k is None else int(k)
        if limit <= 0:
            return {
                "documents": [],
                "tokens": 0,
                "skipped": True,
                "reason": "zero_k",
                "candidates": 0,
            }
        results = self.retriever.search(query, k=limit)
        documents: list[RetrievedDocument] = []
        used = 0
        for result in results:
            if used >= budget_tokens:
                break
            remaining = budget_tokens - used
            doc_budget = min(self.max_doc_tokens, remaining)
            if doc_budget <= 0:
                break
            if self.compress:
                text = compress_document(
                    result.text, query, doc_budget, self.tokenizer
                )
            else:
                text = truncate_text(result.text, doc_budget, self.tokenizer)
            tokens = count_tokens(text, self.tokenizer)
            if tokens <= 0:
                continue
            documents.append(
                RetrievedDocument(
                    doc_id=result.doc_id,
                    text=text,
                    score=float(result.score),
                    tokens=tokens,
                )
            )
            used += tokens
        return {
            "documents": documents,
            "tokens": used,
            "skipped": False,
            "reason": "retrieved",
            "candidates": len(results),
        }


@dataclass
class ContextConfig:
    """Configuration for one context strategy."""

    strategy: str = "dynamic_retrieval"
    history_budget: int = 200
    doc_budget: int = 300
    top_k: int = 3
    max_doc_tokens: int = 100
    keep_recent: int = 2
    compress_docs: bool = True
    skip_retrieval: bool = True
    system_prompt: str = (
        "You are StoryDesk, a careful assistant for a small library of stories. "
        "Answer using only the provided documents."
    )


STRATEGY_CONFIGS: dict[str, ContextConfig] = {
    "trimming_only": ContextConfig(
        strategy="trimming_only",
        history_budget=300,
        doc_budget=300,
        top_k=3,
        max_doc_tokens=100,
        keep_recent=2,
        compress_docs=False,
        skip_retrieval=False,
    ),
    "compaction": ContextConfig(
        strategy="compaction",
        history_budget=120,
        doc_budget=300,
        top_k=3,
        max_doc_tokens=100,
        keep_recent=2,
        compress_docs=False,
        skip_retrieval=False,
    ),
    "dynamic_retrieval": ContextConfig(
        strategy="dynamic_retrieval",
        history_budget=120,
        doc_budget=200,
        top_k=2,
        max_doc_tokens=100,
        keep_recent=2,
        compress_docs=True,
        skip_retrieval=True,
    ),
}


class ContextEngine:
    """Assemble a prompt using trimming, compaction, or dynamic retrieval."""

    def __init__(
        self,
        retriever,
        tokenizer=None,
        summarizer=None,
    ) -> None:
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.summarizer = summarizer or ExtractiveSummarizer()

    def build_context(
        self,
        query: str,
        messages: list[dict] | None = None,
        config: ContextConfig | None = None,
    ) -> dict:
        config = config or STRATEGY_CONFIGS["dynamic_retrieval"]
        messages = [dict(message) for message in (messages or [])]
        conversation = messages + [{"role": "user", "content": query}]
        summary = ""
        if config.strategy == "trimming_only":
            history = trim_messages(
                conversation,
                config.history_budget,
                tokenizer=self.tokenizer,
            )
        else:
            compacted = compact_messages(
                conversation,
                config.history_budget,
                tokenizer=self.tokenizer,
                summarizer=self.summarizer,
                keep_recent=config.keep_recent,
            )
            history = compacted.messages
            summary = compacted.summary
        dynamic = DynamicRetriever(
            self.retriever,
            tokenizer=self.tokenizer,
            top_k=config.top_k,
            max_doc_tokens=config.max_doc_tokens,
            compress=config.compress_docs,
        )
        retrieved = dynamic.retrieve(
            query,
            config.doc_budget,
            force=not config.skip_retrieval,
        )
        history_tokens = count_messages_tokens(history, self.tokenizer)
        doc_tokens = int(retrieved["tokens"])
        doc_block = "\n\n".join(
            f"[{doc.doc_id}] {doc.text}" for doc in retrieved["documents"]
        )
        history_block = "\n".join(
            f"{message.get('role', 'user')}: {message.get('content', '')}"
            for message in history
        )
        prompt = (
            f"System: {config.system_prompt}\n"
            f"Conversation:\n{history_block}\n"
            f"Documents:\n{doc_block or '(none)'}\n"
            f"Question: {query}\nAnswer:"
        )
        prompt_tokens = count_tokens(prompt, self.tokenizer)
        return {
            "strategy": config.strategy,
            "prompt": prompt,
            "tokens": prompt_tokens,
            "history_tokens": history_tokens,
            "doc_tokens": doc_tokens,
            "documents": [doc.to_dict() for doc in retrieved["documents"]],
            "doc_ids": [doc.doc_id for doc in retrieved["documents"]],
            "skipped_retrieval": bool(retrieved["skipped"]),
            "retrieval_reason": retrieved["reason"],
            "summary": summary,
            "history": history,
            "config": {
                "history_budget": config.history_budget,
                "doc_budget": config.doc_budget,
                "top_k": config.top_k,
                "max_doc_tokens": config.max_doc_tokens,
                "keep_recent": config.keep_recent,
                "compress_docs": config.compress_docs,
                "skip_retrieval": config.skip_retrieval,
            },
        }


def extractive_answer(question: str, contexts: list[str]) -> str:
    """Pick the best answer sentence from the provided contexts."""
    if not contexts:
        return ""
    sentences: list[str] = []
    for context in contexts:
        sentences.extend(split_sentences(str(context)))
    if not sentences:
        return " ".join(str(contexts[0]).split())
    question_terms = set(_content_words(question))
    question_norm = _normalize(question)
    best_sentence = sentences[0]
    best_score = -1.0
    for sentence in sentences:
        vocab = set(_tokenize(sentence))
        score = float(len(question_terms & vocab))
        if question_norm and len(question_norm) >= 4:
            if question_norm in _normalize(sentence):
                score += 10.0
        if score > best_score:
            best_score = score
            best_sentence = sentence
    return best_sentence


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token-level F1 between two strings."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts: dict[str, int] = {}
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    ref_counts: dict[str, int] = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    overlap = sum(
        min(count, ref_counts.get(token, 0))
        for token, count in pred_counts.items()
    )
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _build_history() -> list[dict]:
    """Deterministic multi-turn history used by the context evaluation."""
    turns = [
        ("user", "Hello! Can you help me explore the story library?"),
        (
            "assistant",
            "Of course. I can search the stories, summarize a story, or "
            "answer questions about characters and events.",
        ),
        ("user", "What kinds of stories are in the library?"),
        (
            "assistant",
            "The library contains short children's stories about animals, "
            "friends, families, toys, parks, and everyday adventures.",
        ),
        ("user", "Earlier we talked about a dog in the park."),
        (
            "assistant",
            "Yes, several stories feature dogs playing in parks with their "
            "friends and owners.",
        ),
        ("user", "Can you remind me what tools you have?"),
        (
            "assistant",
            "I can search the corpus, fetch a story by id, list stories, "
            "and use a calculator for arithmetic.",
        ),
        ("user", "Thanks. I will ask about specific stories next."),
        (
            "assistant",
            "Sounds good. Ask about any character, object, or event and I "
            "will look it up in the library.",
        ),
        ("user", "One more thing: please keep answers short and grounded."),
        (
            "assistant",
            "Understood. I will answer using only the retrieved stories and "
            "keep the response concise.",
        ),
    ]
    return [{"role": role, "content": content} for role, content in turns]


def _evaluate_strategy(
    name: str,
    config: ContextConfig,
    qa_set: list[dict],
    engine: ContextEngine,
    history: list[dict],
) -> dict:
    records: list[dict] = []
    for item in qa_set:
        question = item["question"]
        context = engine.build_context(question, history, config)
        contexts = [doc["text"] for doc in context["documents"]]
        answer = extractive_answer(question, contexts)
        reference = item.get("answer", "")
        f1 = token_f1(answer, reference)
        relevant = set(item.get("relevant_doc_ids", []))
        hit = bool(relevant & set(context["doc_ids"]))
        records.append(
            {
                "question": question,
                "answer": answer,
                "reference": reference,
                "f1": float(f1),
                "retrieval_hit": hit,
                "tokens": int(context["tokens"]),
                "history_tokens": int(context["history_tokens"]),
                "doc_tokens": int(context["doc_tokens"]),
                "doc_ids": list(context["doc_ids"]),
                "skipped_retrieval": bool(context["skipped_retrieval"]),
                "summary": context["summary"],
            }
        )
    n = len(records) or 1
    return {
        "strategy": name,
        "config": config.__dict__.copy(),
        "num_queries": len(records),
        "mean_tokens": sum(r["tokens"] for r in records) / n,
        "mean_history_tokens": sum(r["history_tokens"] for r in records) / n,
        "mean_doc_tokens": sum(r["doc_tokens"] for r in records) / n,
        "mean_f1": sum(r["f1"] for r in records) / n,
        "exact_match_rate": sum(1 for r in records if r["f1"] >= 0.999) / n,
        "retrieval_hit_rate": sum(1 for r in records if r["retrieval_hit"]) / n,
        "skip_rate": sum(1 for r in records if r["skipped_retrieval"]) / n,
        "records": records,
    }


def _evaluate_mixed(
    name: str,
    config: ContextConfig,
    qa_set: list[dict],
    engine: ContextEngine,
    history: list[dict],
) -> dict:
    queries = [item["question"] for item in qa_set] + [
        "hello",
        "thanks",
        "what did we just discuss?",
        "calculate 2 + 2",
    ]
    tokens: list[int] = []
    skipped = 0
    for query in queries:
        context = engine.build_context(query, history, config)
        tokens.append(int(context["tokens"]))
        if context["skipped_retrieval"]:
            skipped += 1
    n = len(tokens) or 1
    return {
        "strategy": name,
        "num_queries": len(tokens),
        "mean_tokens": sum(tokens) / n,
        "skip_rate": skipped / n,
        "skipped": skipped,
    }


def run_context_evaluation(
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    num_questions: int = 12,
    seed: int = 1337,
    results_path: str | Path | None = DEFAULT_RESULTS,
) -> dict:
    """Evaluate trimming, compaction, and dynamic retrieval on a QA set."""
    store, retriever = build_corpus(corpus_dir=corpus_dir)
    tokenizer = None
    tokenizer_file = Path(tokenizer_path)
    if tokenizer_file.exists():
        from .tokenizer import BPETokenizer

        tokenizer = BPETokenizer.load(tokenizer_file)
    qa_set = build_qa_set(store, num_questions=num_questions, seed=seed)
    history = _build_history()
    engine = ContextEngine(retriever, tokenizer=tokenizer)
    strategies: dict[str, dict] = {}
    mixed: dict[str, dict] = {}
    for name, config in STRATEGY_CONFIGS.items():
        strategies[name] = _evaluate_strategy(
            name, config, qa_set, engine, history
        )
        mixed[name] = _evaluate_mixed(name, config, qa_set, engine, history)
    baseline = strategies["trimming_only"]
    baseline_tokens = baseline["mean_tokens"] or 1.0
    for name, result in strategies.items():
        result["token_savings_vs_trimming"] = (
            1.0 - result["mean_tokens"] / baseline_tokens
        )
    baseline_mixed = mixed["trimming_only"]["mean_tokens"] or 1.0
    for name, result in mixed.items():
        result["token_savings_vs_trimming"] = (
            1.0 - result["mean_tokens"] / baseline_mixed
        )
    best_quality = max(
        strategies.items(), key=lambda item: (item[1]["mean_f1"], -item[1]["mean_tokens"])
    )
    best_savings = max(
        strategies.items(),
        key=lambda item: item[1]["token_savings_vs_trimming"],
    )
    summary = {
        "num_questions": len(qa_set),
        "tokenizer": "bpe" if tokenizer is not None else "words",
        "trimming_only_mean_tokens": baseline["mean_tokens"],
        "trimming_only_mean_f1": baseline["mean_f1"],
        "compaction_mean_tokens": strategies["compaction"]["mean_tokens"],
        "compaction_token_savings": strategies["compaction"][
            "token_savings_vs_trimming"
        ],
        "compaction_mean_f1": strategies["compaction"]["mean_f1"],
        "dynamic_mean_tokens": strategies["dynamic_retrieval"]["mean_tokens"],
        "dynamic_token_savings": strategies["dynamic_retrieval"][
            "token_savings_vs_trimming"
        ],
        "dynamic_mean_f1": strategies["dynamic_retrieval"]["mean_f1"],
        "dynamic_mixed_token_savings": mixed["dynamic_retrieval"][
            "token_savings_vs_trimming"
        ],
        "dynamic_mixed_skip_rate": mixed["dynamic_retrieval"]["skip_rate"],
        "best_quality_strategy": best_quality[0],
        "best_savings_strategy": best_savings[0],
    }
    verdict = (
        f"Dynamic retrieval saves {summary['dynamic_token_savings'] * 100:.1f}% "
        f"tokens vs trimming-only at F1 {summary['dynamic_mean_f1']:.2f} "
        f"(trimming {summary['trimming_only_mean_f1']:.2f}); compaction saves "
        f"{summary['compaction_token_savings'] * 100:.1f}%."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "corpus_dir": str(corpus_dir),
            "tokenizer_path": str(tokenizer_path),
            "num_questions": int(num_questions),
            "seed": int(seed),
            "strategies": {
                name: config.__dict__.copy()
                for name, config in STRATEGY_CONFIGS.items()
            },
        },
        "qa_set": qa_set,
        "strategies": strategies,
        "mixed": mixed,
        "examples": [
            {
                "question": record["question"],
                "answer": record["answer"],
                "reference": record["reference"],
                "f1": record["f1"],
                "tokens": record["tokens"],
                "doc_ids": record["doc_ids"],
            }
            for record in strategies["dynamic_retrieval"]["records"][:3]
        ],
    }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate context trimming, compaction, and dynamic retrieval "
            "on the StoryDesk story corpus."
        )
    )
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--num-questions", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_context_evaluation(
            corpus_dir=args.corpus_dir,
            tokenizer_path=args.tokenizer,
            num_questions=args.num_questions,
            seed=args.seed,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Trimming-only: {summary['trimming_only_mean_tokens']:.1f} tokens, "
        f"F1 {summary['trimming_only_mean_f1']:.3f}"
    )
    print(
        f"Compaction: {summary['compaction_mean_tokens']:.1f} tokens "
        f"({summary['compaction_token_savings'] * 100:.1f}% saved), "
        f"F1 {summary['compaction_mean_f1']:.3f}"
    )
    print(
        f"Dynamic retrieval: {summary['dynamic_mean_tokens']:.1f} tokens "
        f"({summary['dynamic_token_savings'] * 100:.1f}% saved), "
        f"F1 {summary['dynamic_mean_f1']:.3f}, "
        f"mixed skip rate {summary['dynamic_mixed_skip_rate'] * 100:.1f}%"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
