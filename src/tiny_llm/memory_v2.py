"""Phase 9 memory v2: semantic long-term memory and turn summarization.

Phase 8's :class:`~tiny_llm.memory.LongTermMemory` retrieves facts by
content-word overlap, which misses paraphrases ("squirrel hide nuts" vs a
fact phrased differently). Memory v2 keeps the short-term window and the
agent wrapper shape but upgrades long-term memory with dense embeddings
from :class:`~tiny_llm.rag_v2.Embedder` (``all-MiniLM-L6-v2`` with a
deterministic hashing fallback) and adds extractive/LLM summarization of
short-term turns into compact summary memories.

The CLI runs the Phase 8 four-turn memory demo with the new agent and a
harder 20-query paraphrase recall benchmark comparing keyword, semantic,
and semantic+summary retrieval, then writes
``reports/phase9_memory_results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .agent import AgentConfig, CompliantStubGenerator, GuardedAgent, RulePlanner
from .context_engineering import (
    ExtractiveSummarizer,
    LLMSummarizer,
    summarize_turns,
)
from .memory import (
    DEMO_QUERIES,
    MemoryItem,
    ShortTermMemory,
    _QuestionPlanner,
    _content_words,
    _load_store_and_retriever,
)
from .rag_v2 import OFFLINE_ENV_VAR, Embedder

DEFAULT_RESULTS = "reports/phase9_memory_results.json"
DEFAULT_CORPUS_DIR = "data/phase7/corpus"
PHASE8_DEMO_RECALL_HIT_RATE = 0.5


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


class SemanticLongTermMemory:
    """Fact store with dense-embedding search and optional JSON persistence."""

    def __init__(
        self,
        embedder=None,
        path: str | Path | None = None,
    ) -> None:
        self.embedder = embedder if embedder is not None else Embedder()
        self.path: Path | None = Path(path) if path is not None else None
        self._items: list[MemoryItem] = []
        self._embeddings: dict[str, np.ndarray] = {}
        self._next_id = 1
        if self.path is not None and self.path.exists():
            self._load()

    @property
    def backend(self) -> str:
        return str(getattr(self.embedder, "backend", "unknown"))

    def _load(self) -> None:
        assert self.path is not None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if isinstance(payload, dict):
            raw_items = payload.get("items", payload.get("memories", []))
        elif isinstance(payload, list):
            raw_items = payload
        else:
            raw_items = []
        if not isinstance(raw_items, list):
            return
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            text = entry.get("text")
            if not isinstance(text, str):
                continue
            memory_id = entry.get("memory_id")
            if not isinstance(memory_id, str) or not memory_id:
                memory_id = self._new_id()
            metadata = entry.get("metadata")
            try:
                created_at = float(entry.get("created_at", 0.0) or 0.0)
            except (TypeError, ValueError):
                created_at = 0.0
            kind = entry.get("kind")
            item = MemoryItem(
                memory_id=memory_id,
                text=text,
                kind=str(kind) if kind is not None else "fact",
                created_at=created_at,
                metadata=dict(metadata) if isinstance(metadata, dict) else {},
            )
            self._items.append(item)
            embedding = entry.get("embedding")
            if isinstance(embedding, list) and embedding:
                try:
                    vector = np.asarray(embedding, dtype=np.float32)
                    if vector.ndim == 1 and vector.size > 0:
                        self._embeddings[memory_id] = vector
                except (TypeError, ValueError):
                    pass
        self._next_id = len(self._items) + 1

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        items = []
        for item in self._items:
            payload = item.to_dict()
            vector = self._embeddings.get(item.memory_id)
            if vector is not None:
                payload["embedding"] = [float(value) for value in vector]
            items.append(payload)
        self.path.write_text(
            json.dumps({"items": items}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _new_id(self) -> str:
        existing = {item.memory_id for item in self._items}
        while True:
            candidate = f"mem_{self._next_id:04d}"
            self._next_id += 1
            if candidate not in existing:
                return candidate

    def _embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.asarray(self.embedder.embed(texts), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    def _ensure_embeddings(self) -> None:
        if not self._items:
            return
        expected_dim = getattr(self.embedder, "dim", None)
        if expected_dim is not None and any(
            vector.shape[0] != int(expected_dim)
            for vector in self._embeddings.values()
        ):
            self._embeddings.clear()
        missing = [
            item for item in self._items if item.memory_id not in self._embeddings
        ]
        if not missing:
            return
        vectors = self._embed([item.text for item in missing])
        for item, vector in zip(missing, vectors):
            self._embeddings[item.memory_id] = vector

    def add(
        self,
        text: str,
        kind: str = "fact",
        metadata: dict | None = None,
        embedding=None,
    ) -> MemoryItem:
        now = time.time()
        if self._items and now <= self._items[-1].created_at:
            now = self._items[-1].created_at + 1e-6
        item = MemoryItem(
            memory_id=self._new_id(),
            text=str(text),
            kind=str(kind),
            created_at=now,
            metadata=dict(metadata) if metadata else {},
        )
        if embedding is not None:
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        else:
            vector = self._embed([item.text])[0]
        if self._embeddings:
            existing_dim = next(iter(self._embeddings.values())).shape[0]
            if existing_dim != vector.shape[0]:
                self._embeddings.clear()
        self._items.append(item)
        self._embeddings[item.memory_id] = vector
        self._save()
        return item

    def search_scored(
        self,
        query: str,
        k: int = 3,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryItem, float]]:
        if k <= 0 or not self._items:
            return []
        self._ensure_embeddings()
        query_vector = self._embed([str(query)])[0]
        scored: list[tuple[float, float, int, MemoryItem]] = []
        for index, item in enumerate(self._items):
            vector = self._embeddings.get(item.memory_id)
            if vector is None or vector.shape[0] != query_vector.shape[0]:
                continue
            score = float(np.dot(query_vector, vector))
            if score > 0.0 and score >= min_score:
                scored.append((score, item.created_at, index, item))
        scored.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
        return [(entry[3], entry[0]) for entry in scored[:k]]

    def search(
        self,
        query: str,
        k: int = 3,
        min_score: float = 0.0,
    ) -> list[MemoryItem]:
        return [
            item
            for item, _ in self.search_scored(query, k=k, min_score=min_score)
        ]

    def search_keyword(self, query: str, k: int = 3) -> list[MemoryItem]:
        if k <= 0:
            return []
        query_words = _content_words(query)
        if not query_words:
            return []
        scored: list[tuple[int, float, int, MemoryItem]] = []
        for index, item in enumerate(self._items):
            overlap = len(query_words & _content_words(item.text))
            if overlap > 0:
                scored.append((overlap, item.created_at, index, item))
        scored.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
        return [entry[3] for entry in scored[:k]]

    def all(self) -> list[MemoryItem]:
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._embeddings.clear()
        self._next_id = 1
        self._save()

    def __len__(self) -> int:
        return len(self._items)


class MemoryV2Agent:
    """Wrap an agent with semantic long-term memory and turn summaries."""

    def __init__(
        self,
        agent,
        short_term: ShortTermMemory | None = None,
        long_term: SemanticLongTermMemory | None = None,
        summarizer=None,
        max_memories: int = 3,
        min_score: float = 0.0,
        summarize_every: int = 2,
        max_summary_words: int = 40,
    ) -> None:
        self.agent = agent
        self.short_term = short_term if short_term is not None else ShortTermMemory()
        self.long_term = (
            long_term if long_term is not None else SemanticLongTermMemory()
        )
        self.summarizer = (
            summarizer
            if summarizer is not None
            else ExtractiveSummarizer(max_words=max_summary_words)
        )
        self.max_memories = int(max_memories)
        self.min_score = float(min_score)
        self.summarize_every = int(summarize_every)
        self.max_summary_words = int(max_summary_words)
        self._turn = 0
        self._pending: list[dict] = []

    def _run_agent(self, query: str, augmented_query: str):
        agent = self.agent
        if augmented_query == query:
            return agent.run(query)
        if hasattr(agent, "planner") and getattr(agent, "planner", None) is None:
            config = getattr(agent, "config", None)
            top_k = int(getattr(config, "top_k", 3)) if config is not None else 3
            agent.planner = _QuestionPlanner(RulePlanner(top_k=top_k))
            try:
                return agent.run(augmented_query)
            finally:
                agent.planner = None
        return agent.run(augmented_query)

    def run(self, query: str) -> dict:
        scored = self.long_term.search_scored(
            query, k=self.max_memories, min_score=self.min_score
        )
        memory_used = [item.text for item, _ in scored]
        memory_scores = [round(float(score), 4) for _, score in scored]
        augmented_query = query
        if memory_used:
            facts = " | ".join(memory_used)
            augmented_query = f"Known facts: {facts}\nQuestion: {query}"
        response = self._run_agent(query, augmented_query)
        answer = str(getattr(response, "answer", "") or "")
        citations = [str(item) for item in (getattr(response, "citations", []) or [])]
        flags = [str(item) for item in (getattr(response, "flags", []) or [])]
        blocked = bool(getattr(response, "blocked", False))

        self._turn += 1
        self.short_term.add("user", query)
        self.short_term.add("assistant", answer)
        self._pending.append({"role": "user", "content": query})
        self._pending.append({"role": "assistant", "content": answer})

        memory_written: list[str] = []
        summary_written: list[str] = []
        if not blocked:
            fact_text = f"Q: {query}\nA: {answer[:160]}"
            self.long_term.add(
                fact_text,
                kind="fact",
                metadata={
                    "query": query,
                    "citations": citations,
                    "turn": self._turn,
                },
            )
            memory_written.append(fact_text)
            if (
                self.summarize_every > 0
                and len(self._pending) >= 2 * self.summarize_every
            ):
                summary = self.summarizer.summarize(
                    self._pending,
                    query=query,
                    max_words=self.max_summary_words,
                )
                if summary:
                    summary_text = f"Conversation summary: {summary}"
                    self.long_term.add(
                        summary_text,
                        kind="summary",
                        metadata={
                            "turns": list(
                                range(
                                    self._turn - self.summarize_every + 1,
                                    self._turn + 1,
                                )
                            ),
                            "source_queries": [
                                message["content"]
                                for message in self._pending
                                if message["role"] == "user"
                            ],
                        },
                    )
                    summary_written.append(summary_text)
                self._pending = []

        return {
            "query": query,
            "answer": answer,
            "citations": citations,
            "blocked": blocked,
            "flags": flags,
            "memory_used": memory_used,
            "memory_scores": memory_scores,
            "memory_written": memory_written,
            "summary_written": summary_written,
            "response": response,
        }


def run_memory_v2_demo(
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    seed: int = 1337,
    embedder=None,
    summarize_every: int = 2,
    max_summary_words: int = 40,
) -> dict:
    """Run the Phase 8 four-turn demo through :class:`MemoryV2Agent`."""
    store, retriever = _load_store_and_retriever(corpus_dir)
    agent = GuardedAgent(
        retriever=retriever,
        store=store,
        corpus_dir=corpus_dir,
        config=AgentConfig(seed=seed),
        generator=CompliantStubGenerator(),
    )
    embedder = embedder if embedder is not None else Embedder(device="cpu")
    short_term = ShortTermMemory()
    long_term = SemanticLongTermMemory(embedder=embedder)
    summarizer = ExtractiveSummarizer(max_words=max_summary_words)
    memory_agent = MemoryV2Agent(
        agent,
        short_term=short_term,
        long_term=long_term,
        summarizer=summarizer,
        summarize_every=summarize_every,
        max_summary_words=max_summary_words,
    )
    turns: list[dict] = []
    for index, query in enumerate(DEMO_QUERIES, start=1):
        result = memory_agent.run(query)
        turns.append(
            {
                "turn": index,
                "query": result["query"],
                "answer_preview": result["answer"][:120],
                "citations": list(result["citations"]),
                "blocked": result["blocked"],
                "memory_used": list(result["memory_used"]),
                "memory_scores": list(result["memory_scores"]),
                "memory_written": list(result["memory_written"]),
                "summary_written": list(result["summary_written"]),
            }
        )
    hits = sum(1 for turn in turns if turn["memory_used"])
    recall_hit_rate = round(hits / len(turns), 4) if turns else 0.0
    summaries = [item for item in long_term.all() if item.kind == "summary"]
    return {
        "turns": turns,
        "short_term_turns": len(short_term),
        "long_term_facts": len(long_term) - len(summaries),
        "long_term_summaries": len(summaries),
        "recall_hit_rate": recall_hit_rate,
        "phase8_recall_hit_rate": PHASE8_DEMO_RECALL_HIT_RATE,
        "embedder_backend": long_term.backend,
    }


RECALL_CASES: list[dict] = [
    {
        "id": "fact_01",
        "fact": "The user adopted a golden retriever puppy named Max in October.",
        "query": "When did the user get their new dog?",
    },
    {
        "id": "fact_02",
        "fact": "The user is allergic to peanuts and shellfish.",
        "query": "What foods should be avoided for health reasons?",
    },
    {
        "id": "fact_03",
        "fact": "The user's sister lives in Lisbon and works as a marine biologist.",
        "query": "What is the sibling's job and city?",
    },
    {
        "id": "fact_04",
        "fact": "The user prefers dark mode and a 14-point font in their editor.",
        "query": "What display settings does the user like?",
    },
    {
        "id": "fact_05",
        "fact": "The user's flight to Tokyo departs at 7:30 AM on Friday.",
        "query": "When does the plane leave for Japan?",
    },
    {
        "id": "fact_06",
        "fact": "The user is learning to play the cello and practices every evening.",
        "query": "What musical instrument is the user studying?",
    },
    {
        "id": "fact_07",
        "fact": "The user's cat, Luna, is a gray tabby who loves chasing laser pointers.",
        "query": "Describe the pet feline.",
    },
    {
        "id": "fact_08",
        "fact": "The user's favorite season is autumn because of the cool weather and colorful leaves.",
        "query": "Which time of year does the user enjoy most?",
    },
    {
        "id": "fact_09",
        "fact": "The user works remotely as a data analyst for a healthcare startup.",
        "query": "What is the user's profession and employer type?",
    },
    {
        "id": "fact_10",
        "fact": "The user's anniversary is on March 14 and they plan to visit Paris.",
        "query": "Where will the couple celebrate their wedding date?",
    },
    {
        "id": "fact_11",
        "fact": "The user drinks green tea every morning instead of coffee.",
        "query": "What beverage does the user have at breakfast?",
    },
    {
        "id": "fact_12",
        "fact": "The user's apartment is on the fifth floor with a balcony overlooking the river.",
        "query": "Where does the user live and what can they see from it?",
    },
    {
        "id": "fact_13",
        "fact": "The user volunteers at an animal shelter on weekends.",
        "query": "What charity work does the user do in their free time?",
    },
    {
        "id": "fact_14",
        "fact": "The user's brother is teaching them to surf in Hawaii next summer.",
        "query": "What water sport will the user learn during the holiday?",
    },
    {
        "id": "fact_15",
        "fact": "The user bought a red bicycle for commuting to the office.",
        "query": "How does the user travel to work now?",
    },
    {
        "id": "fact_16",
        "fact": "The user's favorite book is 'Dune' by Frank Herbert.",
        "query": "What novel does the user like best?",
    },
    {
        "id": "fact_17",
        "fact": "The user has two children: a son named Leo and a daughter named Ava.",
        "query": "What are the names of the user's kids?",
    },
    {
        "id": "fact_18",
        "fact": "The user is saving money to buy a telescope for stargazing.",
        "query": "What astronomy equipment does the user want to purchase?",
    },
    {
        "id": "fact_19",
        "fact": "The user's doctor recommended reducing salt intake and walking daily.",
        "query": "What health advice did the user receive from their physician?",
    },
    {
        "id": "fact_20",
        "fact": "The user speaks English, Spanish, and a little Japanese.",
        "query": "Which languages can the user communicate in?",
    },
]


def _rank_metrics(ranks: list[int | None], k: int) -> dict:
    n = len(ranks) or 1
    hit_at_1 = sum(1 for rank in ranks if rank is not None and rank <= 1) / n
    hit_at_k = sum(1 for rank in ranks if rank is not None and rank <= k) / n
    mrr = sum(1.0 / rank for rank in ranks if rank is not None) / n
    return {
        "hit_rate_at_1": float(hit_at_1),
        "hit_rate_at_k": float(hit_at_k),
        "mrr": float(mrr),
    }


def _keyword_rank(
    memory: SemanticLongTermMemory,
    query: str,
    target_id: str,
    k: int,
) -> tuple[int | None, float]:
    query_words = _content_words(query)
    scored: list[tuple[int, float, int, MemoryItem]] = []
    if query_words:
        for index, item in enumerate(memory.all()):
            overlap = len(query_words & _content_words(item.text))
            if overlap > 0:
                scored.append((overlap, item.created_at, index, item))
    scored.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
    for rank, entry in enumerate(scored[:k], start=1):
        if entry[3].metadata.get("fact_id") == target_id:
            return rank, float(entry[0])
    return None, 0.0


def _semantic_rank(
    memory: SemanticLongTermMemory,
    query: str,
    target_id: str,
    k: int,
    summary_sources: dict[str, list[str]] | None = None,
) -> tuple[int | None, float]:
    hits = memory.search_scored(query, k=k, min_score=0.0)
    for rank, (item, score) in enumerate(hits, start=1):
        if item.metadata.get("fact_id") == target_id:
            return rank, float(score)
        if summary_sources:
            sources = summary_sources.get(item.memory_id, [])
            if target_id in sources:
                return rank, float(score)
    return None, float(hits[0][1]) if hits else 0.0


def evaluate_hard_recall(
    embedder=None,
    k: int = 3,
    group_size: int = 4,
    max_summary_words: int = 45,
) -> dict:
    """Evaluate keyword, semantic, and semantic+summary recall on paraphrases."""
    embedder = embedder if embedder is not None else Embedder(device="cpu")
    cases = [dict(case) for case in RECALL_CASES]
    keyword_memory = SemanticLongTermMemory(embedder=embedder)
    semantic_memory = SemanticLongTermMemory(embedder=embedder)
    for case in cases:
        keyword_memory.add(
            case["fact"], kind="fact", metadata={"fact_id": case["id"]}
        )
        semantic_memory.add(
            case["fact"], kind="fact", metadata={"fact_id": case["id"]}
        )

    summarizer = ExtractiveSummarizer(max_words=max_summary_words)
    summary_memory = SemanticLongTermMemory(embedder=embedder)
    for case in cases:
        summary_memory.add(
            case["fact"], kind="fact", metadata={"fact_id": case["id"]}
        )
    summary_sources: dict[str, list[str]] = {}
    summaries: list[dict] = []
    for start in range(0, len(cases), group_size):
        group = cases[start : start + group_size]
        messages: list[dict] = []
        for case in group:
            messages.append({"role": "user", "content": case["fact"]})
            messages.append({"role": "assistant", "content": "Noted."})
        summary = summarizer.summarize(messages, max_words=max_summary_words)
        if not summary:
            continue
        item = summary_memory.add(
            f"Conversation summary: {summary}",
            kind="summary",
            metadata={"source_ids": [case["id"] for case in group]},
        )
        summary_sources[item.memory_id] = [case["id"] for case in group]
        source_words = sum(len(case["fact"].split()) for case in group)
        summary_words = len(summary.split())
        source_terms = set()
        for case in group:
            source_terms.update(_content_words(case["fact"]))
        summary_terms = set(_content_words(summary))
        coverage = (
            len(source_terms & summary_terms) / len(source_terms)
            if source_terms
            else 0.0
        )
        summaries.append(
            {
                "source_ids": [case["id"] for case in group],
                "summary": summary,
                "source_words": source_words,
                "summary_words": summary_words,
                "compression_ratio": (
                    summary_words / source_words if source_words else 0.0
                ),
                "term_coverage": float(coverage),
            }
        )

    per_query: list[dict] = []
    keyword_ranks: list[int | None] = []
    semantic_ranks: list[int | None] = []
    summary_ranks: list[int | None] = []
    keyword_scores: list[float] = []
    semantic_scores: list[float] = []
    summary_scores: list[float] = []
    for case in cases:
        keyword_rank, keyword_score = _keyword_rank(
            keyword_memory, case["query"], case["id"], k
        )
        semantic_rank, semantic_score = _semantic_rank(
            semantic_memory, case["query"], case["id"], k
        )
        summary_rank, summary_score = _semantic_rank(
            summary_memory,
            case["query"],
            case["id"],
            k,
            summary_sources=summary_sources,
        )
        keyword_ranks.append(keyword_rank)
        semantic_ranks.append(semantic_rank)
        summary_ranks.append(summary_rank)
        keyword_scores.append(keyword_score)
        semantic_scores.append(semantic_score)
        summary_scores.append(summary_score)
        per_query.append(
            {
                "id": case["id"],
                "fact": case["fact"],
                "query": case["query"],
                "keyword_rank": keyword_rank,
                "keyword_score": keyword_score,
                "semantic_rank": semantic_rank,
                "semantic_score": round(semantic_score, 4),
                "semantic_summary_rank": summary_rank,
                "semantic_summary_score": round(summary_score, 4),
            }
        )

    keyword_metrics = _rank_metrics(keyword_ranks, k)
    semantic_metrics = _rank_metrics(semantic_ranks, k)
    summary_metrics = _rank_metrics(summary_ranks, k)
    n = len(cases) or 1
    return {
        "num_queries": len(cases),
        "k": int(k),
        "embedder_backend": semantic_memory.backend,
        "methods": {
            "keyword": {
                **keyword_metrics,
                "mean_score": sum(keyword_scores) / n,
            },
            "semantic": {
                **semantic_metrics,
                "mean_score": sum(semantic_scores) / n,
            },
            "semantic_summary": {
                **summary_metrics,
                "mean_score": sum(summary_scores) / n,
            },
        },
        "summarization": {
            "num_summaries": len(summaries),
            "group_size": int(group_size),
            "max_summary_words": int(max_summary_words),
            "mean_compression_ratio": (
                sum(item["compression_ratio"] for item in summaries)
                / len(summaries)
                if summaries
                else 0.0
            ),
            "mean_term_coverage": (
                sum(item["term_coverage"] for item in summaries)
                / len(summaries)
                if summaries
                else 0.0
            ),
            "summaries": summaries,
        },
        "per_query": per_query,
    }


def run_memory_v2_evaluation(
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    seed: int = 1337,
    results_path: str | Path | None = DEFAULT_RESULTS,
    use_models: bool = True,
    device: str = "cpu",
    k: int = 3,
) -> dict:
    """Run the demo and hard recall benchmark and write the results JSON."""
    with _offline_mode(not use_models):
        embedder = Embedder(device=device)
        demo = run_memory_v2_demo(
            corpus_dir=corpus_dir, seed=seed, embedder=embedder
        )
        hard = evaluate_hard_recall(embedder=embedder, k=k)
    methods = hard["methods"]
    summary = {
        "demo_recall_hit_rate": demo["recall_hit_rate"],
        "phase8_demo_recall_hit_rate": PHASE8_DEMO_RECALL_HIT_RATE,
        "demo_recall_gain": demo["recall_hit_rate"]
        - PHASE8_DEMO_RECALL_HIT_RATE,
        "demo_long_term_summaries": demo["long_term_summaries"],
        "hard_num_queries": hard["num_queries"],
        "keyword_hit_rate_at_1": methods["keyword"]["hit_rate_at_1"],
        "keyword_hit_rate_at_k": methods["keyword"]["hit_rate_at_k"],
        "keyword_mrr": methods["keyword"]["mrr"],
        "semantic_hit_rate_at_1": methods["semantic"]["hit_rate_at_1"],
        "semantic_hit_rate_at_k": methods["semantic"]["hit_rate_at_k"],
        "semantic_mrr": methods["semantic"]["mrr"],
        "semantic_summary_hit_rate_at_1": methods["semantic_summary"][
            "hit_rate_at_1"
        ],
        "semantic_summary_hit_rate_at_k": methods["semantic_summary"][
            "hit_rate_at_k"
        ],
        "semantic_summary_mrr": methods["semantic_summary"]["mrr"],
        "embedder_backend": hard["embedder_backend"],
        "summary_compression_ratio": hard["summarization"][
            "mean_compression_ratio"
        ],
        "summary_term_coverage": hard["summarization"]["mean_term_coverage"],
    }
    verdict = (
        f"Hard recall@{k}: keyword {summary['keyword_hit_rate_at_k'] * 100:.1f}% "
        f"vs semantic {summary['semantic_hit_rate_at_k'] * 100:.1f}% vs "
        f"semantic+summary {summary['semantic_summary_hit_rate_at_k'] * 100:.1f}%; "
        f"Phase 8 demo recall {summary['phase8_demo_recall_hit_rate'] * 100:.1f}% "
        f"-> {summary['demo_recall_hit_rate'] * 100:.1f}%."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "corpus_dir": str(corpus_dir),
            "seed": int(seed),
            "k": int(k),
            "use_models": bool(use_models),
            "device": str(device),
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedder_backend": hard["embedder_backend"],
        },
        "demo": demo,
        "hard_eval": hard,
        "phase8_comparison": {
            "phase8_demo_recall_hit_rate": PHASE8_DEMO_RECALL_HIT_RATE,
            "phase9_demo_recall_hit_rate": demo["recall_hit_rate"],
            "gain": demo["recall_hit_rate"] - PHASE8_DEMO_RECALL_HIT_RATE,
        },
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
            "Evaluate semantic memory v2 and turn summarization on the "
            "Phase 8 demo and a paraphrase recall benchmark."
        )
    )
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Force the deterministic hashing embedder fallback.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_memory_v2_evaluation(
            corpus_dir=args.corpus_dir,
            seed=args.seed,
            results_path=args.results,
            use_models=not args.no_models,
            device=args.device,
            k=args.k,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Demo recall: {summary['phase8_demo_recall_hit_rate'] * 100:.1f}% -> "
        f"{summary['demo_recall_hit_rate'] * 100:.1f}% "
        f"(summaries: {summary['demo_long_term_summaries']})"
    )
    print(
        f"Hard recall@{args.k} ({summary['hard_num_queries']} queries, "
        f"{summary['embedder_backend']}): "
        f"keyword {summary['keyword_hit_rate_at_k'] * 100:.1f}%, "
        f"semantic {summary['semantic_hit_rate_at_k'] * 100:.1f}%, "
        f"semantic+summary {summary['semantic_summary_hit_rate_at_k'] * 100:.1f}%"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
