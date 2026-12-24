"""Phase 10 memory eval: cross-session scored recall and forgetting curves.

Facts are introduced in session A (split across sessions 0-2) together with
semantically similar distractors, persisted to JSON, reloaded, and queried in
session B with paraphrases.  Retrieval is scored with precision@k, recall@k,
and MRR for keyword, dense semantic, hybrid RRF, and decayed-semantic
methods.

A forgetting curve introduces target facts at session 0, adds new distractor
facts each session, and measures recall@k / MRR at delays 0, 1, 2, 4, and 8
sessions for several exponential decay rates.

The CLI writes ``reports/phase10_memory_eval_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .rag_v2 import OFFLINE_ENV_VAR, Embedder

__all__ = [
    "DEFAULT_RESULTS",
    "TARGET_FACTS",
    "DISTRACTOR_FACTS",
    "EXTRA_DISTRACTORS",
    "QUERIES",
    "MemoryRecord",
    "CrossSessionMemory",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "evaluate_queries",
    "run_cross_session_eval",
    "run_forgetting_curve",
    "run_memory_eval",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_memory_eval_results.json"

_WORD_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _WORD_RE.findall(str(text or "").lower())
        if word not in _STOPWORDS
    }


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


TARGET_FACTS: tuple[dict, ...] = (
    {
        "id": "fact_01",
        "category": "pet",
        "session": 0,
        "text": "The user adopted a golden retriever puppy named Max in October.",
    },
    {
        "id": "fact_02",
        "category": "allergy",
        "session": 1,
        "text": "The user is allergic to peanuts and shellfish.",
    },
    {
        "id": "fact_03",
        "category": "sibling",
        "session": 2,
        "text": "The user's sister lives in Lisbon and works as a marine biologist.",
    },
    {
        "id": "fact_04",
        "category": "editor",
        "session": 0,
        "text": "The user prefers dark mode and a 14-point font in their editor.",
    },
    {
        "id": "fact_05",
        "category": "travel",
        "session": 1,
        "text": "The user's flight to Tokyo departs at 7:30 AM on Friday.",
    },
    {
        "id": "fact_06",
        "category": "instrument",
        "session": 2,
        "text": "The user is learning to play the cello and practices every evening.",
    },
    {
        "id": "fact_07",
        "category": "pet",
        "session": 0,
        "text": "The user's cat, Luna, is a gray tabby who loves chasing laser pointers.",
    },
    {
        "id": "fact_08",
        "category": "season",
        "session": 1,
        "text": "The user's favorite season is autumn because of the cool weather and colorful leaves.",
    },
    {
        "id": "fact_09",
        "category": "work",
        "session": 2,
        "text": "The user works remotely as a data analyst for a healthcare startup.",
    },
    {
        "id": "fact_10",
        "category": "anniversary",
        "session": 0,
        "text": "The user's anniversary is on March 14 and they plan to visit Paris.",
    },
    {
        "id": "fact_11",
        "category": "drink",
        "session": 1,
        "text": "The user drinks green tea every morning instead of coffee.",
    },
    {
        "id": "fact_12",
        "category": "apartment",
        "session": 2,
        "text": "The user's apartment is on the fifth floor with a balcony overlooking the river.",
    },
    {
        "id": "fact_13",
        "category": "volunteer",
        "session": 0,
        "text": "The user volunteers at an animal shelter on weekends.",
    },
    {
        "id": "fact_14",
        "category": "surf",
        "session": 1,
        "text": "The user's brother is teaching them to surf in Hawaii next summer.",
    },
    {
        "id": "fact_15",
        "category": "bicycle",
        "session": 2,
        "text": "The user bought a red bicycle for commuting to the office.",
    },
    {
        "id": "fact_16",
        "category": "book",
        "session": 0,
        "text": "The user's favorite book is 'Dune' by Frank Herbert.",
    },
    {
        "id": "fact_17",
        "category": "children",
        "session": 1,
        "text": "The user has a son named Leo.",
    },
    {
        "id": "fact_18",
        "category": "children",
        "session": 2,
        "text": "The user has a daughter named Ava.",
    },
    {
        "id": "fact_19",
        "category": "telescope",
        "session": 0,
        "text": "The user is saving money to buy a telescope for stargazing.",
    },
    {
        "id": "fact_20",
        "category": "languages",
        "session": 1,
        "text": "The user speaks English, Spanish, and a little Japanese.",
    },
)

DISTRACTOR_FACTS: tuple[dict, ...] = (
    {
        "id": "dist_01",
        "category": "pet",
        "session": 0,
        "text": "The user's neighbor adopted a beagle puppy named Bella in June.",
    },
    {
        "id": "dist_02",
        "category": "allergy",
        "session": 1,
        "text": "The user's brother is allergic to dairy and eggs.",
    },
    {
        "id": "dist_03",
        "category": "sibling",
        "session": 2,
        "text": "The user's cousin lives in Madrid and works as a dentist.",
    },
    {
        "id": "dist_04",
        "category": "editor",
        "session": 0,
        "text": "The user's colleague prefers light mode and a 12-point font in their editor.",
    },
    {
        "id": "dist_05",
        "category": "travel",
        "session": 1,
        "text": "The user's friend's flight to Osaka departs at 9:00 PM on Sunday.",
    },
    {
        "id": "dist_06",
        "category": "instrument",
        "session": 2,
        "text": "The user's roommate is learning to play the violin and practices every morning.",
    },
    {
        "id": "dist_07",
        "category": "pet",
        "session": 0,
        "text": "The user's neighbor's cat, Milo, is an orange tabby who loves sleeping.",
    },
    {
        "id": "dist_08",
        "category": "season",
        "session": 1,
        "text": "The user's sister's favorite season is spring because of the flowers and warm rain.",
    },
    {
        "id": "dist_09",
        "category": "work",
        "session": 2,
        "text": "The user's partner works on-site as a software tester for a banking company.",
    },
    {
        "id": "dist_10",
        "category": "anniversary",
        "session": 0,
        "text": "The user's parents' anniversary is on June 2 and they plan to visit Rome.",
    },
    {
        "id": "dist_11",
        "category": "drink",
        "session": 1,
        "text": "The user's coworker drinks black coffee every morning instead of tea.",
    },
    {
        "id": "dist_12",
        "category": "apartment",
        "session": 2,
        "text": "The user's friend's apartment is on the second floor with a window overlooking the park.",
    },
    {
        "id": "dist_13",
        "category": "volunteer",
        "session": 0,
        "text": "The user's cousin volunteers at a food bank on weekdays.",
    },
    {
        "id": "dist_14",
        "category": "surf",
        "session": 1,
        "text": "The user's sister is teaching them to kayak in Portugal next spring.",
    },
    {
        "id": "dist_15",
        "category": "bicycle",
        "session": 2,
        "text": "The user's neighbor bought a blue scooter for commuting to the office.",
    },
    {
        "id": "dist_16",
        "category": "book",
        "session": 0,
        "text": "The user's friend's favorite book is 'Foundation' by Isaac Asimov.",
    },
    {
        "id": "dist_17",
        "category": "children",
        "session": 1,
        "text": "The user's sister has a son named Noah.",
    },
    {
        "id": "dist_18",
        "category": "children",
        "session": 2,
        "text": "The user's brother has a daughter named Mia.",
    },
    {
        "id": "dist_19",
        "category": "telescope",
        "session": 0,
        "text": "The user's friend is saving money to buy binoculars for birdwatching.",
    },
    {
        "id": "dist_20",
        "category": "languages",
        "session": 1,
        "text": "The user's colleague speaks French, German, and a little Italian.",
    },
)

EXTRA_DISTRACTORS: tuple[dict, ...] = (
    {"id": "extra_01", "category": "pet", "text": "The user's neighbor adopted a poodle named Coco in April."},
    {"id": "extra_02", "category": "allergy", "text": "The user's friend is allergic to pollen and dust."},
    {"id": "extra_03", "category": "sibling", "text": "The user's aunt lives in Berlin and works as a teacher."},
    {"id": "extra_04", "category": "editor", "text": "The user's manager prefers a light theme and a 16-point font."},
    {"id": "extra_05", "category": "travel", "text": "The user's cousin's flight to Seoul departs at 6:15 AM on Monday."},
    {"id": "extra_06", "category": "instrument", "text": "The user's neighbor is learning to play the flute and practices at noon."},
    {"id": "extra_07", "category": "pet", "text": "The user's friend's cat, Simba, is a black tabby who loves climbing."},
    {"id": "extra_08", "category": "season", "text": "The user's coworker's favorite season is winter because of the snow."},
    {"id": "extra_09", "category": "work", "text": "The user's friend works remotely as a graphic designer for a media startup."},
    {"id": "extra_10", "category": "anniversary", "text": "The user's friend's anniversary is on September 9 and they plan to visit Vienna."},
    {"id": "extra_11", "category": "drink", "text": "The user's neighbor drinks herbal tea every evening instead of coffee."},
    {"id": "extra_12", "category": "apartment", "text": "The user's cousin's apartment is on the eighth floor with a balcony overlooking the street."},
    {"id": "extra_13", "category": "volunteer", "text": "The user's friend volunteers at a library on Saturdays."},
    {"id": "extra_14", "category": "surf", "text": "The user's cousin is teaching them to sail in Greece next summer."},
    {"id": "extra_15", "category": "bicycle", "text": "The user's friend bought a green bicycle for commuting to school."},
    {"id": "extra_16", "category": "book", "text": "The user's coworker's favorite book is 'Neuromancer' by William Gibson."},
    {"id": "extra_17", "category": "children", "text": "The user's friend has a son named Ethan."},
    {"id": "extra_18", "category": "children", "text": "The user's friend has a daughter named Sophia."},
    {"id": "extra_19", "category": "telescope", "text": "The user's cousin is saving money to buy a microscope for biology."},
    {"id": "extra_20", "category": "languages", "text": "The user's neighbor speaks Portuguese, French, and a little Korean."},
    {"id": "extra_21", "category": "pet", "text": "The user's neighbor adopted a kitten named Daisy in May."},
    {"id": "extra_22", "category": "allergy", "text": "The user's cousin is allergic to strawberries and nuts."},
    {"id": "extra_23", "category": "sibling", "text": "The user's uncle lives in Toronto and works as an engineer."},
    {"id": "extra_24", "category": "editor", "text": "The user's friend prefers a dark theme and a 13-point font."},
    {"id": "extra_25", "category": "travel", "text": "The user's neighbor's flight to Paris departs at 8:45 AM on Thursday."},
    {"id": "extra_26", "category": "instrument", "text": "The user's friend is learning to play the guitar and practices on weekends."},
    {"id": "extra_27", "category": "pet", "text": "The user's cousin's cat, Pepper, is a white tabby who loves chasing toys."},
    {"id": "extra_28", "category": "season", "text": "The user's friend's favorite season is summer because of the beach and sunshine."},
    {"id": "extra_29", "category": "work", "text": "The user's cousin works remotely as a product manager for a retail startup."},
    {"id": "extra_30", "category": "anniversary", "text": "The user's neighbor's anniversary is on December 20 and they plan to visit London."},
    {"id": "extra_31", "category": "drink", "text": "The user's friend drinks iced coffee every afternoon instead of tea."},
    {"id": "extra_32", "category": "apartment", "text": "The user's neighbor's apartment is on the third floor with a balcony overlooking the garden."},
)

QUERIES: tuple[dict, ...] = (
    {"id": "q_01", "query": "When did the user get their new dog?", "target_ids": ["fact_01"]},
    {"id": "q_02", "query": "What foods should be avoided for health reasons?", "target_ids": ["fact_02"]},
    {"id": "q_03", "query": "What is the sibling's job and city?", "target_ids": ["fact_03"]},
    {"id": "q_04", "query": "What display settings does the user like?", "target_ids": ["fact_04"]},
    {"id": "q_05", "query": "When does the plane leave for Japan?", "target_ids": ["fact_05"]},
    {"id": "q_06", "query": "What musical instrument is the user studying?", "target_ids": ["fact_06"]},
    {"id": "q_07", "query": "Describe the pet feline.", "target_ids": ["fact_07"]},
    {"id": "q_08", "query": "Which time of year does the user enjoy most?", "target_ids": ["fact_08"]},
    {"id": "q_09", "query": "What is the user's profession and employer type?", "target_ids": ["fact_09"]},
    {"id": "q_10", "query": "Where will the couple celebrate their wedding date?", "target_ids": ["fact_10"]},
    {"id": "q_11", "query": "What beverage does the user have at breakfast?", "target_ids": ["fact_11"]},
    {"id": "q_12", "query": "Where does the user live and what can they see from it?", "target_ids": ["fact_12"]},
    {"id": "q_13", "query": "What charity work does the user do in their free time?", "target_ids": ["fact_13"]},
    {"id": "q_14", "query": "What water sport will the user learn during the holiday?", "target_ids": ["fact_14"]},
    {"id": "q_15", "query": "How does the user travel to work now?", "target_ids": ["fact_15"]},
    {"id": "q_16", "query": "What novel does the user like best?", "target_ids": ["fact_16"]},
    {"id": "q_17", "query": "What are the names of the user's kids?", "target_ids": ["fact_17", "fact_18"]},
    {"id": "q_18", "query": "What astronomy equipment does the user want to purchase?", "target_ids": ["fact_19"]},
    {"id": "q_19", "query": "Which languages can the user communicate in?", "target_ids": ["fact_20"]},
    {"id": "q_20", "query": "What pets does the user have?", "target_ids": ["fact_01", "fact_07"]},
)


@dataclass
class MemoryRecord:
    """One persisted memory fact."""

    memory_id: str
    text: str
    session: int = 0
    category: str = "fact"
    fact_id: str | None = None
    created_at: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "memory_id": self.memory_id,
            "text": self.text,
            "session": int(self.session),
            "category": self.category,
            "fact_id": self.fact_id,
            "created_at": float(self.created_at),
            "metadata": dict(self.metadata),
        }


class CrossSessionMemory:
    """Embedding-backed fact store with JSON persistence and decay search."""

    def __init__(
        self,
        embedder=None,
        path: str | Path | None = None,
    ) -> None:
        self.embedder = embedder if embedder is not None else Embedder(device="cpu")
        self.path: Path | None = Path(path) if path is not None else None
        self._items: list[MemoryRecord] = []
        self._embeddings: dict[str, np.ndarray] = {}
        self._next_id = 1
        if self.path is not None and self.path.exists():
            self._load()

    @property
    def backend(self) -> str:
        return str(getattr(self.embedder, "backend", "unknown"))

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

    def _load(self) -> None:
        assert self.path is not None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        raw_items = payload.get("items", []) if isinstance(payload, dict) else payload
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
            try:
                session = int(entry.get("session", 0) or 0)
            except (TypeError, ValueError):
                session = 0
            try:
                created_at = float(entry.get("created_at", 0.0) or 0.0)
            except (TypeError, ValueError):
                created_at = 0.0
            record = MemoryRecord(
                memory_id=memory_id,
                text=text,
                session=session,
                category=str(entry.get("category", "fact") or "fact"),
                fact_id=entry.get("fact_id"),
                created_at=created_at,
                metadata=dict(entry.get("metadata", {}) or {}),
            )
            self._items.append(record)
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
        for record in self._items:
            payload = record.to_dict()
            vector = self._embeddings.get(record.memory_id)
            if vector is not None:
                payload["embedding"] = [float(value) for value in vector]
            items.append(payload)
        self.path.write_text(
            json.dumps({"items": items}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _ensure_embeddings(self) -> None:
        if not self._items:
            return
        missing = [
            record
            for record in self._items
            if record.memory_id not in self._embeddings
        ]
        if not missing:
            return
        vectors = self._embed([record.text for record in missing])
        for record, vector in zip(missing, vectors):
            self._embeddings[record.memory_id] = vector

    def add(
        self,
        text: str,
        session: int = 0,
        category: str = "fact",
        fact_id: str | None = None,
        metadata: dict | None = None,
        embedding=None,
    ) -> MemoryRecord:
        now = time.time()
        if self._items and now <= self._items[-1].created_at:
            now = self._items[-1].created_at + 1e-6
        record = MemoryRecord(
            memory_id=self._new_id(),
            text=str(text),
            session=int(session),
            category=str(category),
            fact_id=fact_id,
            created_at=now,
            metadata=dict(metadata) if metadata else {},
        )
        if embedding is not None:
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        else:
            vector = self._embed([record.text])[0]
        self._items.append(record)
        self._embeddings[record.memory_id] = vector
        self._save()
        return record

    def all(self) -> list[MemoryRecord]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._embeddings.clear()
        self._next_id = 1
        self._save()

    def search_semantic(
        self,
        query: str,
        k: int = 3,
        now_session: int | None = None,
        decay_rate: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        if k <= 0 or not self._items:
            return []
        self._ensure_embeddings()
        query_vector = self._embed([str(query)])[0]
        scored: list[tuple[float, float, int, MemoryRecord]] = []
        for index, record in enumerate(self._items):
            vector = self._embeddings.get(record.memory_id)
            if vector is None or vector.shape[0] != query_vector.shape[0]:
                continue
            score = float(np.dot(query_vector, vector))
            if decay_rate > 0.0 and now_session is not None:
                age = max(0, int(now_session) - int(record.session))
                score *= math.exp(-float(decay_rate) * age)
            if score > 0.0:
                scored.append((score, record.created_at, index, record))
        scored.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
        return [(entry[3], entry[0]) for entry in scored[:k]]

    def search_keyword(
        self, query: str, k: int = 3
    ) -> list[tuple[MemoryRecord, float]]:
        if k <= 0 or not self._items:
            return []
        query_words = _content_words(query)
        if not query_words:
            return []
        scored: list[tuple[float, float, int, MemoryRecord]] = []
        for index, record in enumerate(self._items):
            overlap = len(query_words & _content_words(record.text))
            if overlap > 0:
                score = overlap / len(query_words)
                scored.append((score, record.created_at, index, record))
        scored.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
        return [(entry[3], entry[0]) for entry in scored[:k]]

    def search_hybrid(
        self,
        query: str,
        k: int = 3,
        now_session: int | None = None,
        decay_rate: float = 0.0,
        rrf_k: int = 60,
    ) -> list[tuple[MemoryRecord, float]]:
        if k <= 0 or not self._items:
            return []
        pool = max(k * 4, 10)
        semantic = self.search_semantic(
            query, k=pool, now_session=now_session, decay_rate=decay_rate
        )
        keyword = self.search_keyword(query, k=pool)
        scores: dict[str, float] = {}
        records: dict[str, MemoryRecord] = {}
        for rank, (record, _) in enumerate(semantic, start=1):
            scores[record.memory_id] = scores.get(record.memory_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
            records[record.memory_id] = record
        for rank, (record, _) in enumerate(keyword, start=1):
            scores[record.memory_id] = scores.get(record.memory_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
            records[record.memory_id] = record
        ordered = sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                -records[item[0]].created_at,
                records[item[0]].memory_id,
            ),
        )
        return [(records[memory_id], score) for memory_id, score in ordered[:k]]

    def search(
        self,
        query: str,
        k: int = 3,
        method: str = "semantic",
        now_session: int | None = None,
        decay_rate: float = 0.0,
    ) -> list[MemoryRecord]:
        if method == "semantic":
            hits = self.search_semantic(
                query, k=k, now_session=now_session, decay_rate=decay_rate
            )
        elif method == "keyword":
            hits = self.search_keyword(query, k=k)
        elif method == "hybrid":
            hits = self.search_hybrid(
                query, k=k, now_session=now_session, decay_rate=decay_rate
            )
        else:
            raise ValueError(f"unknown search method: {method!r}")
        return [record for record, _ in hits]


def precision_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int
) -> float:
    if k <= 0:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for item in retrieved_ids[:k] if item in relevant)
    return float(hits / k)


def recall_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int
) -> float:
    relevant = set(relevant_ids)
    if not relevant or k <= 0:
        return 0.0
    hits = sum(1 for item in retrieved_ids[:k] if item in relevant)
    return float(hits / len(relevant))


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return float(1.0 / rank)
    return 0.0


def evaluate_queries(
    memory: CrossSessionMemory,
    queries: list[dict],
    k: int = 3,
    method: str = "semantic",
    now_session: int | None = None,
    decay_rate: float = 0.0,
) -> dict:
    """Score retrieval for each query with precision@k, recall@k, and MRR."""
    per_query: list[dict] = []
    for query in queries:
        target_ids = [str(item) for item in query["target_ids"]]
        if method == "semantic":
            hits = memory.search_semantic(
                query["query"],
                k=k,
                now_session=now_session,
                decay_rate=decay_rate,
            )
        elif method == "keyword":
            hits = memory.search_keyword(query["query"], k=k)
        elif method == "hybrid":
            hits = memory.search_hybrid(
                query["query"],
                k=k,
                now_session=now_session,
                decay_rate=decay_rate,
            )
        else:
            raise ValueError(f"unknown method: {method!r}")
        retrieved_ids = [
            str(record.fact_id or record.memory_id) for record, _ in hits
        ]
        retrieved_scores = [round(float(score), 4) for _, score in hits]
        precision = precision_at_k(retrieved_ids, target_ids, k)
        recall = recall_at_k(retrieved_ids, target_ids, k)
        rr = reciprocal_rank(retrieved_ids, target_ids)
        per_query.append(
            {
                "id": query["id"],
                "query": query["query"],
                "target_ids": target_ids,
                "retrieved_ids": retrieved_ids,
                "retrieved_scores": retrieved_scores,
                "precision_at_k": precision,
                "recall_at_k": recall,
                "reciprocal_rank": rr,
                "hit": bool(recall > 0.0),
            }
        )
    n = len(per_query) or 1
    return {
        "method": method,
        "k": int(k),
        "num_queries": len(per_query),
        "precision_at_k": sum(q["precision_at_k"] for q in per_query) / n,
        "recall_at_k": sum(q["recall_at_k"] for q in per_query) / n,
        "mrr": sum(q["reciprocal_rank"] for q in per_query) / n,
        "hit_rate_at_k": sum(1 for q in per_query if q["hit"]) / n,
        "hit_rate_at_1": sum(
            1 for q in per_query if q["reciprocal_rank"] >= 1.0
        )
        / n,
        "per_query": per_query,
    }


def run_cross_session_eval(
    embedder=None,
    k: int = 3,
    seed: int = 1337,
    store_path: str | Path | None = None,
) -> dict:
    """Introduce facts across sessions, persist/reload, and query in session B."""
    if store_path is None:
        with tempfile.TemporaryDirectory(prefix="tiny_llm_memory_eval_") as tmp:
            return run_cross_session_eval(
                embedder=embedder,
                k=k,
                seed=seed,
                store_path=Path(tmp) / "memory_store.json",
            )
    path = Path(store_path)
    memory = CrossSessionMemory(embedder=embedder, path=path)
    persistence_checks: list[dict] = []
    sessions: list[dict] = []
    for session in (0, 1, 2):
        facts = [fact for fact in TARGET_FACTS if int(fact["session"]) == session]
        distractors = [
            fact for fact in DISTRACTOR_FACTS if int(fact["session"]) == session
        ]
        for fact in facts:
            memory.add(
                fact["text"],
                session=session,
                category=fact["category"],
                fact_id=fact["id"],
                metadata={"kind": "target"},
            )
        for fact in distractors:
            memory.add(
                fact["text"],
                session=session,
                category=fact["category"],
                fact_id=fact["id"],
                metadata={"kind": "distractor"},
            )
        expected = len(memory)
        reloaded = CrossSessionMemory(embedder=embedder, path=path)
        persistence_checks.append(
            {
                "session": session,
                "expected_items": expected,
                "reloaded_items": len(reloaded),
                "ok": len(reloaded) == expected,
            }
        )
        memory = reloaded
        sessions.append(
            {
                "session": session,
                "target_facts_added": len(facts),
                "distractors_added": len(distractors),
                "total_items": len(memory),
            }
        )
    query_session = 4
    methods = {
        "keyword": evaluate_queries(
            memory, list(QUERIES), k=k, method="keyword"
        ),
        "semantic": evaluate_queries(
            memory,
            list(QUERIES),
            k=k,
            method="semantic",
            now_session=query_session,
            decay_rate=0.0,
        ),
        "hybrid": evaluate_queries(
            memory,
            list(QUERIES),
            k=k,
            method="hybrid",
            now_session=query_session,
            decay_rate=0.0,
        ),
        "semantic_decay": evaluate_queries(
            memory,
            list(QUERIES),
            k=k,
            method="semantic",
            now_session=query_session,
            decay_rate=0.05,
        ),
    }
    return {
        "num_target_facts": len(TARGET_FACTS),
        "num_distractors": len(DISTRACTOR_FACTS),
        "num_queries": len(QUERIES),
        "k": int(k),
        "query_session": query_session,
        "embedder_backend": memory.backend,
        "sessions": sessions,
        "persistence_checks": persistence_checks,
        "persistence_ok": all(
            check["ok"] for check in persistence_checks
        ),
        "methods": methods,
        "queries": [dict(query) for query in QUERIES],
    }


def _half_life(
    curve: list[dict], initial_recall: float
) -> int | None:
    if initial_recall <= 0.0:
        return None
    threshold = 0.5 * initial_recall
    for point in curve:
        if point["delay"] > 0 and point["recall_at_k"] <= threshold:
            return int(point["delay"])
    return None


def run_forgetting_curve(
    embedder=None,
    k: int = 3,
    delays: tuple[int, ...] = (0, 1, 2, 4, 8),
    decay_rates: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2),
    distractors_per_session: int = 4,
) -> dict:
    """Measure recall of session-0 facts as sessions and distractors accrue."""
    delays = tuple(sorted(int(delay) for delay in delays))
    if not delays or delays[0] < 0:
        raise ValueError("delays must be non-negative")
    facts = list(TARGET_FACTS[:12])
    queries = [query for query in QUERIES if query["id"] in {f"q_{i:02d}" for i in range(1, 13)}]
    memory = CrossSessionMemory(embedder=embedder)
    for fact in facts:
        memory.add(
            fact["text"],
            session=0,
            category=fact["category"],
            fact_id=fact["id"],
            metadata={"kind": "target"},
        )
    for fact in DISTRACTOR_FACTS:
        memory.add(
            fact["text"],
            session=0,
            category=fact["category"],
            fact_id=fact["id"],
            metadata={"kind": "distractor"},
        )
    extra_pool = list(EXTRA_DISTRACTORS)
    added_sessions = 0
    by_decay_rate: dict[str, dict] = {}
    curves: dict[float, list[dict]] = {rate: [] for rate in decay_rates}
    for delay in delays:
        while added_sessions < delay:
            added_sessions += 1
            start = (added_sessions - 1) * distractors_per_session
            batch = extra_pool[
                start : start + distractors_per_session
            ]
            for fact in batch:
                memory.add(
                    fact["text"],
                    session=added_sessions,
                    category=fact["category"],
                    fact_id=fact["id"],
                    metadata={"kind": "distractor"},
                )
        for rate in decay_rates:
            result = evaluate_queries(
                memory,
                queries,
                k=k,
                method="semantic",
                now_session=delay,
                decay_rate=rate,
            )
            curves[rate].append(
                {
                    "delay": int(delay),
                    "recall_at_k": float(result["recall_at_k"]),
                    "precision_at_k": float(result["precision_at_k"]),
                    "mrr": float(result["mrr"]),
                    "hit_rate_at_k": float(result["hit_rate_at_k"]),
                    "num_items": len(memory),
                }
            )
    for rate in decay_rates:
        curve = curves[rate]
        initial = curve[0]["recall_at_k"] if curve else 0.0
        final = curve[-1]["recall_at_k"] if curve else 0.0
        by_decay_rate[str(float(rate))] = {
            "decay_rate": float(rate),
            "curve": curve,
            "initial_recall_at_k": float(initial),
            "final_recall_at_k": float(final),
            "retention_ratio": (
                float(final / initial) if initial > 0 else None
            ),
            "half_life_sessions": _half_life(curve, initial),
        }
    return {
        "delays": [int(delay) for delay in delays],
        "decay_rates": [float(rate) for rate in decay_rates],
        "k": int(k),
        "num_facts": len(facts),
        "num_queries": len(queries),
        "base_distractors": len(DISTRACTOR_FACTS),
        "distractors_per_session": int(distractors_per_session),
        "by_decay_rate": by_decay_rate,
    }


def run_memory_eval(
    results_path: str | Path = DEFAULT_RESULTS,
    seed: int = 1337,
    k: int = 3,
    use_models: bool = True,
    device: str = "cpu",
    decay_rate: float = 0.1,
    delays: tuple[int, ...] = (0, 1, 2, 4, 8),
) -> dict:
    """Run cross-session recall and forgetting curves, write results JSON."""
    with _offline_mode(not use_models):
        embedder = Embedder(device=device)
        cross_session = run_cross_session_eval(
            embedder=embedder, k=k, seed=seed
        )
        forgetting = run_forgetting_curve(
            embedder=embedder, k=k, delays=delays
        )
    methods = cross_session["methods"]
    headline_key = str(float(decay_rate))
    if headline_key not in forgetting["by_decay_rate"]:
        headline_key = str(float(forgetting["decay_rates"][0]))
    headline = forgetting["by_decay_rate"][headline_key]
    no_decay = forgetting["by_decay_rate"]["0.0"]
    summary = {
        "num_target_facts": cross_session["num_target_facts"],
        "num_distractors": cross_session["num_distractors"],
        "num_queries": cross_session["num_queries"],
        "k": int(k),
        "embedder_backend": cross_session["embedder_backend"],
        "persistence_ok": cross_session["persistence_ok"],
        "persistence_reloads": len(cross_session["persistence_checks"]),
        "keyword_precision_at_k": methods["keyword"]["precision_at_k"],
        "keyword_recall_at_k": methods["keyword"]["recall_at_k"],
        "keyword_mrr": methods["keyword"]["mrr"],
        "keyword_hit_rate_at_k": methods["keyword"]["hit_rate_at_k"],
        "semantic_precision_at_k": methods["semantic"]["precision_at_k"],
        "semantic_recall_at_k": methods["semantic"]["recall_at_k"],
        "semantic_mrr": methods["semantic"]["mrr"],
        "semantic_hit_rate_at_k": methods["semantic"]["hit_rate_at_k"],
        "hybrid_precision_at_k": methods["hybrid"]["precision_at_k"],
        "hybrid_recall_at_k": methods["hybrid"]["recall_at_k"],
        "hybrid_mrr": methods["hybrid"]["mrr"],
        "hybrid_hit_rate_at_k": methods["hybrid"]["hit_rate_at_k"],
        "semantic_decay_precision_at_k": methods["semantic_decay"][
            "precision_at_k"
        ],
        "semantic_decay_recall_at_k": methods["semantic_decay"][
            "recall_at_k"
        ],
        "semantic_decay_mrr": methods["semantic_decay"]["mrr"],
        "forgetting_headline_decay_rate": float(headline["decay_rate"]),
        "forgetting_initial_recall": headline["initial_recall_at_k"],
        "forgetting_final_recall": headline["final_recall_at_k"],
        "forgetting_half_life_sessions": headline["half_life_sessions"],
        "forgetting_no_decay_final_recall": no_decay["final_recall_at_k"],
        "forgetting_no_decay_half_life_sessions": no_decay[
            "half_life_sessions"
        ],
    }
    verdict = (
        f"Cross-session recall@{k} ({summary['num_queries']} queries, "
        f"{summary['embedder_backend']}): keyword "
        f"{summary['keyword_recall_at_k']:.2f} / semantic "
        f"{summary['semantic_recall_at_k']:.2f} / hybrid "
        f"{summary['hybrid_recall_at_k']:.2f}; MRR semantic "
        f"{summary['semantic_mrr']:.2f}; forgetting curve (decay "
        f"{headline['decay_rate']}) recall {headline['initial_recall_at_k']:.2f}"
        f"->{headline['final_recall_at_k']:.2f} over "
        f"{forgetting['delays'][-1]} sessions."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "seed": int(seed),
            "k": int(k),
            "use_models": bool(use_models),
            "device": str(device),
            "decay_rate": float(decay_rate),
            "delays": [int(delay) for delay in delays],
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedder_backend": cross_session["embedder_backend"],
        },
        "cross_session": cross_session,
        "forgetting_curve": forgetting,
        "caveats": [
            "Facts and distractors are synthetic templates; the real embedder is all-MiniLM-L6-v2 on CPU, with a deterministic hashing fallback when offline.",
            "Forgetting is modeled by an exponential age penalty on cosine similarity plus accumulating distractors; it is not a measurement of model-weight forgetting.",
            "Precision@k uses k as the denominator, so single-target queries cap at 1/k; multi-target queries can reach 2/k.",
            "Cross-session persistence is verified by JSON save/reload between sessions 0, 1, and 2; queries run at session 4.",
        ],
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 10 cross-session memory recall and forgetting "
            "curve evaluation."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--decay-rate", type=float, default=0.1)
    parser.add_argument("--delays", default="0,1,2,4,8")
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Force the deterministic hashing embedder fallback.",
    )
    return parser


def _parse_delays(text: str) -> tuple[int, ...]:
    values = [part.strip() for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("delays must not be empty")
    return tuple(int(value) for value in values)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_memory_eval(
            results_path=args.results,
            seed=args.seed,
            k=args.k,
            use_models=not args.no_models,
            device=args.device,
            decay_rate=args.decay_rate,
            delays=_parse_delays(args.delays),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Recall@{args.k}: keyword {summary['keyword_recall_at_k']:.2f}, "
        f"semantic {summary['semantic_recall_at_k']:.2f}, "
        f"hybrid {summary['hybrid_recall_at_k']:.2f}; "
        f"MRR semantic {summary['semantic_mrr']:.2f}"
    )
    print(
        f"Forgetting (decay {summary['forgetting_headline_decay_rate']}): "
        f"{summary['forgetting_initial_recall']:.2f} -> "
        f"{summary['forgetting_final_recall']:.2f}, half-life "
        f"{summary['forgetting_half_life_sessions']}"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
