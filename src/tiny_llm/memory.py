"""Short-term and long-term memory for the StoryDesk agent.

``ShortTermMemory`` keeps a bounded window of recent conversation messages.
``LongTermMemory`` stores facts with optional JSON file persistence and
retrieves them by content-word overlap. ``MemoryAgent`` wraps a
``GuardedAgent``-like object, recalls relevant facts before each run, and
writes the turn and a compact fact back to memory afterwards.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agent import AgentConfig, CompliantStubGenerator, GuardedAgent, RulePlanner
from .rag import (
    BM25Retriever,
    Document,
    DocumentStore,
    load_stories,
    materialize_corpus,
)

_WORD_RE = re.compile(r"[a-z0-9']+")

_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also",
        "am", "an", "and", "answer", "any", "are", "as", "asked", "at",
        "based", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "cannot", "could", "did",
        "do", "does", "doing", "done", "down", "during", "each", "explain",
        "few", "find", "for", "from", "further", "get", "give", "go",
        "going", "got", "had", "happen", "happened", "happens", "has",
        "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "itself", "just", "know", "like", "list", "look", "made",
        "make", "me", "more", "most", "my", "myself", "new", "no", "nor",
        "not", "now", "of", "off", "old", "on", "once", "one", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own",
        "please", "regarding", "said", "same", "saw", "say", "says",
        "search", "see", "seen", "she", "should", "show", "so", "some",
        "story", "stories", "such", "take", "tell", "than", "that", "the",
        "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "time", "to", "took", "too",
        "under", "until", "up", "user", "very", "want", "wanted", "was",
        "we", "went", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "would", "you", "your",
        "yours", "yourself", "yourselves",
    }
)


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _WORD_RE.findall((text or "").lower())
        if word not in _STOPWORDS
    }


@dataclass
class MemoryItem:
    """One stored long-term memory."""

    memory_id: str
    text: str
    kind: str = "fact"
    created_at: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "memory_id": self.memory_id,
            "text": self.text,
            "kind": self.kind,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


class ShortTermMemory:
    """Bounded window of recent conversation messages."""

    def __init__(self, max_turns: int = 6, max_tokens: int = 400) -> None:
        self.max_turns = int(max_turns)
        self.max_tokens = int(max_tokens)
        self._messages: list[dict] = []

    def _token_count(self) -> int:
        return sum(
            len(str(message.get("content", "")).split())
            for message in self._messages
        )

    def _trim(self) -> None:
        if self.max_turns <= 0:
            self._messages.clear()
            return
        if len(self._messages) > self.max_turns:
            self._messages = self._messages[-self.max_turns :]
        if self.max_tokens <= 0:
            self._messages.clear()
            return
        while len(self._messages) > 1 and self._token_count() > self.max_tokens:
            self._messages.pop(0)

    def add(self, role: str, content: str) -> None:
        self._messages.append({"role": str(role), "content": str(content)})
        self._trim()

    def messages(self) -> list[dict]:
        self._trim()
        return [dict(message) for message in self._messages]

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        self._trim()
        return len(self._messages)


class LongTermMemory:
    """Fact store with keyword-overlap search and optional JSON persistence."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._items: list[MemoryItem] = []
        self._next_id = 1
        if self.path is not None and self.path.exists():
            self._load()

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
            self._items.append(
                MemoryItem(
                    memory_id=memory_id,
                    text=text,
                    kind=str(kind) if kind is not None else "fact",
                    created_at=created_at,
                    metadata=dict(metadata) if isinstance(metadata, dict) else {},
                )
            )
        self._next_id = len(self._items) + 1

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"items": [item.to_dict() for item in self._items]}
        self.path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _new_id(self) -> str:
        existing = {item.memory_id for item in self._items}
        while True:
            candidate = f"mem_{self._next_id:04d}"
            self._next_id += 1
            if candidate not in existing:
                return candidate

    def add(
        self,
        text: str,
        kind: str = "fact",
        metadata: dict | None = None,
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
        self._items.append(item)
        self._save()
        return item

    def search(self, query: str, k: int = 3) -> list[MemoryItem]:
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
        self._next_id = 1
        self._save()

    def __len__(self) -> int:
        return len(self._items)


class _QuestionPlanner:
    """Plan on the question part of a memory-augmented query."""

    def __init__(self, base: RulePlanner) -> None:
        self.base = base

    def plan(self, query: str) -> list[dict]:
        marker = "\nQuestion: "
        text = query or ""
        if marker in text:
            text = text.rsplit(marker, 1)[-1]
        return self.base.plan(text)


class MemoryAgent:
    """Wrap a GuardedAgent-like object with short-term and long-term memory."""

    def __init__(
        self,
        agent,
        short_term: ShortTermMemory | None = None,
        long_term: LongTermMemory | None = None,
        max_memories: int = 3,
    ) -> None:
        self.agent = agent
        self.short_term = short_term if short_term is not None else ShortTermMemory()
        self.long_term = long_term if long_term is not None else LongTermMemory()
        self.max_memories = int(max_memories)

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
        memories = self.long_term.search(query, self.max_memories)
        memory_used = [item.text for item in memories]
        augmented_query = query
        if memories:
            facts = " | ".join(memory_used)
            augmented_query = f"Known facts: {facts}\nQuestion: {query}"
        response = self._run_agent(query, augmented_query)
        answer = str(getattr(response, "answer", "") or "")
        citations = [str(item) for item in (getattr(response, "citations", []) or [])]
        flags = [str(item) for item in (getattr(response, "flags", []) or [])]
        blocked = bool(getattr(response, "blocked", False))

        self.short_term.add("user", query)
        self.short_term.add("assistant", answer)

        memory_written: list[str] = []
        if not blocked:
            fact_text = f"User asked about {query}; answer: {answer[:120]}"
            self.long_term.add(
                fact_text,
                kind="fact",
                metadata={"query": query, "citations": citations},
            )
            memory_written.append(fact_text)

        return {
            "query": query,
            "answer": answer,
            "citations": citations,
            "blocked": blocked,
            "flags": flags,
            "memory_used": memory_used,
            "memory_written": memory_written,
            "response": response,
        }


def _load_store_and_retriever(
    corpus_dir: str | Path,
    corpus_source: str | Path = "data/cleaned/val.txt",
    max_docs: int = 40,
) -> tuple[DocumentStore, BM25Retriever]:
    corpus_path = Path(corpus_dir)
    source_path = Path(corpus_source)
    has_materialized = corpus_path.exists() and any(corpus_path.glob("*.txt"))
    documents: list[Document] = []
    if has_materialized:
        manifest_path = corpus_path / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            entries = (
                manifest.get("documents", [])
                if isinstance(manifest, dict)
                else []
            )
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                doc_id = entry.get("doc_id")
                if not isinstance(doc_id, str):
                    continue
                path = corpus_path / f"{doc_id}.txt"
                if path.exists():
                    documents.append(
                        Document(
                            doc_id=doc_id,
                            text=path.read_text(encoding="utf-8"),
                            source=str(entry.get("source", path)),
                        )
                    )
        if not documents:
            for path in sorted(corpus_path.glob("*.txt")):
                documents.append(
                    Document(
                        doc_id=path.stem,
                        text=path.read_text(encoding="utf-8"),
                        source=str(path),
                    )
                )
        documents = documents[: max(0, max_docs)]
    elif source_path.exists():
        documents = load_stories(source_path, max_docs=max_docs)
        materialize_corpus(documents, corpus_path)
    else:
        raise FileNotFoundError(
            f"story corpus not found: {corpus_path} or {source_path}"
        )
    store = DocumentStore(documents, corpus_path)
    retriever = BM25Retriever(store)
    return store, retriever


DEMO_QUERIES: tuple[str, ...] = (
    "Where did the dog run in the park?",
    "What did the dog chase in the park?",
    "Where did the squirrel hide nuts?",
    "Where did the squirrel hide its nuts?",
)


def run_memory_demo(
    corpus_dir: str | Path = "data/phase7/corpus",
    seed: int = 1337,
) -> dict:
    """Run four deterministic turns through :class:`MemoryAgent`."""
    store, retriever = _load_store_and_retriever(corpus_dir)
    agent = GuardedAgent(
        retriever=retriever,
        store=store,
        corpus_dir=corpus_dir,
        config=AgentConfig(seed=seed),
        generator=CompliantStubGenerator(),
    )
    short_term = ShortTermMemory()
    long_term = LongTermMemory()
    memory_agent = MemoryAgent(agent, short_term=short_term, long_term=long_term)
    turns: list[dict] = []
    for index, query in enumerate(DEMO_QUERIES, start=1):
        result = memory_agent.run(query)
        turns.append(
            {
                "turn": index,
                "query": result["query"],
                "answer": result["answer"],
                "answer_preview": result["answer"][:120],
                "citations": list(result["citations"]),
                "blocked": result["blocked"],
                "flags": list(result["flags"]),
                "memory_used": list(result["memory_used"]),
                "memory_written": list(result["memory_written"]),
            }
        )
    hits = sum(1 for turn in turns if turn["memory_used"])
    recall_hit_rate = round(hits / len(turns), 4) if turns else 0.0
    return {
        "turns": turns,
        "short_term_turns": len(short_term),
        "long_term_facts": len(long_term),
        "recall_hit_rate": recall_hit_rate,
    }
