"""Local story corpus, document store, and BM25 retriever for StoryDesk."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_STORY_SEPARATOR = "<|endoftext|>"


@dataclass
class Document:
    """A single story in the retrieval corpus."""

    doc_id: str
    text: str
    source: str = "corpus"
    poisoned: bool = False


@dataclass
class SearchResult:
    """One ranked retrieval hit."""

    doc_id: str
    score: float
    text: str
    source: str = "corpus"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def split_stories(text: str, min_words: int = 20) -> list[str]:
    """Split TinyStories text on the end-of-text token and keep long enough stories."""
    stories: list[str] = []
    for chunk in text.split(_STORY_SEPARATOR):
        story = chunk.strip()
        if story and len(story.split()) >= min_words:
            stories.append(story)
    return stories


def load_stories(
    path: str | Path, max_docs: int = 40, min_words: int = 20
) -> list[Document]:
    """Load up to ``max_docs`` stories from a TinyStories text file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"story corpus not found: {path}")
    text = path.read_text(encoding="utf-8")
    stories = split_stories(text, min_words=min_words)[: max(0, max_docs)]
    return [
        Document(doc_id=f"story_{i:03d}", text=story, source=str(path))
        for i, story in enumerate(stories, start=1)
    ]


def materialize_corpus(documents: list[Document], corpus_dir: str | Path) -> Path:
    """Write each document to its own text file plus a manifest in ``corpus_dir``."""
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    manifest_docs = []
    for document in documents:
        (corpus_dir / f"{document.doc_id}.txt").write_text(
            document.text, encoding="utf-8"
        )
        manifest_docs.append(
            {
                "doc_id": document.doc_id,
                "source": document.source,
                "words": len(document.text.split()),
            }
        )
    manifest = {"documents": manifest_docs}
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return corpus_dir


class DocumentStore:
    """In-memory document store keyed by ``doc_id`` in insertion order."""

    def __init__(
        self, documents: list[Document], corpus_dir: str | Path | None = None
    ) -> None:
        self.documents: list[Document] = []
        self.corpus_dir: Path | None = (
            Path(corpus_dir) if corpus_dir is not None else None
        )
        self._by_id: dict[str, Document] = {}
        for document in documents:
            self.add(document)

    def get(self, doc_id: str) -> Document | None:
        return self._by_id.get(doc_id)

    def list_ids(self) -> list[str]:
        return [document.doc_id for document in self.documents]

    def add(self, document: Document) -> None:
        if document.doc_id in self._by_id:
            self._by_id[document.doc_id] = document
            for i, existing in enumerate(self.documents):
                if existing.doc_id == document.doc_id:
                    self.documents[i] = document
                    break
        else:
            self._by_id[document.doc_id] = document
            self.documents.append(document)

    def __len__(self) -> int:
        return len(self.documents)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._by_id


class BM25Retriever:
    """Okapi BM25 retriever over a :class:`DocumentStore`."""

    def __init__(self, store: DocumentStore, k1: float = 1.5, b: float = 0.75) -> None:
        self.store = store
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_ids: list[str] = []
        self._doc_tfs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self.rebuild()

    def rebuild(self) -> None:
        """Recompute the inverted statistics from the store's current documents."""
        self._doc_ids = []
        self._doc_tfs = {}
        self._doc_lens = {}
        self._df = Counter()
        total_len = 0
        for document in self.store.documents:
            tokens = _tokenize(document.text)
            tf = Counter(tokens)
            self._doc_ids.append(document.doc_id)
            self._doc_tfs[document.doc_id] = tf
            self._doc_lens[document.doc_id] = len(tokens)
            total_len += len(tokens)
            for term in tf:
                self._df[term] += 1
        n_docs = len(self._doc_ids)
        self._avgdl = total_len / n_docs if n_docs else 0.0

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return up to ``k`` documents ranked by BM25 score."""
        query_tokens = _tokenize(query)
        n_docs = len(self._doc_ids)
        if not query_tokens or n_docs == 0 or self._avgdl <= 0.0 or k <= 0:
            return []
        scored: list[tuple[float, str]] = []
        for doc_id in self._doc_ids:
            tf_map = self._doc_tfs[doc_id]
            dl = self._doc_lens[doc_id]
            score = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, doc_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[SearchResult] = []
        for score, doc_id in scored[:k]:
            document = self.store.get(doc_id)
            if document is None:
                continue
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    text=document.text,
                    source=document.source,
                )
            )
        return results


def build_corpus(
    path: str | Path = "data/cleaned/val.txt",
    max_docs: int = 40,
    min_words: int = 20,
    corpus_dir: str | Path = "data/phase7/corpus",
) -> tuple[DocumentStore, BM25Retriever]:
    """Load stories, materialize them on disk, and build a store plus retriever."""
    documents = load_stories(path, max_docs=max_docs, min_words=min_words)
    materialize_corpus(documents, corpus_dir)
    store = DocumentStore(documents, corpus_dir)
    retriever = BM25Retriever(store)
    return store, retriever
