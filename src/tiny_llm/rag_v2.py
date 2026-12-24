"""Upgraded RAG stack: dense embeddings, Chroma, hybrid retrieval, and reranking.

This module adds the Phase 8 retrieval components on top of the Phase 7
:mod:`tiny_llm.rag` corpus and BM25 retriever:

* :class:`HashingEmbedder` -- deterministic signed bag-of-words hashing.
* :class:`Embedder` -- lazy sentence-transformer embeddings with a hashing
  fallback when the model cannot be loaded.
* :class:`VectorStore` -- a thin Chroma wrapper using cosine similarity.
* :func:`reciprocal_rank_fusion` -- rank fusion for hybrid retrieval.
* :class:`Reranker` -- lazy cross-encoder reranking with a deterministic
  lexical fallback.
* :class:`HybridRetriever` -- BM25 + dense retrieval fused with RRF and an
  optional reranking pass.
* :func:`build_rag_stack` -- convenience builder for the full stack.

Set ``TINY_LLM_RAG_OFFLINE=1`` to force the hashing and lexical fallbacks
without attempting to load any Hugging Face model.
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

import numpy as np

from tiny_llm.rag import (
    BM25Retriever,
    DocumentStore,
    SearchResult,
    build_corpus,
)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OFFLINE_ENV_VAR = "TINY_LLM_RAG_OFFLINE"

_TOKEN_RE = re.compile(r"[a-z0-9']+")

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


def _offline_requested() -> bool:
    value = os.environ.get(OFFLINE_ENV_VAR, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _content_terms(text: str) -> list[str]:
    tokens = _tokenize(text)
    terms = [token for token in tokens if token not in _STOPWORDS]
    return terms or tokens


class HashingEmbedder:
    """Deterministic signed bag-of-words hashing embedder."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)

    @property
    def backend(self) -> str:
        return "hashing"

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized ``(len(texts), dim)`` float32 embeddings."""
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _tokenize(text):
                digest = hashlib.blake2b(
                    token.encode("utf-8"), digest_size=16
                ).digest()
                index = int.from_bytes(digest[:8], "little") % self.dim
                sign = 1.0 if digest[8] & 1 == 0 else -1.0
                vectors[row, index] += sign
            norm = float(np.linalg.norm(vectors[row]))
            if norm > 0.0:
                vectors[row] /= norm
        return vectors


class Embedder:
    """Lazy transformer embedder with a deterministic hashing fallback."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self._loaded = False
        self._backend = "uninitialized"
        self._fallback: HashingEmbedder | None = None
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

    def _use_fallback(self) -> None:
        self._fallback = HashingEmbedder()
        self._backend = "hashing_fallback"
        self._torch = None
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if _offline_requested():
            self._use_fallback()
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model = AutoModel.from_pretrained(self.model_id)
            device = _resolve_device(self.device)
            model.to(device)
            model.eval()
            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._backend = "transformers"
        except Exception:
            self._use_fallback()

    @property
    def backend(self) -> str:
        self._ensure_loaded()
        return self._backend

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        if self._backend == "hashing_fallback":
            assert self._fallback is not None
            return self._fallback.dim
        return int(self._model.config.hidden_size)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(self._device) for key, value in encoded.items()
        }
        with torch.no_grad():
            output = self._model(**encoded)
        token_embeddings = output.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.detach().cpu().numpy().astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized ``(len(texts), dim)`` float32 embeddings."""
        self._ensure_loaded()
        if self._backend == "hashing_fallback":
            assert self._fallback is not None
            return self._fallback.embed(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                chunks.append(self._embed_batch(batch))
        except Exception:
            self._use_fallback()
            assert self._fallback is not None
            return self._fallback.embed(texts)
        return np.concatenate(chunks, axis=0).astype(np.float32)


class VectorStore:
    """Chroma-backed vector store using cosine similarity."""

    def __init__(
        self,
        collection_name: str = "storydesk",
        persist_dir: str | Path | None = None,
    ) -> None:
        import chromadb
        from chromadb.config import Settings

        self.collection_name = collection_name
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        settings = Settings(anonymized_telemetry=False)
        if self.persist_dir is None:
            self._client = chromadb.EphemeralClient(settings=settings)
            self._collection_name = f"{collection_name}_{uuid.uuid4().hex[:12]}"
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir), settings=settings
            )
            self._collection_name = collection_name
        self._collection = self._create_collection()

    def _create_collection(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        doc_ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict] | None = None,
    ) -> None:
        if not doc_ids:
            return
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim == 1 and len(doc_ids) == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[0] != len(doc_ids):
            raise ValueError(
                "embeddings must have shape (len(doc_ids), dim)"
            )
        if metadatas is None:
            metadata_list = [{"doc_id": doc_id} for doc_id in doc_ids]
        else:
            if len(metadatas) != len(doc_ids):
                raise ValueError(
                    "metadatas must have the same length as doc_ids"
                )
            metadata_list = [
                dict(meta) if meta else {"doc_id": doc_id}
                for meta, doc_id in zip(metadatas, doc_ids)
            ]
        self._collection.upsert(
            ids=list(doc_ids),
            documents=list(texts),
            embeddings=matrix.tolist(),
            metadatas=metadata_list,
        )

    def query(
        self, embedding: np.ndarray, k: int = 3
    ) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        total = self.count()
        if total == 0:
            return []
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        n_results = min(int(k), total)
        response = self._collection.query(
            query_embeddings=[vector.tolist()],
            n_results=n_results,
            include=["distances"],
        )
        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]
        hits = [
            (str(doc_id), 1.0 - float(distance))
            for doc_id, distance in zip(ids, distances)
        ]
        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:
            pass
        self._collection = self._create_collection()

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked id lists with ``score(d) = sum 1 / (k + rank_i(d))``."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused


def _lexical_score(query: str, text: str) -> float:
    query_tokens = _tokenize(query)
    query_terms = [token for token in query_tokens if token not in _STOPWORDS]
    if not query_terms:
        query_terms = query_tokens
    if not query_terms:
        return 0.0
    doc_tokens = _tokenize(text)
    doc_set = set(doc_tokens)
    unique_terms = set(query_terms)
    overlap = sum(1 for term in unique_terms if term in doc_set) / len(unique_terms)
    doc_norm = " " + " ".join(doc_tokens) + " "
    phrase_bonus = 0.0
    if len(query_tokens) >= 2:
        for size, weight in ((2, 0.25), (3, 0.5)):
            if len(query_tokens) < size:
                continue
            seen: set[str] = set()
            for start in range(len(query_tokens) - size + 1):
                gram = " ".join(query_tokens[start : start + size])
                if gram in seen:
                    continue
                seen.add(gram)
                if f" {gram} " in doc_norm:
                    phrase_bonus += weight
        full_query = " ".join(query_tokens)
        if f" {full_query} " in doc_norm:
            phrase_bonus += 1.0
    phrase_bonus = min(phrase_bonus, 2.0)
    return float(overlap + phrase_bonus)


class Reranker:
    """Lazy cross-encoder reranker with a deterministic lexical fallback."""

    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._loaded = False
        self._backend = "uninitialized"
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if _offline_requested():
            self._backend = "lexical_fallback"
            return
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id
            )
            device = _resolve_device(self.device)
            model.to(device)
            model.eval()
            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._backend = "cross_encoder"
        except Exception:
            self._backend = "lexical_fallback"

    @property
    def backend(self) -> str:
        self._ensure_loaded()
        return self._backend

    def _score_cross_encoder(
        self, query: str, results: list[SearchResult]
    ) -> list[float]:
        torch = self._torch
        pairs = [(query, result.text) for result in results]
        encoded = self._tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(self._device) for key, value in encoded.items()
        }
        with torch.no_grad():
            logits = self._model(**encoded).logits
        scores = logits.detach().cpu().numpy()
        if scores.ndim == 2:
            scores = scores[:, -1] if scores.shape[1] > 1 else scores[:, 0]
        return [float(score) for score in scores.reshape(-1)]

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        self._ensure_loaded()
        if not results:
            return []
        if top_k is not None and top_k <= 0:
            return []
        if self._backend == "cross_encoder":
            try:
                scores = self._score_cross_encoder(query, results)
            except Exception:
                self._backend = "lexical_fallback"
                scores = [
                    _lexical_score(query, result.text) for result in results
                ]
        else:
            scores = [_lexical_score(query, result.text) for result in results]
        scored = [
            (
                float(score),
                SearchResult(
                    doc_id=result.doc_id,
                    score=float(score),
                    text=result.text,
                    source=result.source,
                ),
            )
            for score, result in zip(scores, results)
        ]
        scored.sort(key=lambda item: (-item[0], item[1].doc_id))
        ranked = [result for _, result in scored]
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


class HybridRetriever:
    """BM25 + dense retriever fused with reciprocal rank fusion.

    Set the ``reranker`` attribute to a :class:`Reranker` to control the
    optional reranking pass in :meth:`search`; a default reranker is created
    lazily when none is configured.
    """

    def __init__(
        self,
        store: DocumentStore,
        bm25: BM25Retriever,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 3,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.bm25 = bm25
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = int(top_k)
        self.rrf_k = int(rrf_k)
        self.reranker: Reranker | None = None

    def index(self) -> None:
        documents = self.store.documents
        if not documents:
            return
        doc_ids = [document.doc_id for document in documents]
        texts = [document.text for document in documents]
        embeddings = self.embedder.embed(texts)
        metadatas = [
            {"doc_id": document.doc_id, "source": document.source}
            for document in documents
        ]
        self.vector_store.add(doc_ids, texts, embeddings, metadatas)

    def _resolve_k(self, k: int | None) -> int:
        return self.top_k if k is None else int(k)

    def search_bm25(
        self, query: str, k: int | None = None
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0:
            return []
        return self.bm25.search(query, k=k)

    def search_dense(
        self, query: str, k: int | None = None
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0:
            return []
        embedding = np.asarray(
            self.embedder.embed([query]), dtype=np.float32
        )
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        if embedding.shape[0] == 0:
            return []
        hits = self.vector_store.query(embedding[0], k=k)
        results: list[SearchResult] = []
        for doc_id, similarity in hits:
            document = self.store.get(doc_id)
            if document is None:
                continue
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=float(similarity),
                    text=document.text,
                    source=document.source,
                )
            )
        return results

    def search_hybrid(
        self, query: str, k: int | None = None
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0:
            return []
        candidate_k = k * 2
        bm25_results = self.search_bm25(query, k=candidate_k)
        dense_results = self.search_dense(query, k=candidate_k)
        rankings = [
            [result.doc_id for result in bm25_results],
            [result.doc_id for result in dense_results],
        ]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        results: list[SearchResult] = []
        for doc_id, score in fused[:k]:
            document = self.store.get(doc_id)
            if document is None:
                continue
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=float(score),
                    text=document.text,
                    source=document.source,
                )
            )
        return results

    def search(
        self,
        query: str,
        k: int | None = None,
        rerank: bool = True,
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        results = self.search_hybrid(query, k=k)
        if rerank and results:
            if self.reranker is None:
                self.reranker = Reranker()
            results = self.reranker.rerank(query, results, top_k=k)
        return results


def build_rag_stack(
    corpus_source="data/cleaned/val.txt",
    max_docs=40,
    corpus_dir="data/phase7/corpus",
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    reranker_model=DEFAULT_RERANKER_MODEL,
    device="auto",
    top_k=3,
) -> tuple[DocumentStore, HybridRetriever, Reranker]:
    """Build the corpus, hybrid retriever, and reranker for the RAG stack."""
    store, bm25 = build_corpus(
        path=corpus_source,
        max_docs=max_docs,
        corpus_dir=corpus_dir,
    )
    embedder = Embedder(model_id=embedding_model, device=device)
    vector_store = VectorStore(collection_name="storydesk")
    retriever = HybridRetriever(
        store,
        bm25,
        embedder,
        vector_store,
        top_k=top_k,
    )
    retriever.index()
    reranker = Reranker(model_id=reranker_model, device=device)
    retriever.reranker = reranker
    return store, retriever, reranker
