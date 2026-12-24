from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tiny_llm.rag import BM25Retriever, Document, DocumentStore, SearchResult
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    OFFLINE_ENV_VAR,
    Embedder,
    HashingEmbedder,
    HybridRetriever,
    Reranker,
    VectorStore,
    build_rag_stack,
    reciprocal_rank_fusion,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --- HashingEmbedder -------------------------------------------------------


def test_hashing_embedder_shape_dtype_and_normalization():
    embedder = HashingEmbedder(dim=64)
    vectors = embedder.embed(["the cat sat on the mat", "a dog ran"])
    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    for row in vectors:
        assert np.linalg.norm(row) == pytest.approx(1.0, abs=1e-5)


def test_hashing_embedder_is_deterministic():
    texts = ["once upon a time", "a little girl found a red ball"]
    first = HashingEmbedder(dim=128).embed(texts)
    second = HashingEmbedder(dim=128).embed(texts)
    assert np.array_equal(first, second)
    assert np.array_equal(first, HashingEmbedder(dim=128).embed(texts))


def test_hashing_embedder_empty_inputs():
    embedder = HashingEmbedder(dim=32)
    empty = embedder.embed([])
    assert empty.shape == (0, 32)
    assert empty.dtype == np.float32
    blanks = embedder.embed(["", "   "])
    assert blanks.shape == (2, 32)
    assert np.allclose(blanks, 0.0)


def test_hashing_embedder_similar_texts_score_higher():
    embedder = HashingEmbedder(dim=256)
    vectors = embedder.embed(
        [
            "the little cat sat on the mat",
            "the little cat sat on the rug",
            "apples and oranges are tasty fruit",
        ]
    )
    similar = _cosine(vectors[0], vectors[1])
    unrelated = _cosine(vectors[0], vectors[2])
    assert similar > unrelated


def test_hashing_embedder_invalid_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


# --- Embedder --------------------------------------------------------------


def _fake_transformers(monkeypatch, *, tokenizer_cls, model_cls, reranker_cls=None):
    module = types.ModuleType("transformers")
    module.AutoTokenizer = tokenizer_cls
    module.AutoModel = model_cls
    if reranker_cls is not None:
        module.AutoModelForSequenceClassification = reranker_cls
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


class _BrokenLoader:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        raise RuntimeError("model unavailable")


def test_embedder_falls_back_when_transformers_load_fails(monkeypatch):
    _fake_transformers(
        monkeypatch,
        tokenizer_cls=_BrokenLoader,
        model_cls=_BrokenLoader,
    )
    embedder = Embedder(model_id="missing/model", device="cpu")
    vectors = embedder.embed(["the cat sat", "the dog ran"])
    assert embedder.backend == "hashing_fallback"
    assert vectors.shape == (2, 256)
    assert vectors.dtype == np.float32
    for row in vectors:
        assert np.linalg.norm(row) == pytest.approx(1.0, abs=1e-5)


def test_embedder_offline_env_forces_fallback(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    embedder = Embedder()
    assert embedder.backend == "hashing_fallback"
    assert embedder.dim == 256
    vectors = embedder.embed(["hello world"])
    assert vectors.shape == (1, 256)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-5)
    empty = embedder.embed([])
    assert empty.shape == (0, 256)


def test_embedder_uses_transformers_when_available(monkeypatch):
    torch = pytest.importorskip("torch")

    class _FakeTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            return _FakeTokenizer()

        def __call__(
            self,
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ):
            batch = len(texts)
            return {
                "input_ids": torch.ones((batch, 2), dtype=torch.long),
                "attention_mask": torch.ones((batch, 2), dtype=torch.long),
            }

    class _FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(hidden_size=2)

        @staticmethod
        def from_pretrained(model_id):
            return _FakeModel()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0]
            hidden = torch.zeros((batch, 2, 2))
            hidden[:, 0, 0] = 1.0
            hidden[:, 1, 1] = 1.0
            return types.SimpleNamespace(last_hidden_state=hidden)

    _fake_transformers(
        monkeypatch,
        tokenizer_cls=_FakeTokenizer,
        model_cls=_FakeModel,
    )
    embedder = Embedder(model_id="fake/model", device="cpu", batch_size=2)
    vectors = embedder.embed(["a", "b", "c"])
    assert embedder.backend == "transformers"
    assert embedder.dim == 2
    assert vectors.shape == (3, 2)
    expected = np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0)
    assert np.allclose(vectors, np.tile(expected, (3, 1)), atol=1e-5)
    empty = embedder.embed([])
    assert empty.shape == (0, 2)


# --- VectorStore -----------------------------------------------------------


def test_vector_store_add_query_count_reset(tmp_path):
    store = VectorStore(
        collection_name="test_store", persist_dir=tmp_path / "chroma"
    )
    try:
        assert store.count() == 0
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert store.query(query, k=3) == []
        embeddings = np.array(
            [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        store.add(
            ["d1", "d2", "d3"],
            ["one", "two", "three"],
            embeddings,
            [{"doc_id": "d1"}, {"doc_id": "d2"}, {"doc_id": "d3"}],
        )
        assert store.count() == 3
        hits = store.query(query, k=2)
        assert [doc_id for doc_id, _ in hits] == ["d1", "d2"]
        assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
        assert hits[1][1] == pytest.approx(0.6, abs=1e-5)
        assert len(store.query(query, k=10)) == 3
        assert store.query(query, k=0) == []
        store.add(
            ["d1"],
            ["one updated"],
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        )
        assert store.count() == 3
        store.reset()
        assert store.count() == 0
        assert store.query(query, k=2) == []
        store.add(
            ["d4"],
            ["four"],
            np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        )
        assert store.count() == 1
        hits = store.query(
            np.array([0.0, 0.0, 1.0], dtype=np.float32), k=1
        )
        assert hits[0][0] == "d4"
        assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    finally:
        store.close()


def test_vector_store_ephemeral_and_persistence(tmp_path):
    ephemeral = VectorStore(collection_name="ephemeral_store")
    try:
        ephemeral.add(
            ["a"],
            ["alpha"],
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
        assert ephemeral.count() == 1
        hits = ephemeral.query(np.array([1.0, 0.0], dtype=np.float32), k=1)
        assert hits[0][0] == "a"
        ephemeral.reset()
        assert ephemeral.count() == 0
    finally:
        ephemeral.close()

    persist_dir = tmp_path / "persisted"
    first = VectorStore(collection_name="persist_store", persist_dir=persist_dir)
    try:
        first.add(
            ["p1", "p2"],
            ["first", "second"],
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        assert first.count() == 2
    finally:
        first.close()
    second = VectorStore(collection_name="persist_store", persist_dir=persist_dir)
    try:
        assert second.count() == 2
        hits = second.query(np.array([0.0, 1.0], dtype=np.float32), k=1)
        assert hits[0][0] == "p2"
    finally:
        second.close()


def test_vector_store_ephemeral_instances_are_isolated():
    first = VectorStore(collection_name="shared_ephemeral")
    second = VectorStore(collection_name="shared_ephemeral")
    try:
        first.add(
            ["a"],
            ["alpha"],
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
        assert first.count() == 1
        assert second.count() == 0
    finally:
        first.close()
        second.close()


def test_vector_store_validates_lengths():
    store = VectorStore(collection_name="validation_store")
    try:
        with pytest.raises(ValueError):
            store.add(
                ["a", "b"],
                ["only one"],
                np.zeros((2, 2), dtype=np.float32),
            )
        with pytest.raises(ValueError):
            store.add(
                ["a"],
                ["one"],
                np.zeros((2, 2), dtype=np.float32),
            )
        with pytest.raises(ValueError):
            store.add(
                ["a"],
                ["one"],
                np.zeros((1, 2), dtype=np.float32),
                [{"doc_id": "a"}, {"doc_id": "b"}],
            )
    finally:
        store.close()


# --- reciprocal_rank_fusion ------------------------------------------------


def test_reciprocal_rank_fusion_math():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60)
    assert [doc_id for doc_id, _ in fused] == ["a", "b", "c"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert scores["b"] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert scores["c"] == pytest.approx(1.0 / 63)


def test_reciprocal_rank_fusion_tie_break_by_doc_id():
    fused = reciprocal_rank_fusion([["b"], ["a"]], k=60)
    assert [doc_id for doc_id, _ in fused] == ["a", "b"]
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_reciprocal_rank_fusion_custom_k_and_empty():
    fused = reciprocal_rank_fusion([["a", "b"]], k=1)
    assert dict(fused)["a"] == pytest.approx(0.5)
    assert dict(fused)["b"] == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_reciprocal_rank_fusion_dedupes_within_ranking():
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1.0 / 61)
    assert scores["b"] == pytest.approx(1.0 / 63)


# --- HybridRetriever -------------------------------------------------------


class FakeEmbedder:
    backend = "fake"

    def __init__(self, table: dict[str, list[float]] | None = None):
        self.table = table or {}

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            if text in self.table:
                vector = np.asarray(self.table[text], dtype=np.float32)
            else:
                lower = text.lower()
                vector = np.asarray(
                    [
                        lower.count("cat"),
                        lower.count("dog"),
                        lower.count("apple"),
                    ],
                    dtype=np.float32,
                )
            norm = float(np.linalg.norm(vector))
            rows.append(vector / norm if norm > 0.0 else vector)
        if not rows:
            return np.zeros((0, 3), dtype=np.float32)
        return np.stack(rows).astype(np.float32)


class FakeVectorStore:
    def __init__(self):
        self.ids: list[str] = []
        self.embeddings: list[np.ndarray] = []
        self.texts: list[str] = []
        self.metadatas: list[dict | None] = []

    def add(self, doc_ids, texts, embeddings, metadatas=None):
        matrix = np.asarray(embeddings, dtype=np.float32)
        for index, doc_id in enumerate(doc_ids):
            meta = metadatas[index] if metadatas is not None else None
            if doc_id in self.ids:
                position = self.ids.index(doc_id)
                self.embeddings[position] = matrix[index]
                self.texts[position] = texts[index]
                self.metadatas[position] = meta
            else:
                self.ids.append(doc_id)
                self.embeddings.append(matrix[index])
                self.texts.append(texts[index])
                self.metadatas.append(meta)

    def query(self, embedding, k=3):
        if k <= 0 or not self.ids:
            return []
        query = np.asarray(embedding, dtype=np.float32)
        scored = [
            (doc_id, float(np.dot(query, vector)))
            for doc_id, vector in zip(self.ids, self.embeddings)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def count(self) -> int:
        return len(self.ids)

    def reset(self) -> None:
        self.ids = []
        self.embeddings = []
        self.texts = []
        self.metadatas = []


def _hybrid_fixture():
    documents = [
        Document("d1", "the cat sat on the mat", source="test"),
        Document("d2", "the dog chased the cat around the park", source="test"),
        Document("d3", "apples and oranges are tasty fruit", source="test"),
    ]
    store = DocumentStore(documents)
    bm25 = BM25Retriever(store)
    table = {
        documents[0].text: [1.0, 0.0, 0.0],
        documents[1].text: [0.5, 0.5, 0.0],
        documents[2].text: [0.0, 0.0, 1.0],
    }
    embedder = FakeEmbedder(table)
    vector_store = FakeVectorStore()
    retriever = HybridRetriever(
        store, bm25, embedder, vector_store, top_k=2, rrf_k=60
    )
    return store, retriever, vector_store


def test_hybrid_retriever_index_adds_documents():
    store, retriever, vector_store = _hybrid_fixture()
    retriever.index()
    assert vector_store.count() == 3
    assert vector_store.ids == ["d1", "d2", "d3"]
    assert vector_store.metadatas[0] == {"doc_id": "d1", "source": "test"}
    retriever.index()
    assert vector_store.count() == 3


def test_hybrid_retriever_search_bm25():
    store, retriever, _ = _hybrid_fixture()
    retriever.index()
    results = retriever.search_bm25("cat mat", k=2)
    assert [result.doc_id for result in results] == ["d1", "d2"]
    assert all(isinstance(result, SearchResult) for result in results)
    assert results[0].text == store.get("d1").text
    assert results[0].source == "test"
    assert results[0].score > results[1].score
    assert retriever.search_bm25("cat mat", k=0) == []


def test_hybrid_retriever_search_dense():
    store, retriever, _ = _hybrid_fixture()
    retriever.index()
    results = retriever.search_dense("cat", k=2)
    assert [result.doc_id for result in results] == ["d1", "d2"]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-5)
    assert results[0].text == store.get("d1").text
    assert retriever.search_dense("cat", k=0) == []


def test_hybrid_retriever_search_dense_skips_missing_docs():
    store, retriever, vector_store = _hybrid_fixture()
    retriever.index()
    vector_store.ids.append("ghost")
    vector_store.embeddings.append(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    results = retriever.search_dense("cat", k=3)
    assert [result.doc_id for result in results] == ["d1", "d2"]
    assert all(result.doc_id in store for result in results)


def test_hybrid_retriever_search_hybrid_uses_rrf():
    _, retriever, _ = _hybrid_fixture()
    retriever.index()
    results = retriever.search_hybrid("cat mat", k=2)
    assert [result.doc_id for result in results] == ["d1", "d2"]
    assert results[0].score == pytest.approx(2.0 / 61)
    assert results[1].score == pytest.approx(2.0 / 62)
    top_one = retriever.search_hybrid("cat mat", k=1)
    assert [result.doc_id for result in top_one] == ["d1"]
    assert top_one[0].score == pytest.approx(2.0 / 61)


def test_hybrid_retriever_search_hybrid_empty_store():
    store = DocumentStore([])
    retriever = HybridRetriever(
        store,
        BM25Retriever(store),
        FakeEmbedder(),
        FakeVectorStore(),
        top_k=2,
    )
    retriever.index()
    assert retriever.search_hybrid("cat") == []
    assert retriever.search_dense("cat") == []
    assert retriever.search_bm25("cat") == []
    assert retriever.search("cat") == []


class FakeReranker:
    backend = "fake_reranker"

    def __init__(self):
        self.calls: list[tuple[str, int | None]] = []

    def rerank(self, query, results, top_k=None):
        self.calls.append((query, top_k))
        ranked = list(reversed(results))
        if top_k is not None:
            ranked = ranked[:top_k]
        return [
            SearchResult(
                doc_id=result.doc_id,
                score=float(index),
                text=result.text,
                source=result.source,
            )
            for index, result in enumerate(ranked)
        ]


def test_hybrid_retriever_search_rerank():
    _, retriever, _ = _hybrid_fixture()
    retriever.index()
    fake = FakeReranker()
    retriever.reranker = fake
    reranked = retriever.search("cat mat", k=2, rerank=True)
    assert [result.doc_id for result in reranked] == ["d2", "d1"]
    assert fake.calls == [("cat mat", 2)]
    plain = retriever.search("cat mat", k=2, rerank=False)
    assert [result.doc_id for result in plain] == ["d1", "d2"]
    assert len(fake.calls) == 1


def test_hybrid_retriever_search_lazily_builds_reranker(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    _, retriever, _ = _hybrid_fixture()
    retriever.index()
    assert retriever.reranker is None
    results = retriever.search("cat mat", k=2)
    assert retriever.reranker is not None
    assert retriever.reranker.backend == "lexical_fallback"
    assert len(results) == 2
    assert {result.doc_id for result in results} == {"d1", "d2"}


# --- Reranker --------------------------------------------------------------


def _rerank_docs() -> list[SearchResult]:
    return [
        SearchResult(
            "d1",
            0.1,
            "Once upon a time a little girl found a shiny red ball in the garden.",
        ),
        SearchResult("d2", 0.2, "A little girl played with a ball."),
        SearchResult("d3", 0.3, "A brave dog ran through the park."),
    ]


def test_reranker_lexical_fallback_ordering(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    reranker = Reranker()
    results = _rerank_docs()
    ranked = reranker.rerank(
        "Which story mentions a little girl found a shiny red ball?",
        results,
    )
    assert reranker.backend == "lexical_fallback"
    assert [result.doc_id for result in ranked] == ["d1", "d2", "d3"]
    scores = [result.score for result in ranked]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] > scores[2]
    assert [result.score for result in results] == [0.1, 0.2, 0.3]
    assert [result.doc_id for result in reranker.rerank("red ball", results, top_k=2)] == ["d1", "d2"]
    assert reranker.rerank("red ball", results, top_k=0) == []
    assert reranker.rerank("red ball", []) == []


def test_reranker_lexical_phrase_bonus(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    reranker = Reranker()
    results = [
        SearchResult("split", 0.0, "the ball was red"),
        SearchResult("phrase", 0.0, "the red ball rolled away"),
        SearchResult("none", 0.0, "the dog ran"),
    ]
    ranked = reranker.rerank("red ball", results)
    assert [result.doc_id for result in ranked] == ["phrase", "split", "none"]
    assert ranked[0].score > ranked[1].score > ranked[2].score


def test_reranker_lexical_tie_break_by_doc_id(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    reranker = Reranker()
    results = [
        SearchResult("b", 0.0, "cat"),
        SearchResult("a", 0.0, "cat"),
    ]
    ranked = reranker.rerank("cat", results)
    assert [result.doc_id for result in ranked] == ["a", "b"]
    assert ranked[0].score == pytest.approx(ranked[1].score)


def test_reranker_falls_back_when_transformers_load_fails(monkeypatch):
    _fake_transformers(
        monkeypatch,
        tokenizer_cls=_BrokenLoader,
        model_cls=_BrokenLoader,
        reranker_cls=_BrokenLoader,
    )
    reranker = Reranker(model_id="missing/reranker", device="cpu")
    ranked = reranker.rerank("red ball", _rerank_docs())
    assert reranker.backend == "lexical_fallback"
    assert ranked[0].doc_id == "d1"


def test_reranker_uses_cross_encoder_when_available(monkeypatch):
    torch = pytest.importorskip("torch")

    class _FakeTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            return _FakeTokenizer()

        def __call__(
            self,
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ):
            batch = len(pairs)
            return {
                "input_ids": torch.ones((batch, 2), dtype=torch.long),
                "attention_mask": torch.ones((batch, 2), dtype=torch.long),
            }

    class _FakeModel:
        @staticmethod
        def from_pretrained(model_id):
            return _FakeModel()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0]
            logits = torch.tensor(
                [[0.1], [0.9], [0.5]][:batch], dtype=torch.float32
            )
            return types.SimpleNamespace(logits=logits)

    _fake_transformers(
        monkeypatch,
        tokenizer_cls=_FakeTokenizer,
        model_cls=_BrokenLoader,
        reranker_cls=_FakeModel,
    )
    reranker = Reranker(model_id="fake/reranker", device="cpu")
    ranked = reranker.rerank("red ball", _rerank_docs())
    assert reranker.backend == "cross_encoder"
    assert [result.doc_id for result in ranked] == ["d2", "d3", "d1"]
    assert [result.score for result in ranked] == pytest.approx([0.9, 0.5, 0.1])


# --- build_rag_stack -------------------------------------------------------


_STACK_STORIES = [
    "Once upon a time a little girl named Lucy found a shiny red ball in the green garden while she was playing with her friends.",
    "A brave little dog named Max ran through the sunny park and chased a yellow butterfly around the tall trees.",
    "A clever robot named Bolt loved to bake warm chocolate cookies for all of his friends in the cozy kitchen.",
    "A tiny blue bird sang a happy song on the old oak branch while the morning sun rose over the quiet hills.",
]


def _write_val(path: Path, stories: list[str]) -> Path:
    path.write_text("<|endoftext|>".join(stories), encoding="utf-8")
    return path


def test_build_rag_stack_with_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    val = _write_val(tmp_path / "val.txt", _STACK_STORIES)
    corpus_dir = tmp_path / "corpus"
    store, retriever, reranker = build_rag_stack(
        corpus_source=val,
        max_docs=4,
        corpus_dir=corpus_dir,
        top_k=2,
    )
    assert isinstance(store, DocumentStore)
    assert isinstance(retriever, HybridRetriever)
    assert isinstance(reranker, Reranker)
    assert len(store) == 4
    assert (corpus_dir / "story_001.txt").exists()
    assert (corpus_dir / "manifest.json").exists()
    assert retriever.embedder.backend == "hashing_fallback"
    assert reranker.backend == "lexical_fallback"
    assert retriever.reranker is reranker
    assert retriever.top_k == 2
    assert retriever.vector_store.count() == 4
    bm25 = retriever.search_bm25("shiny red ball", k=2)
    assert bm25 and bm25[0].doc_id == "story_001"
    dense = retriever.search_dense("shiny red ball", k=2)
    assert dense and dense[0].doc_id == "story_001"
    hybrid = retriever.search_hybrid("shiny red ball", k=2)
    assert hybrid and hybrid[0].doc_id == "story_001"
    results = retriever.search("shiny red ball", k=2)
    assert results and results[0].doc_id == "story_001"
    assert len(results) <= 2
    reranked = reranker.rerank("shiny red ball", hybrid, top_k=2)
    assert len(reranked) <= 2


def test_build_rag_stack_missing_corpus_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_rag_stack(
            corpus_source=tmp_path / "missing.txt",
            corpus_dir=tmp_path / "corpus",
        )


def test_default_model_constants():
    assert DEFAULT_EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert (
        DEFAULT_RERANKER_MODEL
        == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
