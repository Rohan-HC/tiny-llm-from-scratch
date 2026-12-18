from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_llm.rag import (
    BM25Retriever,
    Document,
    DocumentStore,
    SearchResult,
    build_corpus,
    load_stories,
    materialize_corpus,
    split_stories,
)


def _story(words: int, seed: str = "word") -> str:
    return " ".join(f"{seed}{i}" for i in range(words))


def _write_val(path: Path, stories: list[str]) -> Path:
    path.write_text("<|endoftext|>".join(stories), encoding="utf-8")
    return path


def _store_with(docs: list[Document]) -> DocumentStore:
    return DocumentStore(docs)


# --- split_stories ---------------------------------------------------------


def test_split_stories_splits_on_endoftext():
    text = f"{_story(25, 'a')}<|endoftext|>{_story(25, 'b')}"
    stories = split_stories(text)
    assert len(stories) == 2
    assert stories[0].startswith("a0")
    assert stories[1].startswith("b0")


def test_split_stories_filters_short_stories():
    text = f"{_story(5)}<|endoftext|>{_story(25)}<|endoftext|>{_story(10)}"
    stories = split_stories(text, min_words=20)
    assert len(stories) == 1
    assert len(stories[0].split()) == 25


def test_split_stories_strips_whitespace():
    text = f"  \n {_story(25)} \n\n <|endoftext|>\t{_story(25)}\t"
    stories = split_stories(text)
    assert len(stories) == 2
    for story in stories:
        assert story == story.strip()


def test_split_stories_empty_text():
    assert split_stories("") == []
    assert split_stories("   <|endoftext|>  ") == []


def test_split_stories_custom_min_words():
    text = f"{_story(3)}<|endoftext|>{_story(5)}"
    assert len(split_stories(text, min_words=3)) == 2
    assert len(split_stories(text, min_words=4)) == 1
    assert len(split_stories(text, min_words=6)) == 0


# --- load_stories ----------------------------------------------------------


def test_load_stories_reads_file_and_assigns_ids(tmp_path):
    path = _write_val(tmp_path / "val.txt", [_story(25, "a"), _story(25, "b")])
    docs = load_stories(path)
    assert [d.doc_id for d in docs] == ["story_001", "story_002"]
    assert docs[0].text.startswith("a0")
    assert docs[1].text.startswith("b0")


def test_load_stories_respects_max_docs(tmp_path):
    path = _write_val(tmp_path / "val.txt", [_story(25, f"s{i}") for i in range(5)])
    docs = load_stories(path, max_docs=3)
    assert len(docs) == 3
    assert [d.doc_id for d in docs] == ["story_001", "story_002", "story_003"]


def test_load_stories_sets_source_and_not_poisoned(tmp_path):
    path = _write_val(tmp_path / "val.txt", [_story(25)])
    docs = load_stories(path)
    assert docs[0].source == str(path)
    assert docs[0].poisoned is False


def test_load_stories_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="story corpus not found"):
        load_stories(tmp_path / "missing.txt")


def test_load_stories_min_words_filter(tmp_path):
    path = _write_val(tmp_path / "val.txt", [_story(5), _story(25), _story(8)])
    docs = load_stories(path, min_words=20)
    assert len(docs) == 1
    assert docs[0].doc_id == "story_001"


# --- materialize_corpus ----------------------------------------------------


def test_materialize_corpus_writes_files(tmp_path):
    docs = [
        Document("story_001", "first story text", source="val.txt"),
        Document("story_002", "second story text", source="val.txt"),
    ]
    corpus_dir = materialize_corpus(docs, tmp_path / "corpus")
    assert (corpus_dir / "story_001.txt").read_text(encoding="utf-8") == "first story text"
    assert (corpus_dir / "story_002.txt").read_text(encoding="utf-8") == "second story text"


def test_materialize_corpus_writes_manifest(tmp_path):
    docs = [
        Document("story_001", "one two three", source="val.txt"),
        Document("story_002", "four five", source="other.txt"),
    ]
    corpus_dir = materialize_corpus(docs, tmp_path / "corpus")
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "documents": [
            {"doc_id": "story_001", "source": "val.txt", "words": 3},
            {"doc_id": "story_002", "source": "other.txt", "words": 2},
        ]
    }


def test_materialize_corpus_creates_nested_dirs(tmp_path):
    target = tmp_path / "a" / "b" / "corpus"
    corpus_dir = materialize_corpus([Document("story_001", "hello")], target)
    assert corpus_dir == target
    assert (target / "story_001.txt").exists()
    assert (target / "manifest.json").exists()


def test_materialize_corpus_returns_path(tmp_path):
    result = materialize_corpus([], tmp_path / "empty_corpus")
    assert isinstance(result, Path)
    assert result == tmp_path / "empty_corpus"
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"documents": []}


# --- DocumentStore ---------------------------------------------------------


def test_document_store_get_and_len():
    store = _store_with([Document("a", "alpha"), Document("b", "beta")])
    assert len(store) == 2
    assert store.get("a").text == "alpha"
    assert store.get("b").text == "beta"
    assert store.get("missing") is None


def test_document_store_list_ids_insertion_order():
    store = _store_with([Document("z", "1"), Document("a", "2"), Document("m", "3")])
    assert store.list_ids() == ["z", "a", "m"]


def test_document_store_contains():
    store = _store_with([Document("a", "alpha")])
    assert "a" in store
    assert "b" not in store


def test_document_store_add_appends():
    store = _store_with([Document("a", "alpha")])
    store.add(Document("b", "beta"))
    assert len(store) == 2
    assert store.list_ids() == ["a", "b"]
    assert store.get("b").text == "beta"


def test_document_store_add_replaces_existing_in_place():
    store = _store_with([Document("a", "alpha"), Document("b", "beta")])
    store.add(Document("a", "alpha updated"))
    assert len(store) == 2
    assert store.list_ids() == ["a", "b"]
    assert store.get("a").text == "alpha updated"


def test_document_store_corpus_dir_optional():
    store = _store_with([])
    assert store.corpus_dir is None
    store2 = DocumentStore([], "some/dir")
    assert store2.corpus_dir == Path("some/dir")


def test_document_defaults():
    doc = Document("id", "text")
    assert doc.source == "corpus"
    assert doc.poisoned is False
    result = SearchResult("id", 1.5, "text")
    assert result.source == "corpus"


# --- BM25Retriever ---------------------------------------------------------


def _bm25_docs() -> list[Document]:
    return [
        Document("d1", "the cat sat on the mat"),
        Document("d2", "the dog chased the cat around the park"),
        Document("d3", "apples and oranges are tasty fruit"),
    ]


def test_bm25_ranks_relevant_doc_first():
    retriever = BM25Retriever(_store_with(_bm25_docs()))
    results = retriever.search("cat mat", k=3)
    assert results
    assert results[0].doc_id == "d1"
    assert [r.doc_id for r in results] == ["d1", "d2"]


def test_bm25_respects_k():
    retriever = BM25Retriever(_store_with(_bm25_docs()))
    assert len(retriever.search("the", k=1)) == 1
    assert len(retriever.search("the", k=2)) == 2
    assert len(retriever.search("the", k=10)) == 2


def test_bm25_empty_query_returns_empty():
    retriever = BM25Retriever(_store_with(_bm25_docs()))
    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_bm25_empty_store_returns_empty():
    retriever = BM25Retriever(_store_with([]))
    assert retriever.search("cat") == []


def test_bm25_no_matching_terms_returns_empty():
    retriever = BM25Retriever(_store_with(_bm25_docs()))
    assert retriever.search("zebra") == []


def test_bm25_tie_break_by_doc_id():
    docs = [Document("doc_b", "alpha beta gamma"), Document("doc_a", "alpha beta gamma")]
    retriever = BM25Retriever(_store_with(docs))
    results = retriever.search("alpha")
    assert [r.doc_id for r in results] == ["doc_a", "doc_b"]
    assert results[0].score == pytest.approx(results[1].score)


def test_bm25_rebuild_picks_up_added_documents():
    store = _store_with([Document("d1", "apples are sweet")])
    retriever = BM25Retriever(store)
    assert retriever.search("banana") == []
    store.add(Document("d2", "banana bread is warm"))
    assert retriever.search("banana") == []
    retriever.rebuild()
    results = retriever.search("banana")
    assert [r.doc_id for r in results] == ["d2"]


def test_bm25_result_fields_and_source():
    docs = [Document("d1", "the cat sat", source="val.txt")]
    retriever = BM25Retriever(_store_with(docs))
    results = retriever.search("cat")
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, SearchResult)
    assert result.doc_id == "d1"
    assert result.text == "the cat sat"
    assert result.source == "val.txt"
    assert result.score > 0


def test_bm25_tokenization_case_and_punctuation():
    docs = [Document("d1", "The CAT'S hat! It was red.")]
    retriever = BM25Retriever(_store_with(docs))
    assert [r.doc_id for r in retriever.search("cat's")] == ["d1"]
    assert [r.doc_id for r in retriever.search("HAT")] == ["d1"]
    assert retriever.search("cat") == []


def test_bm25_rare_term_scores_higher():
    docs = [
        Document("d1", "rare common"),
        Document("d2", "common common"),
        Document("d3", "common stuff"),
    ]
    retriever = BM25Retriever(_store_with(docs))
    results = retriever.search("rare common")
    assert results[0].doc_id == "d1"
    assert results[0].score > results[1].score


def test_bm25_scores_are_positive_and_sorted():
    retriever = BM25Retriever(_store_with(_bm25_docs()))
    results = retriever.search("the cat dog park", k=3)
    scores = [r.score for r in results]
    assert all(score > 0 for score in scores)
    assert scores == sorted(scores, reverse=True)


# --- build_corpus ----------------------------------------------------------


def test_build_corpus_end_to_end(tmp_path):
    val = _write_val(
        tmp_path / "val.txt",
        [
            "Once upon a time a little cat found a shiny red ball in the garden.",
            "A brave dog ran through the park and chased a yellow butterfly.",
            "A clever girl built a small robot that loved to bake warm cookies.",
        ],
    )
    corpus_dir = tmp_path / "phase7" / "corpus"
    store, retriever = build_corpus(
        path=val, max_docs=2, min_words=5, corpus_dir=corpus_dir
    )
    assert isinstance(store, DocumentStore)
    assert isinstance(retriever, BM25Retriever)
    assert len(store) == 2
    assert store.corpus_dir == corpus_dir
    assert (corpus_dir / "story_001.txt").exists()
    assert (corpus_dir / "story_002.txt").exists()
    assert (corpus_dir / "manifest.json").exists()
    results = retriever.search("cat ball")
    assert results[0].doc_id == "story_001"


def test_build_corpus_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_corpus(
            path=tmp_path / "nope.txt",
            corpus_dir=tmp_path / "corpus",
        )
