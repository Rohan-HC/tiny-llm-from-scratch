from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.rag_advanced import (
    CURATED_PARAPHRASED_QA,
    DEFAULT_RESULTS,
    Chunk,
    ChunkIndex,
    ChunkStore,
    _matches_metadata,
    _paraphrase_text,
    _search_method,
    _SYNONYMS,
    answer_correct,
    assign_category,
    build_paraphrased_qa_set,
    build_parser,
    build_pdf_chunk_corpus,
    build_phrase_qa_set,
    build_qa_training_pairs,
    chunk_text,
    create_pdf_bytes,
    create_pdf_corpus,
    evaluate_closed_book,
    evaluate_metadata_filter,
    evaluate_rag,
    evaluate_retrieval,
    extractive_answer,
    finetune_qa_lora,
    main,
    parse_pdf_bytes,
    parse_pdf_file,
    run_rag_advanced,
)
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    OFFLINE_ENV_VAR,
    HashingEmbedder,
)

STORIES = [
    "Once upon a time a little girl named Lucy found a shiny red ball in the green garden while she was playing with her friends.",
    "A brave little dog named Max ran through the sunny park and chased a yellow butterfly around the tall trees.",
    "A clever robot named Bolt loved to bake warm chocolate cookies for all of his friends in the cozy kitchen.",
    "A tiny blue bird sang a happy song on the old oak branch while the morning sun rose over the quiet hills.",
    "A young boy named Sam built a wooden boat and sailed it across the calm lake with his smiling sister.",
    "A little cat named Mia found a purple box in the cold attic and shared the toys inside with her brother.",
]

METHODS = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")


def _write_val(path: Path, stories: list[str]) -> Path:
    path.write_text("<|endoftext|>".join(stories), encoding="utf-8")
    return path


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            "c1",
            "d1",
            "d1.pdf",
            "animals",
            "A little dog named Max ran through the park and chased a yellow butterfly.",
            chunk_index=0,
            token_count=13,
            story_id="story_001",
        ),
        Chunk(
            "c2",
            "d2",
            "d2.pdf",
            "family",
            "A little girl named Lucy found a shiny red ball in the green garden with her mom.",
            chunk_index=0,
            token_count=16,
            story_id="story_002",
        ),
        Chunk(
            "c3",
            "d3",
            "d3.pdf",
            "magic",
            "A magical fairy waved a wand and made the garden glow with rainbow colors.",
            chunk_index=0,
            token_count=14,
            story_id="story_003",
        ),
        Chunk(
            "c4",
            "d4",
            "d4.pdf",
            "animals",
            "A tiny blue bird sang a happy song on the old oak branch in the forest.",
            chunk_index=0,
            token_count=15,
            story_id="story_004",
        ),
    ]


class FakeTokenizer:
    special_to_id = {"<|endoftext|>": 63}

    def encode(self, text: str) -> list[int]:
        return [min(62, (ord(char) % 62) + 1) for char in str(text)][:60]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(97 + (int(token) % 26)) for token in ids)


def _tiny_model() -> GPT:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64, block_size=64, n_layer=1, n_head=2, n_embd=32
    )
    return GPT(cfg)


# --- categories and chunking ----------------------------------------------


def test_assign_category_keywords():
    assert assign_category("A magical fairy waved a wand.") == "magic"
    assert assign_category("They sailed a boat across the pond.") == "adventure"
    assert assign_category("A little dog chased a cat.") == "animals"
    assert assign_category("Her mom and dad baked bread.") == "family"
    assert assign_category("They share and play together.") == "friendship"
    assert assign_category("The table was clean.") == "everyday"


def test_chunk_text_overlap_and_validation():
    text = " ".join(f"w{index}" for index in range(25))
    chunks = chunk_text(text, chunk_tokens=10, overlap_ratio=0.2)
    assert len(chunks) == 3
    assert [chunk["token_count"] for chunk in chunks] == [10, 10, 9]
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert [chunk["start_token"] for chunk in chunks] == [0, 8, 16]
    assert [chunk["end_token"] for chunk in chunks] == [10, 18, 25]
    first = chunks[0]["text"].split()
    second = chunks[1]["text"].split()
    third = chunks[2]["text"].split()
    assert first[-2:] == second[:2]
    assert second[-2:] == third[:2]
    assert chunk_text("", chunk_tokens=10) == []
    assert chunk_text("   ", chunk_tokens=10) == []
    with pytest.raises(ValueError):
        chunk_text(text, chunk_tokens=0)
    with pytest.raises(ValueError):
        chunk_text(text, chunk_tokens=10, overlap_ratio=1.0)
    with pytest.raises(ValueError):
        chunk_text(text, chunk_tokens=10, overlap_ratio=-0.1)


def test_chunk_text_zero_overlap_and_exact_multiple():
    text = " ".join(f"w{index}" for index in range(20))
    chunks = chunk_text(text, chunk_tokens=10, overlap_ratio=0.0)
    assert len(chunks) == 2
    assert [chunk["token_count"] for chunk in chunks] == [10, 10]
    assert chunks[0]["text"].split()[-1] == "w9"
    assert chunks[1]["text"].split()[0] == "w10"


# --- PDF corpus ------------------------------------------------------------


def test_create_pdf_bytes_and_parse_roundtrip():
    data = create_pdf_bytes(STORIES[0], title="Test Story")
    assert data.startswith(b"%PDF")
    parsed = parse_pdf_bytes(data)
    assert "Lucy" in parsed
    assert "garden" in parsed
    assert "shiny" in parsed


def test_create_pdf_corpus_files_and_fidelity(tmp_path):
    corpus = create_pdf_corpus(STORIES[:3], out_dir=tmp_path / "pdfs")
    stats = corpus["stats"]
    assert stats["pdf_count"] == 3
    assert stats["total_pages"] >= 3
    assert stats["cleaned_up"] is False
    assert stats["parse_fidelity"]["token_f1"] > 0.95
    assert stats["parse_fidelity"]["char_similarity"] > 0.95
    assert set(stats["categories"]) <= {
        "magic",
        "adventure",
        "animals",
        "family",
        "friendship",
        "everyday",
    }
    for pdf in corpus["pdfs"]:
        path = Path(pdf["path"])
        assert path.exists()
        assert path.suffix == ".pdf"
        assert pdf["source"] == path.name
        assert pdf["doc_id"].startswith("pdf_")
        assert pdf["story_id"].startswith("story_")
        assert parse_pdf_file(path).strip()
        assert pdf["parsed_text"]
        assert pdf["parse_fidelity"]["token_recall"] > 0.95


def test_build_pdf_chunk_corpus_metadata_and_overlap(tmp_path):
    chunks, stats = build_pdf_chunk_corpus(
        STORIES[:3],
        pdf_dir=tmp_path / "pdfs",
        chunk_tokens=20,
        overlap_ratio=0.2,
    )
    assert stats["pdf_count"] == 3
    assert stats["chunk_count"] == len(chunks)
    assert stats["chunk_tokens"] == 20
    assert stats["overlap_tokens"] == 4
    assert stats["avg_chunk_tokens"] <= 20.0
    assert stats["min_chunk_tokens"] >= 1
    assert stats["max_chunk_tokens"] <= 20
    assert stats["cleaned_up"] is False
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        metadata = chunk.metadata()
        assert set(metadata) == {
            "chunk_id",
            "doc_id",
            "source",
            "category",
            "chunk_index",
            "token_count",
            "story_id",
        }
        assert metadata["chunk_id"] == chunk.chunk_id
        assert metadata["doc_id"] == chunk.doc_id
        assert metadata["source"].endswith(".pdf")
        assert metadata["category"] in {
            "magic",
            "adventure",
            "animals",
            "family",
            "friendship",
            "everyday",
        }
        assert chunk.text.strip()
        assert chunk.token_count == len(chunk.text.split())
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk)
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=lambda chunk: chunk.chunk_index)
        for first, second in zip(doc_chunks, doc_chunks[1:]):
            if first.token_count == 20:
                assert first.text.split()[-4:] == second.text.split()[:4]


def test_build_pdf_chunk_corpus_cleans_temp_dir():
    chunks, stats = build_pdf_chunk_corpus(
        STORIES[:2], pdf_dir=None, chunk_tokens=30, overlap_ratio=0.2
    )
    assert chunks
    assert stats["cleaned_up"] is True
    assert not Path(stats["pdf_dir"]).exists()


# --- metadata filtering ----------------------------------------------------


def test_matches_metadata_variants():
    metadata = {"category": "animals", "doc_id": "d1"}
    assert _matches_metadata(metadata, None) is True
    assert _matches_metadata(metadata, {}) is True
    assert _matches_metadata(metadata, {"category": "animals"}) is True
    assert _matches_metadata(metadata, {"category": "family"}) is False
    assert _matches_metadata(metadata, {"missing": "x"}) is False
    assert _matches_metadata(metadata, {"category": ["animals", "family"]}) is True
    assert _matches_metadata(metadata, {"category": ("family",)}) is False
    assert _matches_metadata(
        metadata, lambda meta: meta["doc_id"] == "d1"
    ) is True
    assert _matches_metadata(
        metadata, lambda meta: meta["doc_id"] == "d2"
    ) is False


def test_chunk_store_filtering():
    store = ChunkStore(_chunks())
    assert len(store) == 4
    assert store.list_ids() == ["c1", "c2", "c3", "c4"]
    assert "c1" in store
    assert "missing" not in store
    assert store.get("c1").category == "animals"
    assert store.get("missing") is None
    assert [chunk.chunk_id for chunk in store.filter()] == [
        "c1",
        "c2",
        "c3",
        "c4",
    ]
    assert [chunk.chunk_id for chunk in store.filter({"category": "animals"})] == [
        "c1",
        "c4",
    ]
    assert [
        chunk.chunk_id
        for chunk in store.filter({"category": ["family", "magic"]})
    ] == ["c2", "c3"]
    assert [
        chunk.chunk_id
        for chunk in store.filter(lambda meta: meta["doc_id"] == "d2")
    ] == ["c2"]
    assert store.filter({"category": "missing"}) == []


def test_chunk_index_metadata_filtering(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    index = ChunkIndex(_chunks(), top_k=2)
    for method in METHODS:
        results = _search_method(
            index, method, "shiny red ball", 2, {"category": "family"}
        )
        assert [result.doc_id for result in results] == ["c2"]
        results = _search_method(
            index,
            method,
            "little dog park",
            3,
            {"category": ["animals", "magic"]},
        )
        assert results
        assert all(
            index.store.get(result.doc_id).category in {"animals", "magic"}
            for result in results
        )
        assert (
            _search_method(
                index, method, "shiny red ball", 2, {"category": "missing"}
            )
            == []
        )
    callable_results = index.search(
        "little dog", k=2, metadata_filter=lambda meta: meta["doc_id"] == "d1"
    )
    assert [result.doc_id for result in callable_results] == ["c1"]
    assert index.search_bm25("shiny red ball", k=0) == []
    assert index.search_dense("", k=2) == []
    assert index.search_hybrid("shiny red ball", k=0) == []
    assert index.search("shiny red ball", k=0) == []
    assert isinstance(index.rerank_score("shiny red ball", _chunks()[1].text), float)
    assert isinstance(index.dense_score("shiny red ball", _chunks()[1].text), float)


def test_chunk_index_empty_store(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    index = ChunkIndex([], top_k=2)
    assert index.search_bm25("cat") == []
    assert index.search_dense("cat") == []
    assert index.search_hybrid("cat") == []
    assert index.search("cat") == []
    assert index.rerank_score("cat", "text") == 0.0
    assert index.dense_score("cat", "text") == 0.0


# --- QA sets ---------------------------------------------------------------


def test_build_phrase_qa_set_structure_and_determinism(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    chunks = _chunks()
    qa_set = build_phrase_qa_set(chunks, num_questions=4, seed=1337)
    assert len(qa_set) == 4
    assert build_phrase_qa_set(chunks, num_questions=4, seed=1337) == qa_set
    store = ChunkStore(chunks)
    for item in qa_set:
        assert item["question"].startswith("Which passage mentions ")
        assert item["question"].endswith("?")
        assert item["question_type"] == "phrase"
        assert item["relevant_chunk_ids"]
        assert all(chunk_id in store for chunk_id in item["relevant_chunk_ids"])
        assert item["answer"]
        assert item["answer_keywords"] == [item["phrase"].lower()]
        assert item["content_word_overlap"] == 1.0
        assert answer_correct(item, item["answer"]) is True
        phrase_norm = item["phrase"].lower()
        assert any(
            phrase_norm in store.get(chunk_id).text.lower()
            for chunk_id in item["relevant_chunk_ids"]
        )
    assert build_phrase_qa_set([], num_questions=4) == []
    assert build_phrase_qa_set(chunks, num_questions=0) == []


def test_paraphrase_text_synonyms_and_case():
    paraphrased = _paraphrase_text(
        "The little girl found a shiny red ball.", _SYNONYMS
    )
    assert paraphrased.startswith("The ")
    assert "small" in paraphrased
    assert "youngster" in paraphrased
    assert "discovered" in paraphrased
    assert "bright" in paraphrased
    assert "crimson" in paraphrased
    assert "sphere" in paraphrased
    assert paraphrased.endswith(".")


def test_build_paraphrased_qa_set_curated(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    chunks = [
        Chunk(
            "c13",
            "pdf_013",
            "pdf_013.pdf",
            "animals",
            "Once upon a time there was a big pumpkin. A little bug started to sing a beautiful song.",
            token_count=18,
            story_id="story_013",
        ),
        Chunk(
            "c14",
            "pdf_014",
            "pdf_014.pdf",
            "family",
            "A baby wanted to sell his toy truck. A man gave him candy.",
            token_count=13,
            story_id="story_014",
        ),
    ]
    curated = [CURATED_PARAPHRASED_QA[0], CURATED_PARAPHRASED_QA[3]]
    qa_set = build_paraphrased_qa_set(
        chunks, num_questions=2, seed=1337, curated=curated
    )
    assert len(qa_set) == 2
    assert qa_set[0]["question"] == CURATED_PARAPHRASED_QA[0]["question"]
    assert qa_set[0]["relevant_chunk_ids"] == ["c13"]
    assert qa_set[0]["answer_keywords"] == ["pumpkin"]
    assert qa_set[0]["question_type"] == "paraphrased"
    assert qa_set[0]["content_word_overlap"] <= 0.5
    assert qa_set[1]["question"] == CURATED_PARAPHRASED_QA[3]["question"]
    assert qa_set[1]["relevant_chunk_ids"] == ["c14"]
    assert qa_set[1]["answer_keywords"] == ["toy", "truck"]
    assert (
        build_paraphrased_qa_set(
            chunks, num_questions=2, seed=1337, curated=curated
        )
        == qa_set
    )
    default_set = build_paraphrased_qa_set(chunks, num_questions=2, seed=1337)
    assert [item["question"] for item in default_set] == [
        CURATED_PARAPHRASED_QA[0]["question"],
        CURATED_PARAPHRASED_QA[1]["question"],
    ]


def test_build_paraphrased_qa_set_fallback(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    chunks = _chunks()
    qa_set = build_paraphrased_qa_set(chunks, num_questions=3, seed=1337)
    assert len(qa_set) == 3
    assert build_paraphrased_qa_set(chunks, num_questions=3, seed=1337) == qa_set
    store = ChunkStore(chunks)
    for item in qa_set:
        assert item["question"].startswith(
            "Which passage describes a scene where "
        )
        assert item["question"].endswith("?")
        assert item["question_type"] == "paraphrased"
        assert item["relevant_chunk_ids"]
        assert all(chunk_id in store for chunk_id in item["relevant_chunk_ids"])
        assert item["answer"]
        assert item["answer_keywords"]
        assert 0.0 <= item["content_word_overlap"] <= 1.0
        assert 0.0 <= item["jaccard"] <= 1.0
    assert build_paraphrased_qa_set([], num_questions=3) == []
    assert build_paraphrased_qa_set(chunks, num_questions=0) == []


# --- retrieval evaluation --------------------------------------------------


def test_evaluate_retrieval_offline(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    index = ChunkIndex(_chunks(), top_k=2)
    qa_set = build_phrase_qa_set(_chunks(), num_questions=4, seed=1337)
    results = evaluate_retrieval(index, qa_set, top_k=2)
    assert results["n"] == 4
    assert results["top_k"] == 2
    assert set(results["methods"]) == set(METHODS)
    for method in METHODS:
        metrics = results["methods"][method]
        assert set(metrics) == {
            "recall_at_k",
            "mrr",
            "ndcg_at_k",
            "latency_ms",
            "latency_p50_ms",
            "latency_p95_ms",
        }
        for key in ("recall_at_k", "mrr", "ndcg_at_k"):
            assert 0.0 <= metrics[key] <= 1.0
        for key in ("latency_ms", "latency_p50_ms", "latency_p95_ms"):
            assert metrics[key] >= 0.0
    second = evaluate_retrieval(index, qa_set, top_k=2)
    for method in METHODS:
        for key in ("recall_at_k", "mrr", "ndcg_at_k"):
            assert results["methods"][method][key] == pytest.approx(
                second["methods"][method][key]
            )
    empty = evaluate_retrieval(index, [], top_k=2)
    assert empty["n"] == 0
    for method in METHODS:
        assert empty["methods"][method]["recall_at_k"] == 0.0
        assert empty["methods"][method]["latency_ms"] == 0.0


def test_evaluate_metadata_filter_offline(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    index = ChunkIndex(_chunks(), top_k=2)
    qa_set = build_phrase_qa_set(_chunks(), num_questions=4, seed=1337)
    results = evaluate_metadata_filter(index, qa_set, top_k=2)
    assert results["n_queries"] == 4
    assert results["top_k"] == 2
    assert results["filter_compliance"] == pytest.approx(1.0)
    assert results["negative_control_compliance"] == pytest.approx(1.0)
    assert results["list_filter_compliance"] == pytest.approx(1.0)
    assert results["negative_control_recall_at_k"] == pytest.approx(0.0)
    assert 0.0 <= results["filtered_recall_at_k"] <= 1.0
    assert 0.0 <= results["unfiltered_recall_at_k"] <= 1.0
    assert set(results["categories"]) == {
        "animals",
        "family",
        "magic",
    }
    empty = evaluate_metadata_filter(index, [], top_k=2)
    assert empty["n_queries"] == 0
    assert empty["filter_compliance"] == 0.0


# --- extractive answers and scoring ---------------------------------------


def test_extractive_answer_and_answer_correct(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    contexts = [
        "A dog ran through the park. A little girl found a shiny red ball in the garden."
    ]
    answer = extractive_answer(
        "Which passage mentions shiny red ball?", contexts
    )
    assert "shiny red ball" in answer
    with_embedder = extractive_answer(
        "Which passage mentions shiny red ball?",
        contexts,
        embedder=HashingEmbedder(dim=64),
    )
    assert "shiny red ball" in with_embedder
    assert extractive_answer("question", []) == ""
    assert extractive_answer("question", [""]) == ""
    item = {
        "question_type": "paraphrased",
        "answer": "a shiny red ball",
        "answer_keywords": ["shiny", "ball"],
    }
    assert answer_correct(item, "She found a shiny red ball.") is True
    assert answer_correct(item, "She found a ball.") is False
    assert answer_correct(item, "") is False
    assert answer_correct(
        {"question_type": "unanswerable", "answer_keywords": []}, "anything"
    ) is False
    assert answer_correct(
        {"question_type": "phrase", "answer": "a red ball"}, "It was a red ball."
    ) is True


# --- RAG vs fine-tuning ----------------------------------------------------


def test_build_qa_training_pairs_extraction():
    stories = [
        "Once upon a time there was a little girl named Lucy. She loved to go to the store to buy sweets. Lucy found a shiny red ball in the garden.",
        "Lily and Tom were twins who liked to decorate things. Lily wanted to make it more pretty.",
        "Once upon a time, there was a king. The king decided to take another soak in the bathtub.",
        "Once upon a time, there was a big pumpkin. A little bug started to sing a beautiful song.",
    ]
    pairs = build_qa_training_pairs(stories, max_pairs_per_story=3)
    assert pairs
    assert build_qa_training_pairs(stories, max_pairs_per_story=3) == pairs
    questions = [pair["question"] for pair in pairs]
    assert len(questions) == len(set(questions))
    for pair in pairs:
        assert set(pair) == {
            "question",
            "answer",
            "answer_keywords",
            "story_id",
        }
        assert pair["question"].endswith("?")
        assert pair["answer"]
        assert pair["answer_keywords"]
        assert pair["story_id"].startswith("story_")
    by_story: dict[str, list[dict]] = {}
    for pair in pairs:
        by_story.setdefault(pair["story_id"], []).append(pair)
    assert all(len(group) <= 3 for group in by_story.values())
    assert any(
        pair["answer"] == "Lucy" and pair["answer_keywords"] == ["lucy"]
        for pair in pairs
    )
    assert any(pair["answer"] == "Lily" for pair in pairs)
    assert any(pair["answer"] == "king" for pair in pairs)
    assert any(pair["answer"] == "pumpkin" for pair in pairs)
    assert any("what did Lucy find?" in pair["question"] for pair in pairs)
    assert build_qa_training_pairs([]) == []


def test_evaluate_closed_book_and_rag_with_tiny_model(monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")
    model = _tiny_model()
    tokenizer = FakeTokenizer()
    qa_set = [
        {
            "question": "What is the name?",
            "answer": "Lucy",
            "answer_keywords": ["lucy"],
            "relevant_chunk_ids": ["c2"],
            "question_type": "paraphrased",
        },
        {
            "question": "What did she find?",
            "answer": "a red ball",
            "answer_keywords": ["ball"],
            "relevant_chunk_ids": ["c2"],
            "question_type": "paraphrased",
        },
    ]
    closed = evaluate_closed_book(
        model,
        tokenizer,
        qa_set,
        block_size=64,
        device="cpu",
        max_new_tokens=3,
    )
    assert closed["n"] == 2
    for key in ("accuracy", "exact_match", "token_f1"):
        assert 0.0 <= closed[key] <= 1.0
    assert len(closed["predictions"]) == 2
    assert set(closed["predictions"][0]) == {
        "question",
        "gold",
        "prediction",
        "correct",
        "exact_match",
        "token_f1",
    }
    index = ChunkIndex(_chunks(), top_k=2)
    rag = evaluate_rag(
        index,
        qa_set,
        model=model,
        tokenizer=tokenizer,
        block_size=64,
        device="cpu",
        top_k=2,
        max_new_tokens=3,
    )
    assert rag["n"] == 2
    assert rag["method"] == "hybrid_rerank"
    assert 0.0 <= rag["retrieval_hit_rate"] <= 1.0
    assert rag["rag_extractive"]["n"] == 2
    assert rag["rag_tiny_model"]["n"] == 2
    assert 0.0 <= rag["rag_extractive"]["accuracy"] <= 1.0
    assert 0.0 <= rag["rag_tiny_model"]["accuracy"] <= 1.0
    no_model = evaluate_rag(index, qa_set, top_k=2)
    assert no_model["rag_tiny_model"] is None
    empty_closed = evaluate_closed_book(model, tokenizer, [], block_size=64)
    assert empty_closed["n"] == 0
    empty_rag = evaluate_rag(index, [], top_k=2)
    assert empty_rag["n"] == 0
    assert empty_rag["rag_tiny_model"] is None


def test_finetune_qa_lora_tiny_model():
    model = _tiny_model()
    tokenizer = FakeTokenizer()
    train_pairs = [
        {"question": "What is the name?", "answer": "Lucy"},
        {"question": "What did she find?", "answer": "a ball"},
    ]
    eval_qa = [
        {
            "question": "What is the name?",
            "answer": "Lucy",
            "answer_keywords": ["lucy"],
            "question_type": "paraphrased",
        },
        {
            "question": "What did she find?",
            "answer": "a ball",
            "answer_keywords": ["ball"],
            "question_type": "paraphrased",
        },
    ]
    results, trained = finetune_qa_lora(
        train_pairs=train_pairs,
        eval_qa=eval_qa,
        steps=1,
        batch_size=2,
        eval_interval=1,
        max_new_tokens=2,
        seed=1,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
    )
    assert trained is not None
    assert results["config"]["steps"] == 1
    assert results["config"]["n_train_pairs"] == 2
    assert results["config"]["n_eval"] == 2
    assert results["model"]["trainable_params"] > 0
    assert results["model"]["total_params"] > results["model"]["trainable_params"]
    assert 0.0 < results["model"]["trainable_fraction"] < 1.0
    for key in ("accuracy", "exact_match", "token_f1"):
        assert 0.0 <= results["base"][key] <= 1.0
        assert 0.0 <= results["lora"][key] <= 1.0
    assert results["lora"]["best_step"] in (0, 1)
    assert len(results["curve"]) == 2
    assert results["curve"][0]["step"] == 0
    assert results["curve"][1]["step"] == 1
    assert len(results["samples"]) == 2
    assert set(results["comparison"]) == {
        "accuracy_delta",
        "exact_match_delta",
        "token_f1_delta",
    }
    with pytest.raises(ValueError):
        finetune_qa_lora(
            train_pairs=train_pairs,
            eval_qa=eval_qa,
            steps=0,
            model=_tiny_model(),
            tokenizer=tokenizer,
            device="cpu",
        )
    with pytest.raises(ValueError):
        finetune_qa_lora(
            train_pairs=[],
            eval_qa=eval_qa,
            steps=1,
            model=_tiny_model(),
            tokenizer=tokenizer,
            device="cpu",
        )
    with pytest.raises(ValueError):
        finetune_qa_lora(
            train_pairs=train_pairs,
            eval_qa=[],
            steps=1,
            model=_tiny_model(),
            tokenizer=tokenizer,
            device="cpu",
        )


# --- full pipeline ---------------------------------------------------------


def test_run_rag_advanced_offline_schema(tmp_path, monkeypatch):
    monkeypatch.delenv(OFFLINE_ENV_VAR, raising=False)
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "reports" / "phase9_rag_advanced_results.json"
    results = run_rag_advanced(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs",
        top_k=2,
        num_questions=4,
        seed=1337,
        results_path=results_path,
        use_models=False,
        skip_finetune=True,
    )
    assert OFFLINE_ENV_VAR not in os.environ
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "pdf_corpus",
        "chunking",
        "qa_sets",
        "retrieval",
        "metadata_filter",
        "rag_vs_finetune",
    }
    assert isinstance(results["verdict"], str)
    assert "PDF corpus" in results["verdict"]
    config = results["config"]
    assert config["embedding_backend"] == "hashing_fallback"
    assert config["reranker_backend"] == "lexical_fallback"
    assert config["embedding_model"] == DEFAULT_EMBEDDING_MODEL
    assert config["reranker_model"] == DEFAULT_RERANKER_MODEL
    assert config["num_pdfs"] == 6
    assert config["top_k"] == 2
    assert config["seed"] == 1337
    summary = results["summary"]
    assert summary["pdf_count"] == 6
    assert summary["chunk_count"] == results["chunking"]["chunk_count"]
    assert summary["parse_fidelity"] > 0.95
    assert summary["phrase_best_method"] in METHODS
    assert summary["paraphrased_best_method"] in METHODS
    for key in (
        "phrase_best_recall_at_k",
        "phrase_best_mrr",
        "phrase_best_ndcg_at_k",
        "paraphrased_best_recall_at_k",
        "paraphrased_best_mrr",
        "paraphrased_best_ndcg_at_k",
        "phrase_mean_content_word_overlap",
        "paraphrased_mean_content_word_overlap",
        "metadata_filter_compliance",
        "metadata_filtered_recall_at_k",
    ):
        assert 0.0 <= summary[key] <= 1.0
    assert summary["closed_book_base_accuracy"] is None
    assert summary["closed_book_lora_accuracy"] is None
    assert summary["rag_extractive_accuracy"] is None
    assert results["rag_vs_finetune"] == {
        "skipped": True,
        "reason": "skip_finetune requested",
    }
    assert results["qa_sets"]["phrase"]["n"] == 4
    assert results["qa_sets"]["paraphrased"]["n"] == 4
    for name in ("phrase", "paraphrased"):
        retrieval = results["retrieval"][name]
        assert retrieval["n"] == 4
        assert retrieval["top_k"] == 2
        assert set(retrieval["methods"]) == set(METHODS)
        for method in METHODS:
            metrics = retrieval["methods"][method]
            for key in ("recall_at_k", "mrr", "ndcg_at_k"):
                assert 0.0 <= metrics[key] <= 1.0
            assert metrics["latency_ms"] >= 0.0
    metadata = results["metadata_filter"]
    assert metadata["filter_compliance"] == pytest.approx(1.0)
    assert metadata["negative_control_compliance"] == pytest.approx(1.0)
    assert metadata["list_filter_compliance"] == pytest.approx(1.0)
    assert metadata["negative_control_recall_at_k"] == pytest.approx(0.0)
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results


def test_run_rag_advanced_is_deterministic(tmp_path):
    val = _write_val(tmp_path / "val.txt", STORIES)
    first = run_rag_advanced(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs_a",
        top_k=2,
        num_questions=4,
        seed=1337,
        results_path=tmp_path / "a.json",
        use_models=False,
        skip_finetune=True,
    )
    second = run_rag_advanced(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs_b",
        top_k=2,
        num_questions=4,
        seed=1337,
        results_path=tmp_path / "b.json",
        use_models=False,
        skip_finetune=True,
    )
    assert first["summary"] == second["summary"]
    assert first["metadata_filter"] == second["metadata_filter"]
    assert first["qa_sets"] == second["qa_sets"]
    for name in ("phrase", "paraphrased"):
        for method in METHODS:
            for key in ("recall_at_k", "mrr", "ndcg_at_k"):
                assert first["retrieval"][name]["methods"][method][
                    key
                ] == pytest.approx(
                    second["retrieval"][name]["methods"][method][key]
                )


def test_run_rag_advanced_restores_offline_env(tmp_path, monkeypatch):
    monkeypatch.setenv(OFFLINE_ENV_VAR, "0")
    val = _write_val(tmp_path / "val.txt", STORIES[:3])
    run_rag_advanced(
        corpus_source=val,
        num_pdfs=3,
        pdf_dir=tmp_path / "pdfs",
        top_k=2,
        num_questions=2,
        seed=1337,
        results_path=tmp_path / "out.json",
        use_models=False,
        skip_finetune=True,
    )
    assert os.environ[OFFLINE_ENV_VAR] == "0"


def test_run_rag_advanced_records_blocked_finetune(tmp_path):
    val = _write_val(tmp_path / "val.txt", STORIES)
    results = run_rag_advanced(
        corpus_source=val,
        num_pdfs=6,
        pdf_dir=tmp_path / "pdfs",
        top_k=2,
        num_questions=4,
        seed=1337,
        checkpoint=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing.json",
        results_path=tmp_path / "out.json",
        use_models=False,
        skip_finetune=False,
    )
    comparison = results["rag_vs_finetune"]
    assert comparison["blocked"] is True
    assert "FileNotFoundError" in comparison["blocker"]
    assert results["summary"]["closed_book_base_accuracy"] is None


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.corpus_source == "data/cleaned/val.txt"
    assert args.num_pdfs == 20
    assert args.pdf_dir is None
    assert args.chunk_tokens == 90
    assert args.overlap_ratio == 0.2
    assert args.top_k == 3
    assert args.num_questions == 20
    assert args.seed == 1337
    assert args.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert args.reranker_model == DEFAULT_RERANKER_MODEL
    assert args.device == "auto"
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.lora_steps == 200
    assert args.lora_batch_size == 8
    assert args.lora_lr == 1e-3
    assert args.lora_r == 8
    assert args.lora_alpha == 16.0
    assert args.max_new_tokens == 12
    assert args.results == DEFAULT_RESULTS
    assert args.no_models is False
    assert args.skip_finetune is False


def test_main_no_models_writes_results(tmp_path, capsys):
    val = _write_val(tmp_path / "val.txt", STORIES)
    results_path = tmp_path / "out" / "rag_advanced.json"
    code = main(
        [
            "--corpus-source",
            str(val),
            "--num-pdfs",
            "6",
            "--pdf-dir",
            str(tmp_path / "pdfs"),
            "--top-k",
            "2",
            "--num-questions",
            "4",
            "--seed",
            "1337",
            "--results",
            str(results_path),
            "--no-models",
            "--skip-finetune",
        ]
    )
    assert code == 0
    assert results_path.exists()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["config"]["embedding_backend"] == "hashing_fallback"
    assert data["config"]["reranker_backend"] == "lexical_fallback"
    assert data["summary"]["pdf_count"] == 6
    output = capsys.readouterr().out
    assert "hashing_fallback" in output
    assert "lexical_fallback" in output
    assert "PDF corpus:" in output
    assert "verdict:" in output
    assert str(results_path) in output


def test_main_passes_cli_flags(monkeypatch, tmp_path, capsys):
    captured: dict = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "config": {
                "embedding_backend": "hashing_fallback",
                "embedding_model": "em",
                "reranker_backend": "lexical_fallback",
                "reranker_model": "rm",
                "top_k": 2,
            },
            "summary": {
                "pdf_count": 1,
                "chunk_count": 2,
                "parse_fidelity": 1.0,
            },
            "qa_sets": {"phrase": {"n": 1}, "paraphrased": {"n": 1}},
            "retrieval": {
                name: {
                    "methods": {
                        method: {
                            "recall_at_k": 0.0,
                            "mrr": 0.0,
                            "ndcg_at_k": 0.0,
                            "latency_ms": 0.0,
                        }
                        for method in METHODS
                    }
                }
                for name in ("phrase", "paraphrased")
            },
            "metadata_filter": {
                "filter_compliance": 0.0,
                "filtered_recall_at_k": 0.0,
                "negative_control_recall_at_k": 0.0,
            },
            "rag_vs_finetune": {
                "skipped": True,
                "reason": "skip_finetune requested",
            },
            "verdict": "test verdict",
        }

    monkeypatch.setattr("tiny_llm.rag_advanced.run_rag_advanced", fake_run)
    results_path = tmp_path / "r.json"
    code = main(
        [
            "--corpus-source",
            "x.txt",
            "--num-pdfs",
            "4",
            "--pdf-dir",
            "pdfs",
            "--chunk-tokens",
            "60",
            "--overlap-ratio",
            "0.25",
            "--top-k",
            "2",
            "--num-questions",
            "3",
            "--seed",
            "7",
            "--embedding-model",
            "em",
            "--reranker-model",
            "rm",
            "--device",
            "cpu",
            "--checkpoint",
            "ckpt.pt",
            "--tokenizer",
            "tok.json",
            "--lora-steps",
            "5",
            "--lora-batch-size",
            "2",
            "--lora-lr",
            "0.01",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--max-new-tokens",
            "6",
            "--results",
            str(results_path),
            "--no-models",
            "--skip-finetune",
        ]
    )
    assert code == 0
    assert captured == {
        "corpus_source": "x.txt",
        "num_pdfs": 4,
        "pdf_dir": "pdfs",
        "chunk_tokens": 60,
        "overlap_ratio": 0.25,
        "top_k": 2,
        "num_questions": 3,
        "seed": 7,
        "embedding_model": "em",
        "reranker_model": "rm",
        "device": "cpu",
        "checkpoint": "ckpt.pt",
        "tokenizer_path": "tok.json",
        "lora_steps": 5,
        "lora_batch_size": 2,
        "lora_lr": 0.01,
        "lora_r": 4,
        "lora_alpha": 8.0,
        "max_new_tokens": 6,
        "results_path": str(results_path),
        "use_models": False,
        "skip_finetune": True,
    }
    assert str(results_path) in capsys.readouterr().out
