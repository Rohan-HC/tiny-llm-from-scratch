"""Tests for the Phase 9 context engineering module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_llm import context_engineering as ce
from tiny_llm.context_engineering import (
    STRATEGY_CONFIGS,
    CompactionResult,
    ContextConfig,
    ContextEngine,
    DynamicRetriever,
    ExtractiveSummarizer,
    LLMSummarizer,
    compact_messages,
    compress_document,
    count_messages_tokens,
    count_tokens,
    extractive_answer,
    extractive_summary,
    needs_retrieval,
    run_context_evaluation,
    split_sentences,
    summarize_turns,
    token_f1,
    trim_messages,
    truncate_text,
)
from tiny_llm.rag import Document, DocumentStore, SearchResult
from tiny_llm.rag import build_corpus as rag_build_corpus
from tiny_llm.tokenizer import BPETokenizer


class _CharTokenizer:
    """Deterministic character-level tokenizer for budget tests."""

    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in str(text)]


class _FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = list(results)
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        self.queries.append((query, k))
        return self.results[:k]


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are StoryDesk."},
        {"role": "user", "content": "Hello there, how are you today?"},
        {"role": "assistant", "content": "I am fine and ready to help."},
        {"role": "user", "content": "Tell me about the dog in the park."},
        {"role": "assistant", "content": "The dog ran in the park with Tom."},
        {"role": "user", "content": "What did the squirrel hide?"},
        {"role": "assistant", "content": "The squirrel hid nuts under a tree."},
    ]


# --- token counting and truncation ----------------------------------------


def test_count_tokens_word_fallback_and_tokenizer():
    assert count_tokens("") == 0
    assert count_tokens("one two three") == 3
    assert count_tokens("abcd", _CharTokenizer()) == 4
    assert count_tokens("one two", _CharTokenizer()) == 7


def test_count_messages_tokens_includes_overhead():
    messages = [
        {"role": "user", "content": "abcd"},
        {"role": "assistant", "content": "ef"},
    ]
    assert count_messages_tokens(messages, _CharTokenizer()) == (4 + 2) + (2 + 2)
    assert count_messages_tokens([], _CharTokenizer()) == 0


def test_truncate_text_respects_budget():
    assert truncate_text("hello world", 0) == ""
    assert truncate_text("hello world", 5) == "hello world"
    assert truncate_text("one two three four", 2) == "one two"
    assert truncate_text("abcdef", 3, _CharTokenizer()) == "abc"
    assert truncate_text("abc def", 4, _CharTokenizer()) == "abc"


def test_split_sentences_normalizes_whitespace():
    sentences = split_sentences("Hello   world.  How are you? Fine!")
    assert sentences == ["Hello world.", "How are you?", "Fine!"]
    assert split_sentences("") == []


# --- summarization ---------------------------------------------------------


def test_extractive_summary_selects_query_sentences():
    messages = [
        {"role": "user", "content": "The cat sat on the mat. It was sunny."},
        {
            "role": "assistant",
            "content": "A dog chased a ball in the park. The bird sang.",
        },
    ]
    summary = extractive_summary(messages, max_words=12, query="dog park")
    assert "dog chased a ball" in summary
    assert len(summary.split()) <= 12


def test_extractive_summary_handles_empty_and_short():
    assert extractive_summary([], max_words=10) == ""
    assert extractive_summary("Short text.", max_words=10) == "Short text."
    assert extractive_summary("one two three", max_words=0) == ""
    long_text = " ".join(f"word{i}" for i in range(20))
    summary = extractive_summary(long_text, max_words=5)
    assert len(summary.split()) <= 5


def test_summarize_turns_alias():
    messages = [{"role": "user", "content": "The dog ran in the park."}]
    assert summarize_turns(messages, max_words=10) == extractive_summary(
        messages, max_words=10
    )


def test_extractive_summarizer_class():
    summarizer = ExtractiveSummarizer(max_words=8)
    messages = [
        {"role": "user", "content": "We discussed the red bicycle."},
        {"role": "assistant", "content": "Yes, the bicycle is red."},
    ]
    summary = summarizer.summarize(messages)
    assert summary
    assert len(summary.split()) <= 8
    assert summarizer.summarize(messages, max_words=3)
    assert len(summarizer.summarize(messages, max_words=3).split()) <= 3


def test_llm_summarizer_uses_generator_and_falls_back():
    calls: list[str] = []

    def generator(prompt: str) -> str:
        calls.append(prompt)
        return "The user asked about a dog."

    summarizer = LLMSummarizer(generator, max_words=10)
    messages = [{"role": "user", "content": "Where did the dog run?"}]
    assert summarizer.summarize(messages) == "The user asked about a dog."
    assert calls and "Conversation:" in calls[0]

    def broken(prompt: str) -> str:
        raise RuntimeError("boom")

    fallback = LLMSummarizer(broken, max_words=10)
    summary = fallback.summarize(messages)
    assert "dog" in summary

    class _Result:
        text = "Object summary."

    class _GeneratorObject:
        def generate(self, prompt: str):
            return _Result()

    assert (
        LLMSummarizer(_GeneratorObject()).summarize(messages)
        == "Object summary."
    )


# --- trimming --------------------------------------------------------------


def test_trim_messages_keeps_system_and_latest():
    messages = _messages()
    trimmed = trim_messages(messages, max_tokens=80, tokenizer=_CharTokenizer())
    assert trimmed[0]["role"] == "system"
    assert trimmed[-1]["content"] == "The squirrel hid nuts under a tree."
    assert len(trimmed) < len(messages)
    assert count_messages_tokens(trimmed, _CharTokenizer()) <= 80


def test_trim_messages_zero_budget_and_no_system():
    assert trim_messages(_messages(), 0) == []
    trimmed = trim_messages(
        _messages(),
        max_tokens=60,
        tokenizer=_CharTokenizer(),
        keep_system=False,
    )
    assert all(message["role"] != "system" for message in trimmed)
    assert trimmed[-1]["content"] == "The squirrel hid nuts under a tree."


def test_trim_messages_truncates_last_message_when_needed():
    messages = [{"role": "user", "content": "a" * 100}]
    trimmed = trim_messages(messages, max_tokens=10, tokenizer=_CharTokenizer())
    assert len(trimmed) == 1
    assert count_messages_tokens(trimmed, _CharTokenizer()) <= 10


# --- compaction ------------------------------------------------------------


def test_compact_messages_summarizes_older_and_keeps_recent():
    messages = _messages()
    result = compact_messages(
        messages,
        max_tokens=90,
        tokenizer=_CharTokenizer(),
        keep_recent=2,
    )
    assert isinstance(result, CompactionResult)
    assert result.compacted is True
    assert result.tokens_before > result.tokens_after
    assert result.tokens_after <= 90
    assert result.summary
    assert result.dropped_messages > 0
    assert result.messages[0]["role"] == "system"
    assert result.messages[-1]["content"] == "The squirrel hid nuts under a tree."
    payload = result.to_dict()
    assert set(payload) == {
        "messages",
        "summary",
        "tokens_before",
        "tokens_after",
        "compacted",
        "dropped_messages",
    }


def test_compact_messages_noop_when_under_budget():
    messages = _messages()
    result = compact_messages(
        messages, max_tokens=10_000, tokenizer=_CharTokenizer()
    )
    assert result.compacted is False
    assert result.summary == ""
    assert result.messages == messages
    assert result.tokens_before == result.tokens_after


def test_compact_messages_zero_budget_and_custom_summarizer():
    assert compact_messages(_messages(), 0).messages == []

    class _FixedSummarizer:
        def summarize(self, messages, query=None, max_words=None):
            return "fixed summary"

    result = compact_messages(
        _messages(),
        max_tokens=120,
        tokenizer=_CharTokenizer(),
        summarizer=_FixedSummarizer(),
        keep_recent=1,
    )
    assert "fixed summary" in result.messages[1]["content"]
    assert result.tokens_after <= 120


def test_compact_messages_truncates_summary_when_budget_tight():
    messages = [
        {"role": "user", "content": "word " * 100},
        {"role": "assistant", "content": "reply " * 100},
    ]
    result = compact_messages(
        messages,
        max_tokens=40,
        tokenizer=_CharTokenizer(),
        keep_recent=1,
    )
    assert result.tokens_after <= 40


# --- document compression and dynamic retrieval ---------------------------


def test_compress_document_preserves_relevant_sentence():
    text = (
        "The sun was bright. A boy named Tim walked to the park. "
        "He found a shiny red ball under the bench. "
        "Later he went home for dinner."
    )
    compressed = compress_document(
        text, "What did Tim find under the bench?", max_tokens=15
    )
    assert "shiny red ball" in compressed
    assert len(compressed) < len(text)
    assert compress_document(text, "query", 0) == ""
    assert compress_document("short", "query", 100) == "short"


def test_needs_retrieval_heuristics():
    assert needs_retrieval("Where did the dog run?") is True
    assert needs_retrieval("Which story mentions a red ball?") is True
    assert needs_retrieval("hello") is False
    assert needs_retrieval("thanks") is False
    assert needs_retrieval("what did we just discuss?") is False
    assert needs_retrieval("calculate 2 + 2") is False
    assert needs_retrieval("") is False
    assert needs_retrieval("ok") is False


def test_dynamic_retriever_skips_and_retrieves():
    results = [
        SearchResult(
            doc_id="story_001",
            score=5.0,
            text=(
                "The sun was bright. A boy named Tim walked to the park. "
                "He found a shiny red ball under the bench."
            ),
        ),
        SearchResult(
            doc_id="story_002",
            score=4.0,
            text="A cat sat on the mat. The cat slept all day.",
        ),
    ]
    retriever = _FakeRetriever(results)
    dynamic = DynamicRetriever(
        retriever, tokenizer=_CharTokenizer(), top_k=2, max_doc_tokens=40
    )
    skipped = dynamic.retrieve("hello", budget_tokens=100)
    assert skipped["skipped"] is True
    assert skipped["reason"] == "no_retrieval_needed"
    assert skipped["documents"] == []
    assert retriever.queries == []

    retrieved = dynamic.retrieve(
        "What did Tim find under the bench?", budget_tokens=100
    )
    assert retrieved["skipped"] is False
    assert retrieved["documents"]
    assert retrieved["tokens"] <= 100
    assert retrieved["documents"][0].doc_id == "story_001"
    assert "red ball" in retrieved["documents"][0].text
    assert retriever.queries[-1][0] == "What did Tim find under the bench?"

    forced = dynamic.retrieve("hello", budget_tokens=100, force=True)
    assert forced["skipped"] is False
    assert forced["documents"]

    zero = dynamic.retrieve("dog", budget_tokens=0)
    assert zero["skipped"] is True
    assert zero["reason"] == "zero_budget"


def test_dynamic_retriever_without_compression():
    results = [
        SearchResult(doc_id="d1", score=1.0, text="one two three four five")
    ]
    dynamic = DynamicRetriever(
        _FakeRetriever(results),
        tokenizer=_CharTokenizer(),
        top_k=1,
        max_doc_tokens=10,
        compress=False,
    )
    retrieved = dynamic.retrieve("Where is the dog?", budget_tokens=10)
    assert retrieved["documents"][0].text == "one two"
    assert retrieved["tokens"] <= 10


# --- answers and metrics ---------------------------------------------------


def test_extractive_answer_and_token_f1():
    contexts = [
        "The sun was bright. A boy named Tim found a shiny red ball.",
        "A cat slept on the mat.",
    ]
    answer = extractive_answer("What did Tim find?", contexts)
    assert "shiny red ball" in answer
    assert extractive_answer("question", []) == ""
    assert token_f1("the dog ran", "the dog ran") == pytest.approx(1.0)
    assert token_f1("cat", "dog") == 0.0
    assert token_f1("", "dog") == 0.0
    assert 0.0 < token_f1("the dog ran fast", "the dog ran") < 1.0


# --- context engine --------------------------------------------------------


def _engine_fixture():
    results = [
        SearchResult(
            doc_id="story_001",
            score=5.0,
            text=(
                "The sun was bright. A boy named Tim walked to the park. "
                "He found a shiny red ball under the bench. Later he went home."
            ),
        ),
        SearchResult(
            doc_id="story_002",
            score=4.0,
            text="A cat sat on the mat. The cat slept all day in the sun.",
        ),
    ]
    retriever = _FakeRetriever(results)
    return retriever, ContextEngine(retriever, tokenizer=_CharTokenizer())


def test_context_engine_strategies():
    retriever, engine = _engine_fixture()
    query = "What did Tim find under the bench?"
    for name, config in STRATEGY_CONFIGS.items():
        context = engine.build_context(query, _messages(), config)
        assert context["strategy"] == name
        assert query in context["prompt"]
        assert context["tokens"] > 0
        assert context["documents"]
        assert context["doc_ids"] == ["story_001", "story_002"]
        assert context["history_tokens"] > 0
        if name == "trimming_only":
            assert context["summary"] == ""
        else:
            assert context["summary"]
    dynamic = engine.build_context(
        "hello", _messages(), STRATEGY_CONFIGS["dynamic_retrieval"]
    )
    assert dynamic["skipped_retrieval"] is True
    assert dynamic["documents"] == []
    assert dynamic["doc_tokens"] == 0
    trimming = engine.build_context(
        "hello", _messages(), STRATEGY_CONFIGS["trimming_only"]
    )
    assert trimming["skipped_retrieval"] is False
    assert trimming["documents"]


def test_context_engine_default_config_and_custom_summarizer():
    retriever, engine = _engine_fixture()

    class _FixedSummarizer:
        def summarize(self, messages, query=None, max_words=None):
            return "custom summary"

    engine.summarizer = _FixedSummarizer()
    context = engine.build_context("What did Tim find?", _messages())
    assert context["strategy"] == "dynamic_retrieval"
    assert context["summary"] == "custom summary"
    assert "custom summary" in context["prompt"]


# --- evaluation and CLI ----------------------------------------------------


def test_run_context_evaluation_temp_corpus(tmp_path, monkeypatch):
    stories = [
        "Tom and Mia are friends. They like to play with toys. One day, "
        "they find a new object in the park. A big dog comes by. He thinks "
        "it is a ball.",
        "Once upon a time, there was a weak little bird named Tweet. "
        "Tweet lived in a big tree in a park.",
        "One day, a little boy named Tim and his dog, Spot, went to the "
        "wood to play. They liked to play hide and seek.",
        "A squirrel named Sam hid nuts in the forest. He hid its nuts "
        "under a big tree.",
        "A little cat sat on the mat and dreamed of catching a fish in "
        "the river.",
    ]
    text = "<|endoftext|>".join(stories)
    val_path = tmp_path / "val.txt"
    val_path.write_text(text, encoding="utf-8")
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    corpus_dir = tmp_path / "corpus"
    monkeypatch.setattr(
        ce,
        "build_corpus",
        lambda corpus_dir=corpus_dir: rag_build_corpus(
            path=val_path, corpus_dir=corpus_dir
        ),
    )
    results_path = tmp_path / "context_results.json"
    results = run_context_evaluation(
        corpus_dir=corpus_dir,
        tokenizer_path=tokenizer_path,
        num_questions=4,
        seed=1337,
        results_path=results_path,
    )
    assert results_path.exists()
    assert set(results) >= {
        "verdict",
        "summary",
        "config",
        "qa_set",
        "strategies",
        "mixed",
        "examples",
    }
    assert results["verdict"]
    summary = results["summary"]
    assert summary["num_questions"] == 4
    assert summary["trimming_only_mean_tokens"] > 0
    assert summary["dynamic_token_savings"] > 0
    assert summary["compaction_token_savings"] > 0
    assert 0.0 <= summary["dynamic_mean_f1"] <= 1.0
    assert summary["dynamic_mixed_skip_rate"] > 0
    for name in ("trimming_only", "compaction", "dynamic_retrieval"):
        strategy = results["strategies"][name]
        assert strategy["num_queries"] == 4
        assert len(strategy["records"]) == 4
        assert strategy["mean_tokens"] > 0
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"] == summary


def test_cli_main_writes_results(tmp_path, monkeypatch, capsys):
    results_path = tmp_path / "cli_results.json"

    def fake_run(**kwargs):
        payload = {
            "verdict": "fake verdict",
            "summary": {
                "trimming_only_mean_tokens": 100.0,
                "trimming_only_mean_f1": 0.5,
                "compaction_mean_tokens": 70.0,
                "compaction_token_savings": 0.3,
                "compaction_mean_f1": 0.5,
                "dynamic_mean_tokens": 50.0,
                "dynamic_token_savings": 0.5,
                "dynamic_mean_f1": 1.0,
                "dynamic_mixed_skip_rate": 0.25,
            },
        }
        Path(kwargs["results_path"]).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return payload

    monkeypatch.setattr(ce, "run_context_evaluation", fake_run)
    code = ce.main(["--results", str(results_path), "--num-questions", "2"])
    assert code == 0
    assert results_path.exists()
    output = capsys.readouterr().out
    assert "fake verdict" in output
    assert "Wrote" in output


def test_build_parser_defaults():
    args = ce.build_parser().parse_args([])
    assert args.results == ce.DEFAULT_RESULTS
    assert args.num_questions == 12
    assert args.seed == 1337
