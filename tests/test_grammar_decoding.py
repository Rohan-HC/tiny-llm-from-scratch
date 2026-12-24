"""Tests for the Phase 9 grammar-constrained decoding module."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiny_llm import grammar_decoding as gd
from tiny_llm.config import ModelConfig
from tiny_llm.grammar_decoding import (
    DEMO_REGEX,
    DEMO_SCHEMA,
    DFA,
    GrammarMasker,
    JSONSchemaGrammar,
    RegexGrammar,
    generate_with_grammar,
    nfa_to_dfa,
    run_grammar_benchmark,
    token_bytes,
    unconstrained_generate,
)
from tiny_llm.model import GPT
from tiny_llm.tokenizer import BPETokenizer


@pytest.fixture(scope="module")
def tiny_tokenizer():
    return BPETokenizer()


class _FakeModel:
    """Deterministic logits model for grammar tests."""

    def __init__(self, vocab_size: int = 257, block_size: int = 64) -> None:
        self.cfg = SimpleNamespace(block_size=block_size)
        self.vocab_size = int(vocab_size)

    def __call__(self, idx):
        batch, seq_len = idx.shape
        logits = (
            torch.arange(self.vocab_size, dtype=torch.float32)
            .view(1, 1, -1)
            .expand(batch, seq_len, -1)
            .clone()
            * 0.01
        )
        eos = self.vocab_size - 1
        logits[..., eos] = -100.0
        return logits, None


# --- regex grammar ---------------------------------------------------------


def test_regex_grammar_accepts_and_rejects():
    grammar = RegexGrammar(r"(yes|no|maybe)")
    assert grammar.accepts("yes")
    assert grammar.accepts("no")
    assert grammar.accepts("maybe")
    assert not grammar.accepts("yesno")
    assert not grammar.accepts("perhaps")
    assert not grammar.accepts("")

    assert RegexGrammar(r"[A-Z][a-z]+").accepts("Hello")
    assert not RegexGrammar(r"[A-Z][a-z]+").accepts("hello")
    assert RegexGrammar(r"a{2,3}").accepts("aa")
    assert RegexGrammar(r"a{2,3}").accepts("aaa")
    assert not RegexGrammar(r"a{2,3}").accepts("a")
    assert not RegexGrammar(r"a{2,3}").accepts("aaaa")
    assert RegexGrammar(r"\d+\.\d+").accepts("12.5")
    assert not RegexGrammar(r"\d+\.\d+").accepts("12.")
    assert RegexGrammar(r"(?:ab|cd)*").accepts("")
    assert RegexGrammar(r"(?:ab|cd)*").accepts("abcdab")
    assert not RegexGrammar(r"(?:ab|cd)*").accepts("abce")
    assert RegexGrammar(r"[^0-9]+").accepts("abc")
    assert not RegexGrammar(r"[^0-9]+").accepts("a1")
    assert RegexGrammar(r"\w+").accepts("abc_123")
    assert RegexGrammar(r"\s+").accepts(" \t\n")
    assert RegexGrammar(r"a?b+c*").accepts("abbbccc")
    assert RegexGrammar(r"^abc$").accepts("abc")


def test_regex_grammar_invalid_patterns():
    for pattern in ("", "(", "[abc", "a{3,1}", "a{", "\\"):
        with pytest.raises(ValueError):
            RegexGrammar(pattern)


def test_dfa_step_and_accepts():
    grammar = RegexGrammar(r"ab*c")
    dfa = grammar.dfa
    state = dfa.start
    state = dfa.step(state, ord("a"))
    assert state >= 0
    state = dfa.step(state, ord("b"))
    assert state >= 0
    state = dfa.step(state, ord("c"))
    assert state in dfa.accept
    assert dfa.step(dfa.start, ord("z")) == -1
    assert dfa.accepts(b"ac")
    assert not dfa.accepts(b"ab")


# --- JSON schema grammar ---------------------------------------------------


def test_json_schema_grammar_accepts_valid_and_rejects_invalid():
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=24)
    assert grammar.accepts('{"answer":"hi","confidence":0.5}')
    assert grammar.accepts('{"answer":"a","confidence":1}')
    assert grammar.accepts('{"answer":"a","confidence":0}')
    assert grammar.accepts('{"answer":"a","confidence":1.0000}')
    assert grammar.accepts('{"answer":"a","confidence":0.1234}')
    assert not grammar.accepts('{"answer":"","confidence":0.5}')
    assert not grammar.accepts('{"answer":"a"}')
    assert not grammar.accepts('{"confidence":0.5,"answer":"a"}')
    assert not grammar.accepts('{"answer":"a","confidence":2}')
    assert not grammar.accepts('{"answer":"a","confidence":1.5}')
    assert not grammar.accepts('{"answer":"a","confidence":0.12345}')
    assert not grammar.accepts('{"answer":"a","confidence":-0.5}')
    assert not grammar.accepts('{"answer":"' + "x" * 25 + '","confidence":0.5}')
    assert not grammar.accepts(
        '{"answer":"a","confidence":0.5,"extra":1}'
    )
    assert not grammar.accepts("not json")
    assert grammar.accepts('{"answer":"a\\"b","confidence":0.5}')


def test_json_schema_grammar_validate():
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=24)
    ok, errors = grammar.validate('{"answer":"hi","confidence":0.5}')
    assert ok is True
    assert errors == []
    ok, errors = grammar.validate("not json")
    assert ok is False
    assert errors
    ok, errors = grammar.validate('{"answer":"hi","confidence":2}')
    assert ok is False
    assert any("maximum" in error for error in errors)


def test_json_schema_grammar_arrays_optional_enum_and_types():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 5},
            "tags": {
                "type": "array",
                "items": {"type": "string", "maxLength": 4},
                "minItems": 1,
                "maxItems": 2,
            },
            "kind": {"enum": ["a", "b"]},
            "ok": {"type": "boolean"},
            "score": {"type": "integer", "minimum": 1, "maximum": 3},
            "note": {"type": "null"},
        },
        "required": ["name", "tags", "kind", "ok", "score", "note"],
        "additionalProperties": False,
    }
    grammar = JSONSchemaGrammar(schema, max_string_length=8)
    valid = (
        '{"name":"Ada","tags":["x","yy"],"kind":"a","ok":true,'
        '"score":2,"note":null}'
    )
    assert grammar.accepts(valid)
    assert grammar.accepts(
        '{"name":"Ada","tags":["x"],"kind":"b","ok":false,'
        '"score":3,"note":null}'
    )
    assert not grammar.accepts(
        '{"name":"Ada","tags":[],"kind":"a","ok":true,'
        '"score":2,"note":null}'
    )
    assert not grammar.accepts(
        '{"name":"Ada","tags":["x","y","z"],"kind":"a","ok":true,'
        '"score":2,"note":null}'
    )
    assert not grammar.accepts(
        '{"name":"Ada","tags":["x"],"kind":"c","ok":true,'
        '"score":2,"note":null}'
    )
    assert not grammar.accepts(
        '{"name":"Ada","tags":["x"],"kind":"a","ok":true,'
        '"score":4,"note":null}'
    )
    assert not grammar.accepts(
        '{"name":"Ada","tags":["x"],"kind":"a","ok":true,"score":2}'
    )

    optional_schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string", "maxLength": 2},
            "b": {"type": "string", "maxLength": 2},
        },
        "required": ["a"],
        "additionalProperties": False,
    }
    optional = JSONSchemaGrammar(optional_schema, max_string_length=4)
    assert optional.accepts('{"a":"x"}')
    assert optional.accepts('{"a":"x","b":"y"}')
    assert not optional.accepts('{"b":"y"}')
    assert not optional.accepts('{"a":"x","b":"y","c":"z"}')


def test_json_schema_grammar_escapes_and_empty_object():
    grammar = JSONSchemaGrammar(
        {"type": "object", "properties": {}, "additionalProperties": False}
    )
    assert grammar.accepts("{}")
    assert not grammar.accepts('{"a":1}')
    string_grammar = JSONSchemaGrammar(
        {"type": "string", "minLength": 0, "maxLength": 10}
    )
    assert string_grammar.accepts('"hello"')
    assert string_grammar.accepts('"a\\"b"')
    assert string_grammar.accepts('"a\\\\b"')
    assert string_grammar.accepts('"\\u0041"')
    assert not string_grammar.accepts('"unterminated')
    assert not string_grammar.accepts('"bad\nnewline"')


# --- tokenizer bytes and masker -------------------------------------------


def test_token_bytes_with_tiny_and_real_tokenizer(tiny_tokenizer):
    assert token_bytes(tiny_tokenizer, ord("A")) == b"A"
    assert token_bytes(tiny_tokenizer, 0) == b"\x00"
    assert token_bytes(tiny_tokenizer, 256) == b"<|endoftext|>"
    real_path = Path("data/phase2/tokenizer.json")
    if real_path.exists():
        real = BPETokenizer.load(real_path)
        for token_id in (0, 65, 123, 256, 300):
            data = token_bytes(real, token_id)
            assert isinstance(data, bytes)
            assert data
        assert token_bytes(real, 123) == b"{"


def test_grammar_masker_masks_disallowed_tokens(tiny_tokenizer):
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=4)
    masker = GrammarMasker(grammar.dfa, tiny_tokenizer)
    start = grammar.dfa.start
    allowed = masker.allowed_token_ids(start)
    assert ord("{") in allowed
    assert ord("}") not in allowed
    assert 256 not in allowed
    logits = torch.ones((1, tiny_tokenizer.vocab_size))
    masked = masker.mask_logits(logits, start)
    assert masked[0, ord("{")] == 1.0
    assert masked[0, ord("}")] == float("-inf")
    assert torch.isfinite(masked).sum().item() == len(allowed)

    state = masker.next_state(start, ord("{"))
    assert state >= 0
    assert masker.next_state(start, ord("}")) == -1
    allowed_next = masker.allowed_token_ids(state)
    assert ord('"') in allowed_next
    assert ord("{") not in allowed_next

    accept_state = None
    for state_index in grammar.dfa.accept:
        accept_state = state_index
        break
    assert accept_state is not None
    assert masker.is_accepting(accept_state)
    assert masker.allowed_token_ids(accept_state) == [256]
    assert masker.next_state(accept_state, 256) == accept_state
    assert masker.next_state(accept_state, ord("}")) == -1


def test_grammar_masker_regex(tiny_tokenizer):
    grammar = RegexGrammar(DEMO_REGEX)
    masker = GrammarMasker(grammar.dfa, tiny_tokenizer)
    allowed = masker.allowed_token_ids(grammar.dfa.start)
    assert ord("y") in allowed
    assert ord("n") in allowed
    assert ord("m") in allowed
    assert ord("x") not in allowed
    state = masker.next_state(grammar.dfa.start, ord("y"))
    assert state >= 0
    state = masker.next_state(state, ord("e"))
    assert state >= 0
    state = masker.next_state(state, ord("s"))
    assert masker.is_accepting(state)
    assert 256 in masker.allowed_token_ids(state)


# --- constrained generation ------------------------------------------------


def test_generate_with_grammar_fake_model_greedy(tiny_tokenizer):
    model = _FakeModel(vocab_size=tiny_tokenizer.vocab_size)
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=6)
    output = generate_with_grammar(
        model,
        tiny_tokenizer,
        "JSON:",
        grammar,
        max_new_tokens=80,
        temperature=0.0,
        seed=1337,
        device="cpu",
    )
    assert output.accepted is True
    assert output.steps > 0
    assert output.text.startswith("{")
    assert output.text.endswith("}")
    value = json.loads(output.text)
    assert set(value) == {"answer", "confidence"}
    assert isinstance(value["answer"], str)
    assert 0 <= value["confidence"] <= 1
    assert grammar.validate(output.text) == (True, [])


def test_generate_with_grammar_fake_model_sampling(tiny_tokenizer):
    model = _FakeModel(vocab_size=tiny_tokenizer.vocab_size)
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=6)
    output = generate_with_grammar(
        model,
        tiny_tokenizer,
        "JSON:",
        grammar,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        seed=7,
        device="cpu",
    )
    assert output.accepted is True
    assert grammar.validate(output.text)[0] is True


def test_generate_with_grammar_regex_and_unconstrained(tiny_tokenizer):
    model = _FakeModel(vocab_size=tiny_tokenizer.vocab_size)
    grammar = RegexGrammar(DEMO_REGEX)
    output = generate_with_grammar(
        model,
        tiny_tokenizer,
        "Answer:",
        grammar,
        max_new_tokens=16,
        temperature=0.0,
        seed=1337,
        device="cpu",
    )
    assert output.accepted is True
    assert re.fullmatch(DEMO_REGEX, output.text)
    assert output.text == "yes"

    unconstrained = unconstrained_generate(
        model,
        tiny_tokenizer,
        "JSON:",
        max_new_tokens=8,
        temperature=0.0,
        seed=1337,
        device="cpu",
    )
    assert unconstrained.steps == 8
    assert unconstrained.accepted is None
    with pytest.raises(json.JSONDecodeError):
        json.loads(unconstrained.text)


def test_generate_with_grammar_accepts_grammar_object(tiny_tokenizer):
    model = _FakeModel(vocab_size=tiny_tokenizer.vocab_size)
    grammar = RegexGrammar(r"a+b")
    output = generate_with_grammar(
        model,
        tiny_tokenizer,
        "x",
        grammar,
        max_new_tokens=10,
        temperature=0.0,
        seed=1,
        device="cpu",
    )
    assert output.accepted is True
    assert re.fullmatch(r"a+b", output.text)


# --- benchmark and CLI -----------------------------------------------------


def test_run_grammar_benchmark_blocked(tmp_path):
    results_path = tmp_path / "blocked.json"
    results = run_grammar_benchmark(
        checkpoint=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing.json",
        results_path=results_path,
    )
    assert results["blocked"] is True
    assert "missing asset" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["blocked"] is True


def test_cli_main_blocked(tmp_path, capsys):
    results_path = tmp_path / "cli_blocked.json"
    code = gd.main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--tokenizer",
            str(tmp_path / "missing.json"),
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    output = capsys.readouterr().out
    assert "blocked:" in output
    assert "Wrote" in output


def test_run_grammar_benchmark_tiny_pipeline(tmp_path):
    text = (
        '{"answer": "yes", "confidence": 0.5} '
        '{"answer": "no", "confidence": 0.25} '
        "Answer yes, no, or maybe. Answer: yes. "
        "Should we go outside? Reply yes, no, or maybe. "
        "Is this a good idea? Reply yes, no, or maybe. "
        "Will it rain today? Reply yes, no, or maybe. "
    ) * 10
    tokenizer = BPETokenizer.train(text, vocab_size=340)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    results_path = tmp_path / "grammar_results.json"
    results = run_grammar_benchmark(
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        num_generations=1,
        max_new_tokens=80,
        temperature=0.8,
        seed=1337,
        device="cpu",
        results_path=results_path,
    )
    assert results_path.exists()
    assert not results.get("blocked")
    summary = results["summary"]
    assert summary["num_generations"] == 1
    assert summary["constrained_valid_json_rate"] == 1.0
    assert summary["constrained_schema_valid_rate"] == 1.0
    assert summary["regex_match_rate"] == 1.0
    assert summary["per_token_overhead_ratio"] > 0.0
    assert summary["mask_time_per_step_ms"] >= 0.0
    assert len(results["constrained_generations"]) == 1
    assert len(results["unconstrained_generations"]) == 1
    assert len(results["regex_generations"]) == 1
    for record in results["constrained_generations"]:
        assert record["valid_json"] is True
        assert record["schema_valid"] is True
        assert record["accepted"] is True
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"] == summary


def test_build_parser_defaults():
    args = gd.build_parser().parse_args([])
    assert args.results == gd.DEFAULT_RESULTS
    assert args.num_generations == 8
    assert args.seed == 1337
    assert args.device == "cpu"
