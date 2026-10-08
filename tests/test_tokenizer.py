import json

import pytest

from tiny_llm.tokenizer import BPETokenizer

CORPUS = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs! "
    "How vexingly quick daft zebras jump?\n"
    "It's 2026, and we're testing tokenizer round-trips: 3.14159, 42, 1,000.\n"
) * 20

TEXT = (
    "Hello, world! It's 2026 — naïve café résumé?\n"
    "Numbers: 3.14159, 42, 1,000,000.\n"
    "Unicode: 日本語, Ελληνικά, emoji 🚀✨, tabs\tand  spaces.\n"
    "Contractions: don't, we're, I've, you'll, he'd, it's.\n"
    "Trailing spaces and newlines:   \n\n"
)


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(CORPUS, vocab_size=300)


def test_vocab_size_matches_request(tokenizer):
    assert tokenizer.vocab_size == 300
    assert tokenizer.special_to_id == {"<|endoftext|>": 256}


def test_round_trip_utf8_text(tokenizer):
    ids = tokenizer.encode(TEXT)
    assert tokenizer.decode(ids) == TEXT


def test_round_trip_with_byte_fallback():
    tok = BPETokenizer.train("aaaa bbbb cccc", vocab_size=260)
    text = "Completely unseen: 日本語 🚀 — don't!"
    assert tok.decode(tok.encode(text)) == text


def test_special_token_round_trip(tokenizer):
    ids = tokenizer.encode("hello<|endoftext|>world")
    assert ids == tokenizer.encode("hello") + [256] + tokenizer.encode("world")
    assert tokenizer.decode(ids) == "hello<|endoftext|>world"
    assert tokenizer.decode([256]) == "<|endoftext|>"


def test_custom_special_tokens_order():
    tok = BPETokenizer.train(
        CORPUS, vocab_size=300, special_tokens=["<pad>", "<|endoftext|>"]
    )
    assert tok.special_to_id == {"<pad>": 256, "<|endoftext|>": 257}
    assert tok.vocab_size == 300
    ids = tok.encode("<pad>hi<|endoftext|>")
    assert ids[0] == 256 and ids[-1] == 257
    assert tok.decode(ids) == "<pad>hi<|endoftext|>"


def test_allow_special_false(tokenizer):
    ids = tokenizer.encode("<|endoftext|>", allow_special=False)
    assert 256 not in ids
    assert tokenizer.decode(ids) == "<|endoftext|>"
    assert tokenizer.encode("<|endoftext|>", allow_special=True) == [256]


def test_save_load_round_trip(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"special_tokens", "merges"}
    assert payload["special_tokens"] == ["<|endoftext|>"]
    assert len(payload["merges"]) == 300 - 257

    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.special_to_id == tokenizer.special_to_id
    assert loaded.merges == tokenizer.merges
    assert loaded.encode(TEXT) == tokenizer.encode(TEXT)
    assert loaded.decode(loaded.encode(TEXT)) == TEXT


def test_compression_on_repeated_text():
    repeated = "the quick brown fox jumps over the lazy dog. " * 50
    tok = BPETokenizer.train(repeated, vocab_size=300)
    ids = tok.encode(repeated)
    assert len(ids) < len(repeated.encode("utf-8"))
    assert tok.decode(ids) == repeated


def test_empty_string(tokenizer):
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_default_constructor():
    tok = BPETokenizer()
    assert tok.vocab_size == 257
    assert tok.special_to_id == {"<|endoftext|>": 256}
    assert tok.decode(tok.encode("abc")) == "abc"


def test_training_is_deterministic():
    a = BPETokenizer.train(CORPUS, vocab_size=290)
    b = BPETokenizer.train(CORPUS, vocab_size=290)
    assert a.merges == b.merges


def test_stops_when_no_pairs_remain():
    tok = BPETokenizer.train("ab", vocab_size=1000)
    assert tok.vocab_size <= 1000
    assert tok.decode(tok.encode("ab")) == "ab"


def test_vocab_size_too_small():
    with pytest.raises(ValueError):
        BPETokenizer.train(CORPUS, vocab_size=256)
