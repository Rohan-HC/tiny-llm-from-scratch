"""Byte-level BPE tokenizer implemented from scratch.

Token ids 0-255 are the raw byte values, so any valid UTF-8 string can be
encoded without an unknown token. Special tokens take the next ids in the
order given, and learned BPE merges receive ids after those.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>"]

# GPT-2-style pre-tokenization: contractions, optional-space words, numbers,
# punctuation, and whitespace runs. Python's ``re`` lacks ``\p{L}``/``\p{N}``,
# so letters are ``[^\W\d_]`` and digits are ``\d``; ``_`` is added to the
# punctuation class because it is a word character but not a letter or digit.
_PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    """Byte-level byte-pair-encoding tokenizer."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | list[list[int]] | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        if special_tokens is None:
            special_tokens = list(DEFAULT_SPECIAL_TOKENS)
        special_tokens = list(special_tokens)
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special_tokens must be unique")
        if any(not isinstance(tok, str) or not tok for tok in special_tokens):
            raise ValueError("special_tokens must be non-empty strings")

        self.special_tokens = special_tokens
        self.special_to_id: dict[str, int] = {
            tok: 256 + i for i, tok in enumerate(special_tokens)
        }
        self._id_to_special: dict[int, str] = {
            token_id: tok for tok, token_id in self.special_to_id.items()
        }

        self.merges: list[tuple[int, int]] = []
        for pair in merges or []:
            if len(pair) != 2:
                raise ValueError(f"Each merge must be a pair, got {pair!r}")
            self.merges.append((int(pair[0]), int(pair[1])))
        if len(set(self.merges)) != len(self.merges):
            raise ValueError("merges must not contain duplicates")

        base = 256 + len(self.special_tokens)
        self._ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._merge_to_id: dict[tuple[int, int], int] = {
            pair: base + rank for rank, pair in enumerate(self.merges)
        }

        self._id_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for tok, token_id in self.special_to_id.items():
            self._id_bytes[token_id] = tok.encode("utf-8")
        for rank, (a, b) in enumerate(self.merges):
            if a not in self._id_bytes or b not in self._id_bytes:
                raise ValueError(
                    f"Merge {rank} ({a}, {b}) references an unknown or "
                    "not-yet-created token id"
                )
            self._id_bytes[base + rank] = self._id_bytes[a] + self._id_bytes[b]

        self._special_re: re.Pattern[str] | None = None
        if self.special_tokens:
            alternation = "|".join(
                re.escape(tok)
                for tok in sorted(self.special_tokens, key=len, reverse=True)
            )
            self._special_re = re.compile(f"({alternation})")

        self._piece_cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.special_tokens) + len(self.merges)

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
    ) -> "BPETokenizer":
        """Learn BPE merges from ``text`` until ``vocab_size`` is reached."""
        if special_tokens is None:
            special_tokens = list(DEFAULT_SPECIAL_TOKENS)
        special_tokens = list(special_tokens)
        base = 256 + len(special_tokens)
        if vocab_size < base:
            raise ValueError(
                f"vocab_size must be at least {base} "
                f"(256 byte ids + {len(special_tokens)} special tokens), "
                f"got {vocab_size}"
            )
        num_merges = vocab_size - base

        piece_counts = Counter(_PRETOKEN_RE.findall(text))
        words: list[list[int]] = []
        freqs: list[int] = []
        for piece, count in piece_counts.items():
            ids = list(piece.encode("utf-8"))
            if len(ids) >= 2:
                words.append(ids)
                freqs.append(count)

        pair_counts: dict[tuple[int, int], int] = {}
        pair_words: dict[tuple[int, int], set[int]] = {}
        for wi, (ids, freq) in enumerate(zip(words, freqs)):
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                pair_words.setdefault(pair, set()).add(wi)

        merges: list[tuple[int, int]] = []
        for _ in range(num_merges):
            if not pair_counts:
                break
            best_pair, _ = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )
            new_id = base + len(merges)
            merges.append(best_pair)
            a, b = best_pair
            affected = pair_words.pop(best_pair, set())
            for wi in affected:
                ids = words[wi]
                freq = freqs[wi]
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    remaining = pair_counts[pair] - freq
                    if remaining:
                        pair_counts[pair] = remaining
                    else:
                        del pair_counts[pair]
                    members = pair_words.get(pair)
                    if members is not None:
                        members.discard(wi)
                        if not members:
                            del pair_words[pair]

                merged: list[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                words[wi] = merged

                for i in range(len(merged) - 1):
                    pair = (merged[i], merged[i + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq
                    pair_words.setdefault(pair, set()).add(wi)

        return cls(merges=merges, special_tokens=special_tokens)

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode ``text`` into token ids.

        With ``allow_special=True`` (default), occurrences of special-token
        strings are emitted as their special ids. With ``allow_special=False``
        they are treated as ordinary text.
        """
        if not text:
            return []
        ids: list[int] = []
        if allow_special and self._special_re is not None:
            parts = self._special_re.split(text)
        else:
            parts = [text]
        for part in parts:
            if not part:
                continue
            special_id = self.special_to_id.get(part) if allow_special else None
            if special_id is not None:
                ids.append(special_id)
            else:
                for piece in _PRETOKEN_RE.findall(part):
                    ids.extend(self._encode_piece(piece))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back into text."""
        pieces: list[str] = []
        buf = bytearray()
        for token_id in ids:
            token_id = int(token_id)
            special = self._id_to_special.get(token_id)
            if special is not None:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                pieces.append(special)
                continue
            token_bytes = self._id_bytes.get(token_id)
            if token_bytes is None:
                raise ValueError(f"Unknown token id: {token_id}")
            buf.extend(token_bytes)
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b] for a, b in self.merges],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer file must contain a JSON object")
        merges = payload.get("merges", [])
        if not isinstance(merges, list):
            raise ValueError("'merges' must be a list of [a, b] pairs")
        special_tokens = payload.get("special_tokens")
        if special_tokens is not None and not isinstance(special_tokens, list):
            raise ValueError("'special_tokens' must be a list of strings")
        return cls(merges=merges, special_tokens=special_tokens)

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached

        ids = list(piece.encode("utf-8"))
        if self._ranks and len(ids) >= 2:
            while len(ids) >= 2:
                best_pair: tuple[int, int] | None = None
                best_rank: int | None = None
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = self._ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                a, b = best_pair
                new_id = self._merge_to_id[best_pair]
                merged: list[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                ids = merged

        self._piece_cache[piece] = ids
        return ids

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, special_tokens={self.special_tokens!r})"
        )
