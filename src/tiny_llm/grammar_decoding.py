"""Phase 9 grammar-constrained decoding for the tiny-llm byte-level tokenizer.

The tiny tokenizer maps every token id to a byte string (ids 0-255 are raw
bytes, special tokens follow, and BPE merges are byte concatenations). This
module builds byte-level DFAs for a small JSON-schema subset and for a
regular-expression subset, then masks logits at every decoding step so only
tokens that keep the output on a path to an accepting state can be sampled.

* :class:`RegexGrammar` -- compile a regex subset to a byte DFA.
* :class:`JSONSchemaGrammar` -- compile a JSON schema subset (objects with
  canonical key order, strings, numbers, integers, booleans, null, arrays,
  enums, required/optional properties) to a byte DFA.
* :class:`GrammarMasker` -- precompute token transitions and mask logits.
* :func:`generate_with_grammar` -- constrained autoregressive generation.
* :func:`unconstrained_generate` -- identical loop without masking, used to
  measure decoding overhead.

The CLI verifies 100% valid JSON and regex matches over N generations with
the real 940k checkpoint and writes ``reports/phase9_grammar_results.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .generate import load_model
from .model import sample_next_token
from .tokenizer import BPETokenizer

DEFAULT_RESULTS = "reports/phase9_grammar_results.json"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"

ALL_BYTES = (1 << 256) - 1
_HEX_BITS = sum(1 << b for b in b"0123456789abcdefABCDEF")
_DIGIT_BITS = sum(1 << b for b in b"0123456789")
_PRINTABLE_STRING_BITS = sum(
    1 << b for b in range(0x20, 0x7F) if b not in (0x22, 0x5C)
)


def _bits_for(chars: bytes) -> int:
    bits = 0
    for byte in chars:
        bits |= 1 << byte
    return bits


def _range_bits(low: int, high: int) -> int:
    bits = 0
    for byte in range(low, high + 1):
        bits |= 1 << byte
    return bits


class _NFA:
    """Thompson NFA over bytes with bitset-labelled transitions."""

    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.trans: list[list[tuple[int, int]]] = []
        self.start = 0
        self.accept = 0

    def new_state(self) -> int:
        self.eps.append([])
        self.trans.append([])
        return len(self.eps) - 1

    def add_eps(self, source: int, target: int) -> None:
        self.eps[source].append(target)

    def add_trans(self, source: int, bits: int, target: int) -> None:
        if bits:
            self.trans[source].append((bits, target))


class _Node:
    def build(self, nfa: _NFA) -> tuple[int, int]:
        raise NotImplementedError


class _Empty(_Node):
    def build(self, nfa: _NFA) -> tuple[int, int]:
        state = nfa.new_state()
        return state, state


class _Literal(_Node):
    def __init__(self, data: bytes) -> None:
        self.data = bytes(data)

    def build(self, nfa: _NFA) -> tuple[int, int]:
        start = nfa.new_state()
        current = start
        for byte in self.data:
            target = nfa.new_state()
            nfa.add_trans(current, 1 << byte, target)
            current = target
        return start, current


class _CharSet(_Node):
    def __init__(self, bits: int) -> None:
        self.bits = int(bits)

    def build(self, nfa: _NFA) -> tuple[int, int]:
        start = nfa.new_state()
        accept = nfa.new_state()
        nfa.add_trans(start, self.bits, accept)
        return start, accept


class _Concat(_Node):
    def __init__(self, parts: list[_Node]) -> None:
        self.parts = list(parts)

    def build(self, nfa: _NFA) -> tuple[int, int]:
        if not self.parts:
            return _Empty().build(nfa)
        start, accept = self.parts[0].build(nfa)
        for part in self.parts[1:]:
            next_start, next_accept = part.build(nfa)
            nfa.add_eps(accept, next_start)
            accept = next_accept
        return start, accept


class _Alt(_Node):
    def __init__(self, options: list[_Node]) -> None:
        self.options = list(options)

    def build(self, nfa: _NFA) -> tuple[int, int]:
        if not self.options:
            return _Empty().build(nfa)
        if len(self.options) == 1:
            return self.options[0].build(nfa)
        start = nfa.new_state()
        accept = nfa.new_state()
        for option in self.options:
            option_start, option_accept = option.build(nfa)
            nfa.add_eps(start, option_start)
            nfa.add_eps(option_accept, accept)
        return start, accept


class _Repeat(_Node):
    def __init__(
        self, node: _Node, min_count: int, max_count: int | None
    ) -> None:
        self.node = node
        self.min_count = max(0, int(min_count))
        self.max_count = None if max_count is None else int(max_count)

    def build(self, nfa: _NFA) -> tuple[int, int]:
        start = nfa.new_state()
        current = start
        for _ in range(self.min_count):
            part_start, part_accept = self.node.build(nfa)
            nfa.add_eps(current, part_start)
            current = part_accept
        if self.max_count is None:
            loop_start, loop_accept = self.node.build(nfa)
            end = nfa.new_state()
            nfa.add_eps(current, loop_start)
            nfa.add_eps(current, end)
            nfa.add_eps(loop_accept, loop_start)
            nfa.add_eps(loop_accept, end)
            return start, end
        optional = max(0, self.max_count - self.min_count)
        end = nfa.new_state()
        nfa.add_eps(current, end)
        for _ in range(optional):
            part_start, part_accept = self.node.build(nfa)
            nfa.add_eps(current, part_start)
            nfa.add_eps(part_accept, end)
            current = part_accept
        return start, end


class DFA:
    """Deterministic finite automaton over bytes 0..255."""

    def __init__(
        self,
        transitions: list[list[int]],
        accept: set[int],
        start: int = 0,
    ) -> None:
        self.transitions = transitions
        self.accept = set(int(state) for state in accept)
        self.start = int(start)
        self.num_states = len(transitions)
        self.live = self._compute_live()

    def _compute_live(self) -> list[bool]:
        reverse: list[list[int]] = [[] for _ in range(self.num_states)]
        for state, row in enumerate(self.transitions):
            for target in set(row):
                if target >= 0:
                    reverse[target].append(state)
        live = [False] * self.num_states
        stack = list(self.accept)
        for state in stack:
            live[state] = True
        while stack:
            state = stack.pop()
            for previous in reverse[state]:
                if not live[previous]:
                    live[previous] = True
                    stack.append(previous)
        return live

    def step(self, state: int, byte: int) -> int:
        if state < 0 or state >= self.num_states:
            return -1
        return self.transitions[state][byte]

    def accepts(self, data: bytes) -> bool:
        state = self.start
        for byte in data:
            state = self.transitions[state][byte]
            if state < 0:
                return False
        return state in self.accept


def nfa_to_dfa(nfa: _NFA) -> DFA:
    """Convert a Thompson NFA to a DFA via subset construction."""
    closure_cache: dict[frozenset[int], frozenset[int]] = {}

    def eps_closure(states: frozenset[int]) -> frozenset[int]:
        cached = closure_cache.get(states)
        if cached is not None:
            return cached
        seen = set(states)
        stack = list(states)
        while stack:
            state = stack.pop()
            for target in nfa.eps[state]:
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        result = frozenset(seen)
        closure_cache[states] = result
        return result

    start_set = eps_closure(frozenset({nfa.start}))
    state_map: dict[frozenset[int], int] = {start_set: 0}
    order: list[frozenset[int]] = [start_set]
    transitions: list[list[int]] = []
    accept: set[int] = set()
    index = 0
    while index < len(order):
        current = order[index]
        if nfa.accept in current:
            accept.add(index)
        targets_by_byte: list[set[int]] = [set() for _ in range(256)]
        for state in current:
            for bits, target in nfa.trans[state]:
                remaining = bits
                while remaining:
                    lowest = remaining & -remaining
                    byte = lowest.bit_length() - 1
                    targets_by_byte[byte].add(target)
                    remaining ^= lowest
        row = [-1] * 256
        for byte in range(256):
            if not targets_by_byte[byte]:
                continue
            target_set = eps_closure(frozenset(targets_by_byte[byte]))
            target_index = state_map.get(target_set)
            if target_index is None:
                target_index = len(order)
                state_map[target_set] = target_index
                order.append(target_set)
            row[byte] = target_index
        transitions.append(row)
        index += 1
    return DFA(transitions, accept, start=0)


class _RegexParser:
    """Recursive-descent parser for a small regular-expression subset."""

    def __init__(self, pattern: str) -> None:
        self.pattern = str(pattern)
        self.pos = 0

    def _peek(self) -> str | None:
        if self.pos >= len(self.pattern):
            return None
        return self.pattern[self.pos]

    def _consume(self) -> str:
        char = self.pattern[self.pos]
        self.pos += 1
        return char

    def parse(self) -> _Node:
        node = self._parse_alt()
        if self.pos != len(self.pattern):
            raise ValueError(
                f"unexpected character {self.pattern[self.pos]!r} at "
                f"position {self.pos} in regex {self.pattern!r}"
            )
        return node

    def _parse_alt(self) -> _Node:
        options = [self._parse_concat()]
        while self._peek() == "|":
            self._consume()
            options.append(self._parse_concat())
        if len(options) == 1:
            return options[0]
        return _Alt(options)

    def _parse_concat(self) -> _Node:
        parts: list[_Node] = []
        while True:
            char = self._peek()
            if char is None or char in ")|":
                break
            parts.append(self._parse_repeat())
        if not parts:
            return _Empty()
        if len(parts) == 1:
            return parts[0]
        return _Concat(parts)

    def _parse_repeat(self) -> _Node:
        node = self._parse_atom()
        while True:
            char = self._peek()
            if char == "*":
                self._consume()
                node = _Repeat(node, 0, None)
            elif char == "+":
                self._consume()
                node = _Repeat(node, 1, None)
            elif char == "?":
                self._consume()
                node = _Repeat(node, 0, 1)
            elif char == "{":
                self._consume()
                node = self._parse_braces(node)
            else:
                break
        return node

    def _parse_braces(self, node: _Node) -> _Node:
        start = self.pos
        while self._peek() is not None and self._peek() != "}":
            self._consume()
        if self._peek() != "}":
            raise ValueError(f"unterminated quantifier in {self.pattern!r}")
        body = self.pattern[start : self.pos]
        self._consume()
        if "," in body:
            low_text, high_text = body.split(",", 1)
            low = int(low_text) if low_text else 0
            high = int(high_text) if high_text else None
        else:
            low = int(body)
            high = low
        if low < 0 or (high is not None and high < low):
            raise ValueError(f"invalid quantifier {{{body}}}")
        return _Repeat(node, low, high)

    def _parse_atom(self) -> _Node:
        char = self._peek()
        if char is None:
            raise ValueError(f"unexpected end of regex {self.pattern!r}")
        if char == "(":
            self._consume()
            if self.pattern.startswith("?:", self.pos):
                self.pos += 2
            node = self._parse_alt()
            if self._peek() != ")":
                raise ValueError(f"unterminated group in {self.pattern!r}")
            self._consume()
            return node
        if char == "[":
            return self._parse_class()
        if char == ".":
            self._consume()
            return _CharSet(ALL_BYTES & ~(1 << 0x0A))
        if char == "\\":
            self._consume()
            return self._parse_escape()
        if char in "^$":
            self._consume()
            return _Empty()
        self._consume()
        return _Literal(char.encode("utf-8"))

    def _parse_escape(self) -> _Node:
        char = self._peek()
        if char is None:
            raise ValueError(f"dangling escape in {self.pattern!r}")
        self._consume()
        simple = {
            "d": _DIGIT_BITS,
            "w": _bits_for(
                b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
            ),
            "s": _bits_for(b" \t\r\n\f\v"),
        }
        if char in simple:
            return _CharSet(simple[char])
        if char in ("D", "W", "S"):
            return _CharSet(ALL_BYTES & ~simple[char.lower()])
        if char == "n":
            return _Literal(b"\n")
        if char == "r":
            return _Literal(b"\r")
        if char == "t":
            return _Literal(b"\t")
        if char == "f":
            return _Literal(b"\f")
        if char == "v":
            return _Literal(b"\v")
        if char == "x":
            hex_digits = self.pattern[self.pos : self.pos + 2]
            if len(hex_digits) != 2:
                raise ValueError(f"invalid \\x escape in {self.pattern!r}")
            self.pos += 2
            return _Literal(bytes([int(hex_digits, 16)]))
        return _Literal(char.encode("utf-8"))

    def _parse_class(self) -> _Node:
        self._consume()
        negated = False
        if self._peek() == "^":
            self._consume()
            negated = True
        bits = 0
        first = True
        while True:
            char = self._peek()
            if char is None:
                raise ValueError(f"unterminated character class in {self.pattern!r}")
            if char == "]" and not first:
                self._consume()
                break
            first = False
            low = self._class_char()
            if self._peek() == "-" and self.pos + 1 < len(self.pattern):
                if self.pattern[self.pos + 1] != "]":
                    self._consume()
                    high = self._class_char()
                    if high < low:
                        raise ValueError(f"invalid range in {self.pattern!r}")
                    bits |= _range_bits(low, high)
                    continue
            bits |= 1 << low
        if negated:
            bits = ALL_BYTES & ~bits
        return _CharSet(bits)

    def _class_char(self) -> int:
        char = self._peek()
        if char is None:
            raise ValueError(f"unterminated character class in {self.pattern!r}")
        self._consume()
        if char == "\\":
            escaped = self._peek()
            if escaped is None:
                raise ValueError(f"dangling escape in {self.pattern!r}")
            self._consume()
            mapping = {
                "n": 0x0A,
                "r": 0x0D,
                "t": 0x09,
                "f": 0x0C,
                "v": 0x0B,
                "d": None,
            }
            if escaped in mapping and mapping[escaped] is not None:
                return int(mapping[escaped])
            if escaped == "x":
                hex_digits = self.pattern[self.pos : self.pos + 2]
                if len(hex_digits) != 2:
                    raise ValueError(f"invalid \\x escape in {self.pattern!r}")
                self.pos += 2
                return int(hex_digits, 16)
            return ord(escaped)
        return ord(char)


class RegexGrammar:
    """Byte-level DFA compiled from a regular-expression subset."""

    def __init__(self, pattern: str) -> None:
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("regex pattern must be a non-empty string")
        self.pattern = pattern
        self.ast = _RegexParser(pattern).parse()
        nfa = _NFA()
        start, accept = self.ast.build(nfa)
        nfa.start = start
        nfa.accept = accept
        self.dfa = nfa_to_dfa(nfa)

    def accepts(self, text: str) -> bool:
        return self.dfa.accepts(str(text).encode("utf-8"))

    def fullmatch(self, text: str) -> bool:
        return self.accepts(text)


def _json_string_node(min_length: int, max_length: int) -> _Node:
    escape = _Alt(
        [
            _Literal(b'\\"'),
            _Literal(b"\\\\"),
            _Literal(b"\\/"),
            _Literal(b"\\b"),
            _Literal(b"\\f"),
            _Literal(b"\\n"),
            _Literal(b"\\r"),
            _Literal(b"\\t"),
            _Concat(
                [
                    _Literal(b"\\u"),
                    _CharSet(_HEX_BITS),
                    _CharSet(_HEX_BITS),
                    _CharSet(_HEX_BITS),
                    _CharSet(_HEX_BITS),
                ]
            ),
        ]
    )
    char = _Alt([_CharSet(_PRINTABLE_STRING_BITS), escape])
    body = _Repeat(char, min_length, max_length)
    return _Concat([_Literal(b'"'), body, _Literal(b'"')])


def _json_number_node(schema: dict) -> _Node:
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if minimum == 0 and maximum == 1:
        fraction = _Concat(
            [_Literal(b"."), _Repeat(_CharSet(_DIGIT_BITS), 1, 4)]
        )
        return _Alt(
            [
                _Concat([_Literal(b"0"), _Repeat(fraction, 0, 1)]),
                _Alt(
                    [
                        _Literal(b"1"),
                        _Concat(
                            [
                                _Literal(b"1."),
                                _Repeat(_CharSet(_bits_for(b"0")), 1, 4),
                            ]
                        ),
                    ]
                ),
            ]
        )
    if (
        schema.get("type") == "integer"
        and isinstance(minimum, int)
        and isinstance(maximum, int)
        and 0 <= maximum - minimum <= 20
    ):
        return _Alt(
            [_Literal(str(value).encode("ascii")) for value in range(minimum, maximum + 1)]
        )
    sign = _Repeat(_Literal(b"-"), 0, 1)
    integer = _Alt(
        [
            _Literal(b"0"),
            _Concat(
                [
                    _CharSet(_bits_for(b"123456789")),
                    _Repeat(_CharSet(_DIGIT_BITS), 0, 5),
                ]
            ),
        ]
    )
    fraction = _Repeat(
        _Concat([_Literal(b"."), _Repeat(_CharSet(_DIGIT_BITS), 1, 4)]),
        0,
        1,
    )
    exponent = _Repeat(
        _Concat(
            [
                _CharSet(_bits_for(b"eE")),
                _Repeat(_CharSet(_bits_for(b"+-")), 0, 1),
                _Repeat(_CharSet(_DIGIT_BITS), 1, 2),
            ]
        ),
        0,
        1,
    )
    if schema.get("type") == "integer":
        return _Concat([sign, integer])
    return _Concat([sign, integer, fraction, exponent])


def _json_value_node(schema: dict, max_string_length: int) -> _Node:
    if not isinstance(schema, dict):
        schema = {}
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return _Alt(
            [
                _Literal(json.dumps(value, ensure_ascii=True).encode("utf-8"))
                for value in schema["enum"]
            ]
        )
    expected = schema.get("type")
    if isinstance(expected, list):
        return _Alt(
            [
                _json_value_node({**schema, "type": item}, max_string_length)
                for item in expected
            ]
        )
    if expected == "object" or "properties" in schema:
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        keys = list(properties.keys())
        optional = [key for key in keys if key not in required]
        if len(optional) <= 6:
            subsets: list[set[str]] = []
            for mask in range(1 << len(optional)):
                subsets.append(
                    {
                        key
                        for index, key in enumerate(optional)
                        if mask & (1 << index)
                    }
                )
        else:
            subsets = [set(optional)]
        options: list[_Node] = []
        for subset in subsets:
            selected = [
                key for key in keys if key in required or key in subset
            ]
            if not selected:
                options.append(_Literal(b"{}"))
                continue
            parts: list[_Node] = [_Literal(b"{")]
            for index, key in enumerate(selected):
                if index > 0:
                    parts.append(_Literal(b","))
                parts.append(_Literal(json.dumps(key).encode("utf-8")))
                parts.append(_Literal(b":"))
                parts.append(
                    _json_value_node(properties[key], max_string_length)
                )
            parts.append(_Literal(b"}"))
            options.append(_Concat(parts))
        return _Alt(options) if options else _Literal(b"{}")
    if expected == "array":
        items = schema.get("items") or {"type": "string"}
        item_node = _json_value_node(items, max_string_length)
        min_items = max(0, int(schema.get("minItems", 0)))
        max_items = schema.get("maxItems")
        if max_items is not None:
            max_items = max(min_items, int(max_items))
        if max_items == 0:
            return _Literal(b"[]")
        comma_item = _Concat([_Literal(b","), item_node])
        if min_items == 0:
            body: _Node = _Repeat(
                _Concat([item_node, _Repeat(comma_item, 0, None)]), 0, 1
            )
        else:
            parts = [item_node]
            for _ in range(min_items - 1):
                parts.append(comma_item)
            if max_items is None:
                parts.append(_Repeat(comma_item, 0, None))
            else:
                parts.append(
                    _Repeat(comma_item, 0, max_items - min_items)
                )
            body = _Concat(parts)
        return _Concat([_Literal(b"["), body, _Literal(b"]")])
    if expected == "string":
        min_length = max(0, int(schema.get("minLength", 0)))
        max_length = schema.get("maxLength", max_string_length)
        if max_length is None:
            max_length = max_string_length
        max_length = max(min_length, int(max_length))
        return _json_string_node(min_length, max_length)
    if expected in ("number", "integer"):
        return _json_number_node(schema)
    if expected == "boolean":
        return _Alt([_Literal(b"true"), _Literal(b"false")])
    if expected == "null":
        return _Literal(b"null")
    return _json_string_node(0, max_string_length)


class JSONSchemaGrammar:
    """Byte-level DFA enforcing a JSON schema subset in canonical key order."""

    def __init__(self, schema: dict, max_string_length: int = 48) -> None:
        if not isinstance(schema, dict):
            raise ValueError("schema must be a JSON object")
        self.schema = schema
        self.max_string_length = int(max_string_length)
        node = _json_value_node(schema, self.max_string_length)
        nfa = _NFA()
        start, accept = node.build(nfa)
        nfa.start = start
        nfa.accept = accept
        self.dfa = nfa_to_dfa(nfa)

    def accepts(self, text: str) -> bool:
        return self.dfa.accepts(str(text).encode("utf-8"))

    def validate(self, text: str) -> tuple[bool, list[str]]:
        from .agent import validate_schema

        try:
            value = json.loads(text)
        except (json.JSONDecodeError, TypeError) as exc:
            return False, [f"invalid JSON: {exc}"]
        errors = validate_schema(value, self.schema)
        return (not errors, errors)


def token_bytes(tokenizer, token_id: int) -> bytes:
    """Return the raw byte sequence for one tokenizer id."""
    id_bytes = getattr(tokenizer, "_id_bytes", None)
    if isinstance(id_bytes, dict) and token_id in id_bytes:
        return bytes(id_bytes[token_id])
    return tokenizer.decode([token_id]).encode("utf-8")


class GrammarMasker:
    """Precompute token transitions and mask logits for a byte DFA."""

    def __init__(
        self,
        grammar: DFA,
        tokenizer,
        eos_token_id: int | None = None,
    ) -> None:
        self.grammar = grammar
        self.tokenizer = tokenizer
        self.vocab_size = int(tokenizer.vocab_size)
        if eos_token_id is None:
            eos_token_id = getattr(tokenizer, "special_to_id", {}).get(
                "<|endoftext|>"
            )
        self.eos_token_id = eos_token_id
        self._special_ids = set(
            getattr(tokenizer, "special_to_id", {}).values()
        )
        self._token_bytes = [
            token_bytes(tokenizer, token_id)
            for token_id in range(self.vocab_size)
        ]
        self._next_cache: dict[tuple[int, int], int] = {}
        self._allowed_cache: dict[int, list[int]] = {}

    def next_state(self, state: int, token_id: int) -> int:
        if state < 0 or state >= self.grammar.num_states:
            return -1
        if token_id == self.eos_token_id:
            return state if state in self.grammar.accept else -1
        if token_id in self._special_ids:
            return -1
        key = (state, token_id)
        cached = self._next_cache.get(key)
        if cached is not None:
            return cached
        data = self._token_bytes[token_id]
        current = state
        if not data:
            result = -1
        else:
            for byte in data:
                current = self.grammar.transitions[current][byte]
                if current < 0:
                    break
            result = (
                current
                if current >= 0 and self.grammar.live[current]
                else -1
            )
        self._next_cache[key] = result
        return result

    def allowed_token_ids(self, state: int) -> list[int]:
        cached = self._allowed_cache.get(state)
        if cached is not None:
            return cached
        allowed = [
            token_id
            for token_id in range(self.vocab_size)
            if self.next_state(state, token_id) >= 0
        ]
        self._allowed_cache[state] = allowed
        return allowed

    def mask_logits(self, logits: torch.Tensor, state: int) -> torch.Tensor:
        allowed = self.allowed_token_ids(state)
        masked = torch.full_like(logits, float("-inf"))
        if allowed:
            index = torch.tensor(allowed, dtype=torch.long, device=logits.device)
            masked[..., index] = logits[..., index]
        return masked

    def is_accepting(self, state: int) -> bool:
        return state in self.grammar.accept


@dataclass
class GenerationOutput:
    """One generated completion with timing and grammar status."""

    text: str
    token_ids: list[int]
    steps: int
    stopped_on_eos: bool
    accepted: bool | None
    elapsed_s: float
    mask_time_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "token_ids": list(self.token_ids),
            "steps": int(self.steps),
            "stopped_on_eos": bool(self.stopped_on_eos),
            "accepted": self.accepted,
            "elapsed_s": float(self.elapsed_s),
            "mask_time_s": float(self.mask_time_s),
        }


def _block_size(model) -> int:
    cfg = getattr(model, "cfg", None)
    return int(getattr(cfg, "block_size", 128))


def _eos_id(tokenizer, eos_token_id: int | None) -> int | None:
    if eos_token_id is not None:
        return int(eos_token_id)
    return getattr(tokenizer, "special_to_id", {}).get("<|endoftext|>")


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    return int(
        sample_next_token(
            logits, temperature=temperature, top_k=top_k, top_p=top_p
        ).item()
    )


@torch.no_grad()
def generate_with_grammar(
    model,
    tokenizer,
    prompt: str,
    grammar: DFA | JSONSchemaGrammar | RegexGrammar,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = 1337,
    device: str | torch.device = "cpu",
    masker: GrammarMasker | None = None,
    eos_token_id: int | None = None,
) -> GenerationOutput:
    """Generate tokens while masking logits to the grammar's live paths."""
    dfa = grammar.dfa if hasattr(grammar, "dfa") else grammar
    if masker is None:
        masker = GrammarMasker(dfa, tokenizer, eos_token_id=eos_token_id)
    eos = _eos_id(tokenizer, eos_token_id)
    device = torch.device(device)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block_size = _block_size(model)
    if seed is not None:
        torch.manual_seed(int(seed))
    state = dfa.start
    generated: list[int] = []
    stopped_on_eos = False
    mask_time = 0.0
    start_time = time.perf_counter()
    for _ in range(max(0, int(max_new_tokens))):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        mask_start = time.perf_counter()
        masked = masker.mask_logits(logits, state)
        mask_time += time.perf_counter() - mask_start
        if not torch.isfinite(masked).any():
            break
        next_id = _sample_from_logits(masked, temperature, top_k, top_p)
        if eos is not None and next_id == eos:
            stopped_on_eos = True
            break
        next_state = masker.next_state(state, next_id)
        if next_state < 0:
            break
        state = next_state
        generated.append(next_id)
        idx = torch.cat(
            (
                idx,
                torch.tensor([[next_id]], dtype=torch.long, device=device),
            ),
            dim=1,
        )
        if state in dfa.accept:
            break
    elapsed = time.perf_counter() - start_time
    return GenerationOutput(
        text=tokenizer.decode(generated),
        token_ids=generated,
        steps=len(generated),
        stopped_on_eos=stopped_on_eos,
        accepted=state in dfa.accept,
        elapsed_s=elapsed,
        mask_time_s=mask_time,
    )


@torch.no_grad()
def unconstrained_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = 1337,
    device: str | torch.device = "cpu",
    eos_token_id: int | None = None,
) -> GenerationOutput:
    """Same decoding loop as :func:`generate_with_grammar` without masking."""
    eos = _eos_id(tokenizer, eos_token_id)
    device = torch.device(device)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block_size = _block_size(model)
    if seed is not None:
        torch.manual_seed(int(seed))
    generated: list[int] = []
    stopped_on_eos = False
    start_time = time.perf_counter()
    for _ in range(max(0, int(max_new_tokens))):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        next_id = _sample_from_logits(logits, temperature, top_k, top_p)
        if eos is not None and next_id == eos:
            stopped_on_eos = True
            break
        generated.append(next_id)
        idx = torch.cat(
            (
                idx,
                torch.tensor([[next_id]], dtype=torch.long, device=device),
            ),
            dim=1,
        )
    elapsed = time.perf_counter() - start_time
    return GenerationOutput(
        text=tokenizer.decode(generated),
        token_ids=generated,
        steps=len(generated),
        stopped_on_eos=stopped_on_eos,
        accepted=None,
        elapsed_s=elapsed,
        mask_time_s=0.0,
    )


DEMO_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1, "maxLength": 24},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}

DEMO_REGEX = r"(yes|no|maybe)"

DEMO_PROMPTS: tuple[str, ...] = (
    "Question: What is 2 + 2?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: Tell me about the dog.\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: Where did the cat sit?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: What color is the sky?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: Who is the main character?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: How many legs does a bird have?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: What did the boy find?\nReturn JSON with keys answer and confidence.\nJSON:",
    "Question: Is the story happy?\nReturn JSON with keys answer and confidence.\nJSON:",
)


def _validate_json_output(text: str, schema: dict) -> tuple[bool, bool, list[str]]:
    from .agent import validate_schema

    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return False, False, [f"invalid JSON: {exc}"]
    errors = validate_schema(value, schema)
    return True, not errors, errors


def run_grammar_benchmark(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    num_generations: int = 8,
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    seed: int = 1337,
    device: str = "cpu",
    results_path: str | Path | None = DEFAULT_RESULTS,
) -> dict:
    """Verify valid JSON/regex outputs and benchmark decoding overhead."""
    checkpoint_path = Path(checkpoint)
    tokenizer_file = Path(tokenizer_path)
    if not checkpoint_path.exists() or not tokenizer_file.exists():
        blocker = (
            f"missing asset: checkpoint={checkpoint_path.exists()} "
            f"tokenizer={tokenizer_file.exists()}"
        )
        results = {
            "verdict": f"blocked: {blocker}",
            "blocked": True,
            "blocker": blocker,
            "summary": {},
            "config": {
                "checkpoint": str(checkpoint),
                "tokenizer": str(tokenizer_path),
                "num_generations": int(num_generations),
                "seed": int(seed),
                "device": str(device),
            },
        }
        if results_path is not None:
            path = Path(results_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return results
    torch_device = torch.device(device)
    model, _ = load_model(checkpoint_path, torch_device)
    tokenizer = BPETokenizer.load(tokenizer_file)
    grammar = JSONSchemaGrammar(DEMO_SCHEMA, max_string_length=24)
    masker = GrammarMasker(grammar.dfa, tokenizer)
    constrained_records: list[dict] = []
    unconstrained_records: list[dict] = []
    for index in range(max(0, int(num_generations))):
        prompt = DEMO_PROMPTS[index % len(DEMO_PROMPTS)]
        run_seed = int(seed) + index
        constrained = generate_with_grammar(
            model,
            tokenizer,
            prompt,
            grammar,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            seed=run_seed,
            device=torch_device,
            masker=masker,
        )
        valid_json, schema_valid, errors = _validate_json_output(
            constrained.text, DEMO_SCHEMA
        )
        constrained_records.append(
            {
                "index": index,
                "prompt": prompt,
                "seed": run_seed,
                "text": constrained.text,
                "steps": constrained.steps,
                "accepted": constrained.accepted,
                "valid_json": valid_json,
                "schema_valid": schema_valid,
                "errors": errors,
                "elapsed_s": constrained.elapsed_s,
                "mask_time_s": constrained.mask_time_s,
            }
        )
        unconstrained = unconstrained_generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            seed=run_seed,
            device=torch_device,
        )
        u_valid_json, u_schema_valid, u_errors = _validate_json_output(
            unconstrained.text, DEMO_SCHEMA
        )
        unconstrained_records.append(
            {
                "index": index,
                "prompt": prompt,
                "seed": run_seed,
                "text": unconstrained.text,
                "steps": unconstrained.steps,
                "valid_json": u_valid_json,
                "schema_valid": u_schema_valid,
                "errors": u_errors,
                "elapsed_s": unconstrained.elapsed_s,
            }
        )
    regex_grammar = RegexGrammar(DEMO_REGEX)
    regex_records: list[dict] = []
    regex_prompts = (
        "Answer yes, no, or maybe.\nAnswer:",
        "Should we go outside? Reply yes, no, or maybe.\nAnswer:",
        "Is this a good idea? Reply yes, no, or maybe.\nAnswer:",
        "Will it rain today? Reply yes, no, or maybe.\nAnswer:",
    )
    for index in range(max(0, int(num_generations))):
        prompt = regex_prompts[index % len(regex_prompts)]
        run_seed = int(seed) + 100 + index
        output = generate_with_grammar(
            model,
            tokenizer,
            prompt,
            regex_grammar,
            max_new_tokens=16,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            seed=run_seed,
            device=torch_device,
        )
        matched = bool(re.fullmatch(DEMO_REGEX, output.text))
        regex_records.append(
            {
                "index": index,
                "prompt": prompt,
                "seed": run_seed,
                "text": output.text,
                "steps": output.steps,
                "accepted": output.accepted,
                "regex_match": matched,
                "elapsed_s": output.elapsed_s,
            }
        )
    n = len(constrained_records) or 1
    constrained_valid_json_rate = (
        sum(1 for record in constrained_records if record["valid_json"]) / n
    )
    constrained_schema_valid_rate = (
        sum(1 for record in constrained_records if record["schema_valid"]) / n
    )
    unconstrained_valid_json_rate = (
        sum(1 for record in unconstrained_records if record["valid_json"]) / n
    )
    unconstrained_schema_valid_rate = (
        sum(1 for record in unconstrained_records if record["schema_valid"]) / n
    )
    regex_match_rate = (
        sum(1 for record in regex_records if record["regex_match"])
        / (len(regex_records) or 1)
    )
    mean_constrained_s = (
        sum(record["elapsed_s"] for record in constrained_records) / n
    )
    mean_unconstrained_s = (
        sum(record["elapsed_s"] for record in unconstrained_records) / n
    )
    mean_steps = sum(record["steps"] for record in constrained_records) / n
    mean_unconstrained_steps = (
        sum(record["steps"] for record in unconstrained_records) / n
    )
    mean_mask_s = sum(record["mask_time_s"] for record in constrained_records) / n
    overhead_ratio = (
        mean_constrained_s / mean_unconstrained_s
        if mean_unconstrained_s > 0
        else 0.0
    )
    constrained_per_token = (
        mean_constrained_s / mean_steps if mean_steps > 0 else 0.0
    )
    unconstrained_per_token = (
        mean_unconstrained_s / mean_unconstrained_steps
        if mean_unconstrained_steps > 0
        else 0.0
    )
    per_token_overhead_ratio = (
        constrained_per_token / unconstrained_per_token
        if unconstrained_per_token > 0
        else 0.0
    )
    summary = {
        "num_generations": len(constrained_records),
        "constrained_valid_json_rate": constrained_valid_json_rate,
        "constrained_schema_valid_rate": constrained_schema_valid_rate,
        "unconstrained_valid_json_rate": unconstrained_valid_json_rate,
        "unconstrained_schema_valid_rate": unconstrained_schema_valid_rate,
        "regex_match_rate": regex_match_rate,
        "mean_constrained_steps": mean_steps,
        "mean_unconstrained_steps": mean_unconstrained_steps,
        "mean_constrained_s": mean_constrained_s,
        "mean_unconstrained_s": mean_unconstrained_s,
        "overhead_ratio": overhead_ratio,
        "overhead_pct": (overhead_ratio - 1.0) * 100.0,
        "constrained_s_per_token": constrained_per_token,
        "unconstrained_s_per_token": unconstrained_per_token,
        "per_token_overhead_ratio": per_token_overhead_ratio,
        "per_token_overhead_pct": (per_token_overhead_ratio - 1.0) * 100.0,
        "mean_mask_time_ms": mean_mask_s * 1000.0,
        "mask_time_per_step_ms": (
            mean_mask_s / mean_steps * 1000.0 if mean_steps > 0 else 0.0
        ),
        "dfa_states": grammar.dfa.num_states,
        "regex_dfa_states": regex_grammar.dfa.num_states,
    }
    verdict = (
        f"Constrained decoding produced {constrained_valid_json_rate * 100:.1f}% "
        f"valid JSON and {constrained_schema_valid_rate * 100:.1f}% schema-valid "
        f"outputs vs {unconstrained_valid_json_rate * 100:.1f}% unconstrained; "
        f"regex match {regex_match_rate * 100:.1f}%; total-time ratio "
        f"{overhead_ratio:.2f}x, per-token ratio "
        f"{per_token_overhead_ratio:.2f}x "
        f"({summary['mask_time_per_step_ms']:.2f} ms/step masking)."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "checkpoint": str(checkpoint),
            "tokenizer": str(tokenizer_path),
            "num_generations": int(num_generations),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "device": str(device),
            "top_k": 50,
            "top_p": 0.95,
        },
        "json_schema": DEMO_SCHEMA,
        "regex": DEMO_REGEX,
        "constrained_generations": constrained_records,
        "unconstrained_generations": unconstrained_records,
        "regex_generations": regex_records,
    }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark grammar-constrained decoding (JSON schema and regex) "
            "with the tiny-llm checkpoint."
        )
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_grammar_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            num_generations=args.num_generations,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            device=args.device,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(results["verdict"])
    if not results.get("blocked"):
        summary = results["summary"]
        print(
            f"JSON valid: constrained {summary['constrained_valid_json_rate'] * 100:.1f}% "
            f"vs unconstrained {summary['unconstrained_valid_json_rate'] * 100:.1f}%; "
            f"schema valid: {summary['constrained_schema_valid_rate'] * 100:.1f}%"
        )
        print(
            f"Regex match: {summary['regex_match_rate'] * 100:.1f}%; "
            f"overhead {summary['overhead_ratio']:.2f}x "
            f"({summary['mean_constrained_s']:.3f}s vs "
            f"{summary['mean_unconstrained_s']:.3f}s), "
            f"mask {summary['mask_time_per_step_ms']:.2f} ms/step"
        )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
