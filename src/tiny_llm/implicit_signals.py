"""Implicit production signals for Phase 10.

Defines a lightweight feedback model for user behavior around gateway
responses: retries, edits (normalized Levenshtein distance), copy/accept,
abandonment, and escalations. :class:`ImplicitSignalRecorder` can be attached
to :class:`~tiny_llm.gateway.Gateway` through its optional ``signal_recorder``
hook to record turns and feedback per request/session, and
:func:`run_implicit_signals_benchmark` simulates a deterministic session
workload to report retry, edit-distance, acceptance, abandonment, escalation,
and per-prompt quality-proxy metrics.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .gateway import (
    Gateway,
    GatewayConfig,
    GenerationResult,
)

__all__ = [
    "DEFAULT_RESULTS_PATH",
    "ESCALATION_PATTERNS",
    "FEEDBACK_PROBS",
    "ImplicitSignalRecorder",
    "PROMPT_CATALOG",
    "PromptSpec",
    "RETRY_CUES",
    "SIGNAL_TYPES",
    "SessionState",
    "SignalConfig",
    "SimulatedGenerator",
    "Turn",
    "build_parser",
    "content_jaccard",
    "is_copy",
    "is_escalation",
    "is_retry",
    "levenshtein_distance",
    "main",
    "normalize_text",
    "normalized_edit_distance",
    "prompt_key",
    "run_implicit_signals_benchmark",
    "simulate_session_workload",
    "token_jaccard",
]

DEFAULT_RESULTS_PATH = "reports/phase10_implicit_signals_results.json"

SIGNAL_TYPES = (
    "retry",
    "edit",
    "copy",
    "accept",
    "abandon",
    "escalation",
)

OUTCOME_TYPES = (
    "accepted",
    "accepted_with_edit",
    "edited",
    "retried",
    "abandoned",
    "escalated",
    "pending",
)

RETRY_CUES = (
    "try again",
    "please explain",
    "please clarify",
    "i meant",
    "that is wrong",
    "not what i",
    "wrong answer",
    "repeat",
    "rephrase",
    "clarify",
    "again",
)

ESCALATION_PATTERNS = (
    r"\b(talk|speak|connect|transfer|escalate)\b.{0,24}\b"
    r"(human|person|agent|supervisor|manager|representative|support)\b",
    r"\b(human|real)\s+(agent|person|support|representative)\b",
    r"\bcustomer\s+(service|support)\b",
    r"\bescalat(e|ion|ing)\b",
    r"\bsupervisor\b",
    r"\bmanager\b",
    r"\brepresentative\b",
    r"\bcomplaint\b",
    r"\bsupport\s+ticket\b",
)

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "even",
        "few",
        "first",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "last",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "next",
        "no",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "our",
        "please",
        "really",
        "second",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "still",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "three",
        "to",
        "too",
        "two",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "yes",
        "yet",
        "you",
        "your",
    }
)

_RETRY_PREFIXES = (
    "please try again",
    "try again",
    "retry",
    "again",
)
_RETRY_SUFFIXES = (
    "please explain",
    "please clarify",
    "please try again",
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ESCALATION_RES = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in ESCALATION_PATTERNS
)


def normalize_text(text: str) -> str:
    """Lowercase, replace punctuation with spaces, and collapse whitespace."""
    lowered = str(text or "").lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(cleaned.split())


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _tokens(text)
        if (len(token) >= 2 or token.isdigit())
        and token not in STOPWORDS
    }


def token_jaccard(left: str, right: str) -> float:
    """Jaccard overlap over all alphanumeric tokens."""
    left_tokens = set(_tokens(left))
    right_tokens = set(_tokens(right))
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def content_jaccard(left: str, right: str) -> float:
    """Jaccard overlap over content tokens (stopwords removed)."""
    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if not left_tokens and not right_tokens:
        return 0.0
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def levenshtein_distance(left: str, right: str) -> int:
    """Character-level Levenshtein edit distance."""
    left = str(left or "")
    right = str(right or "")
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (
                0 if left_char == right_char else 1
            )
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def normalized_edit_distance(
    left: str, right: str, normalize: bool = True
) -> float:
    """Levenshtein distance divided by the longer string length."""
    if normalize:
        left = normalize_text(left)
        right = normalize_text(right)
    else:
        left = str(left or "")
        right = str(right or "")
    if not left and not right:
        return 0.0
    longest = max(len(left), len(right))
    if longest == 0:
        return 0.0
    return levenshtein_distance(left, right) / longest


def is_retry(
    previous_query: str, new_query: str, threshold: float = 0.5
) -> bool:
    """Heuristically detect whether ``new_query`` retries ``previous_query``."""
    previous = normalize_text(previous_query)
    current = normalize_text(new_query)
    if not previous or not current:
        return False
    if previous == current:
        return True
    shared_content = content_jaccard(previous, current)
    if any(cue in current for cue in RETRY_CUES) and (
        shared_content > 0.0 or len(current.split()) <= 4
    ):
        return True
    if shared_content >= float(threshold):
        return True
    edit_similarity = 1.0 - normalized_edit_distance(
        previous, current, normalize=False
    )
    return (
        edit_similarity >= 0.8
        and token_jaccard(previous, current) >= 0.75
        and shared_content >= 0.34
    )


def is_escalation(text: str) -> bool:
    """Detect requests for a human, supervisor, or support escalation."""
    normalized = normalize_text(text)
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _ESCALATION_RES)


def is_copy(
    response: str, copied_text: str | None, threshold: float = 0.9
) -> bool:
    """Check whether ``copied_text`` matches the response closely enough."""
    if copied_text is None:
        return True
    response_norm = normalize_text(response)
    copied_norm = normalize_text(copied_text)
    if not response_norm or not copied_norm:
        return False
    if response_norm in copied_norm:
        return True
    similarity = 1.0 - normalized_edit_distance(
        response_norm, copied_norm, normalize=False
    )
    return similarity >= float(threshold)


def prompt_key(query: str) -> str:
    """Normalize a query and strip retry wrappers for per-prompt grouping."""
    text = normalize_text(query)
    if not text:
        return ""
    changed = True
    while changed:
        changed = False
        for prefix in _RETRY_PREFIXES:
            if text.startswith(prefix + " "):
                text = text[len(prefix):].strip()
                changed = True
    for suffix in _RETRY_SUFFIXES:
        if text.endswith(" " + suffix):
            text = text[: -(len(suffix) + 1)].strip()
    return text or normalize_text(query)


@dataclass
class SignalConfig:
    """Thresholds and weights for implicit signal classification."""

    retry_threshold: float = 0.5
    edit_accept_threshold: float = 0.25
    copy_similarity_threshold: float = 0.9
    abandonment_timeout_s: float = 300.0
    pending_quality: float = 0.5
    implicit_accept_quality: float = 0.8
    seed: int = 1337

    def __post_init__(self) -> None:
        self.retry_threshold = max(
            0.0, min(1.0, float(self.retry_threshold))
        )
        self.edit_accept_threshold = max(
            0.0, min(1.0, float(self.edit_accept_threshold))
        )
        self.copy_similarity_threshold = max(
            0.0, min(1.0, float(self.copy_similarity_threshold))
        )
        self.abandonment_timeout_s = max(
            0.0, float(self.abandonment_timeout_s)
        )
        self.pending_quality = max(0.0, min(1.0, float(self.pending_quality)))
        self.implicit_accept_quality = max(
            0.0, min(1.0, float(self.implicit_accept_quality))
        )
        self.seed = int(self.seed)


@dataclass
class Turn:
    """One request/response turn with its observed implicit signals."""

    session_id: str
    user_id: str
    turn_index: int
    query: str
    answer: str
    route: str = ""
    status: str = "ok"
    trace_id: str | None = None
    timestamp: float = 0.0
    signals: list[str] = field(default_factory=list)
    signal_metadata: list[dict] = field(default_factory=list)
    edit_distance: int | None = None
    normalized_edit_distance: float | None = None
    accepted: bool = False
    outcome: str = "pending"
    quality_proxy: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turn_index": self.turn_index,
            "query": self.query,
            "answer": self.answer,
            "route": self.route,
            "status": self.status,
            "trace_id": self.trace_id,
            "timestamp": round(float(self.timestamp), 6),
            "signals": list(self.signals),
            "signal_metadata": [dict(item) for item in self.signal_metadata],
            "edit_distance": self.edit_distance,
            "normalized_edit_distance": (
                None
                if self.normalized_edit_distance is None
                else round(float(self.normalized_edit_distance), 6)
            ),
            "accepted": self.accepted,
            "outcome": self.outcome,
            "quality_proxy": (
                None
                if self.quality_proxy is None
                else round(float(self.quality_proxy), 6)
            ),
            "metadata": dict(self.metadata),
        }


@dataclass
class SessionState:
    """Per-session turn history and the currently pending turn."""

    session_id: str
    user_id: str
    turns: list[Turn] = field(default_factory=list)
    pending: Turn | None = None


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


class ImplicitSignalRecorder:
    """Record turns and implicit/explicit user feedback per session."""

    def __init__(
        self,
        config: SignalConfig | None = None,
        clock=time.time,
    ) -> None:
        self.config = config if config is not None else SignalConfig()
        self.clock = clock
        self.turns: list[Turn] = []
        self.events: list[dict] = []
        self._sessions: dict[str, SessionState] = {}
        self._event_counter = 0
        self._lock = threading.Lock()

    def _emit_event(
        self,
        turn: Turn,
        signal: str,
        timestamp: float,
        implicit: bool,
        metadata: dict | None = None,
    ) -> None:
        self._event_counter += 1
        self.events.append(
            {
                "event_id": self._event_counter,
                "session_id": turn.session_id,
                "turn_index": turn.turn_index,
                "signal": signal,
                "timestamp": round(float(timestamp), 6),
                "implicit": bool(implicit),
                "metadata": dict(metadata or {}),
            }
        )

    def _apply_signal(
        self,
        turn: Turn,
        signal: str,
        quality: float,
        timestamp: float,
        implicit: bool = False,
        metadata: dict | None = None,
    ) -> None:
        meta = dict(metadata or {})
        meta["signal"] = signal
        meta["implicit"] = bool(implicit)
        turn.signals.append(signal)
        turn.signal_metadata.append(meta)
        quality = max(0.0, min(1.0, float(quality)))
        if turn.quality_proxy is None:
            turn.quality_proxy = quality
        else:
            turn.quality_proxy = min(turn.quality_proxy, quality)
        signals = set(turn.signals)
        if signals & {"retry", "abandon", "escalation"}:
            if "escalation" in signals:
                outcome = "escalated"
            elif "abandon" in signals:
                outcome = "abandoned"
            else:
                outcome = "retried"
            accepted = False
        elif "edit" in signals:
            edit_accepted = any(
                bool(item.get("accepted_with_edit"))
                for item in turn.signal_metadata
                if item.get("signal") == "edit"
            )
            accepted = edit_accepted
            outcome = "accepted_with_edit" if accepted else "edited"
        elif "copy" in signals or "accept" in signals:
            accepted = True
            outcome = "accepted"
        else:
            accepted = False
            outcome = "pending"
        turn.accepted = accepted
        turn.outcome = outcome
        self._emit_event(turn, signal, timestamp, implicit, meta)

    def record_turn(
        self,
        session_id: str,
        user_id: str,
        query: str,
        answer: str,
        route: str = "",
        status: str = "ok",
        trace_id: str | None = None,
        error: str | None = None,
        cached: bool = False,
        fallback_used: bool = False,
        rate_limited: bool = False,
        budget_exceeded: bool = False,
        timestamp: float | None = None,
    ) -> Turn:
        """Record one request/response turn and infer signals for the prior turn."""
        timestamp = float(
            timestamp if timestamp is not None else self.clock()
        )
        session_id = str(session_id)
        query = "" if query is None else str(query)
        answer = "" if answer is None else str(answer)
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = SessionState(
                    session_id=session_id, user_id=str(user_id)
                )
                self._sessions[session_id] = session
            previous = session.pending
            if previous is not None:
                if previous.outcome == "pending":
                    gap = max(0.0, timestamp - previous.timestamp)
                    if gap > self.config.abandonment_timeout_s:
                        self._apply_signal(
                            previous,
                            "abandon",
                            0.0,
                            timestamp,
                            implicit=True,
                            metadata={
                                "reason": "timeout",
                                "gap_s": round(gap, 6),
                            },
                        )
                    elif is_retry(
                        previous.query,
                        query,
                        self.config.retry_threshold,
                    ):
                        self._apply_signal(
                            previous,
                            "retry",
                            0.0,
                            timestamp,
                            implicit=True,
                            metadata={
                                "reason": "similar_next_query",
                                "similarity": round(
                                    1.0
                                    - normalized_edit_distance(
                                        previous.query, query
                                    ),
                                    6,
                                ),
                            },
                        )
                    elif is_escalation(query):
                        self._apply_signal(
                            previous,
                            "escalation",
                            0.0,
                            timestamp,
                            implicit=True,
                            metadata={"reason": "escalation_query"},
                        )
                    else:
                        self._apply_signal(
                            previous,
                            "accept",
                            self.config.implicit_accept_quality,
                            timestamp,
                            implicit=True,
                            metadata={"reason": "moved_on"},
                        )
                session.pending = None
            turn = Turn(
                session_id=session_id,
                user_id=str(user_id),
                turn_index=len(session.turns),
                query=query,
                answer=answer,
                route=str(route or ""),
                status=str(status or "ok"),
                trace_id=trace_id,
                timestamp=timestamp,
                metadata={
                    "error": error,
                    "cached": bool(cached),
                    "fallback_used": bool(fallback_used),
                    "rate_limited": bool(rate_limited),
                    "budget_exceeded": bool(budget_exceeded),
                },
            )
            session.turns.append(turn)
            self.turns.append(turn)
            session.pending = turn
            if is_escalation(query) and previous is None:
                self._apply_signal(
                    turn,
                    "escalation",
                    0.0,
                    timestamp,
                    implicit=True,
                    metadata={"reason": "escalation_query"},
                )
            return turn

    def record_feedback(
        self,
        session_id: str,
        signal_type: str,
        edited_text: str | None = None,
        copied_text: str | None = None,
        timestamp: float | None = None,
        metadata: dict | None = None,
    ) -> Turn:
        """Apply explicit feedback (retry/edit/copy/accept/abandon/escalation)."""
        if signal_type not in SIGNAL_TYPES:
            raise ValueError(
                f"unknown signal_type {signal_type!r}; "
                f"expected one of {SIGNAL_TYPES}"
            )
        timestamp = float(
            timestamp if timestamp is not None else self.clock()
        )
        session_id = str(session_id)
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.pending is None:
                raise ValueError(
                    f"no pending turn for session {session_id!r}"
                )
            turn = session.pending
            extra = dict(metadata or {})
            if signal_type == "edit":
                if edited_text is None:
                    raise ValueError(
                        "edited_text is required for edit feedback"
                    )
                edited_text = str(edited_text)
                distance = levenshtein_distance(
                    normalize_text(turn.answer),
                    normalize_text(edited_text),
                )
                normalized = normalized_edit_distance(
                    turn.answer, edited_text
                )
                turn.edit_distance = distance
                turn.normalized_edit_distance = normalized
                accepted_with_edit = (
                    normalized <= self.config.edit_accept_threshold
                )
                quality = max(0.0, 1.0 - normalized)
                extra.update(
                    {
                        "edited_text": edited_text,
                        "edit_distance": distance,
                        "normalized_edit_distance": round(normalized, 6),
                        "accepted_with_edit": accepted_with_edit,
                    }
                )
                self._apply_signal(
                    turn,
                    "edit",
                    quality,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            elif signal_type == "copy":
                similarity = None
                matched = True
                if copied_text is not None:
                    copied_text = str(copied_text)
                    similarity = 1.0 - normalized_edit_distance(
                        turn.answer, copied_text
                    )
                    matched = is_copy(
                        turn.answer,
                        copied_text,
                        self.config.copy_similarity_threshold,
                    )
                quality = 1.0 if matched else 0.5
                extra.update(
                    {
                        "copied_text": copied_text,
                        "similarity": (
                            None
                            if similarity is None
                            else round(similarity, 6)
                        ),
                        "matched": bool(matched),
                    }
                )
                self._apply_signal(
                    turn,
                    "copy",
                    quality,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            elif signal_type == "accept":
                self._apply_signal(
                    turn,
                    "accept",
                    1.0,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            elif signal_type == "retry":
                self._apply_signal(
                    turn,
                    "retry",
                    0.0,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            elif signal_type == "abandon":
                self._apply_signal(
                    turn,
                    "abandon",
                    0.0,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            else:
                self._apply_signal(
                    turn,
                    "escalation",
                    0.0,
                    timestamp,
                    implicit=False,
                    metadata=extra,
                )
            return turn

    def finalize_session(
        self, session_id: str, timestamp: float | None = None
    ) -> bool:
        """Mark a pending turn as abandoned when the session ends."""
        timestamp = float(
            timestamp if timestamp is not None else self.clock()
        )
        session_id = str(session_id)
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            pending = session.pending
            session.pending = None
            if pending is None or pending.outcome != "pending":
                return False
            self._apply_signal(
                pending,
                "abandon",
                0.0,
                timestamp,
                implicit=True,
                metadata={"reason": "session_finalized"},
            )
            return True

    def finalize_all(self, timestamp: float | None = None) -> int:
        """Finalize every session with a pending turn."""
        count = 0
        for session_id in sorted(self._sessions):
            if self.finalize_session(session_id, timestamp=timestamp):
                count += 1
        return count

    def pending_turn(self, session_id: str) -> Turn | None:
        session = self._sessions.get(str(session_id))
        return None if session is None else session.pending

    def turns_for_session(self, session_id: str) -> list[Turn]:
        session = self._sessions.get(str(session_id))
        return [] if session is None else list(session.turns)

    def reset(self) -> None:
        with self._lock:
            self.turns.clear()
            self.events.clear()
            self._sessions.clear()
            self._event_counter = 0

    def _aggregate(self, turns: list[Turn]) -> dict:
        total = len(turns)
        retry = sum(1 for turn in turns if "retry" in turn.signals)
        edit = sum(1 for turn in turns if "edit" in turn.signals)
        copy = sum(1 for turn in turns if "copy" in turn.signals)
        accept = sum(1 for turn in turns if "accept" in turn.signals)
        explicit_accept = sum(
            1
            for turn in turns
            if "accept" in turn.signals
            and not any(
                item.get("implicit")
                for item in turn.signal_metadata
                if item.get("signal") == "accept"
            )
        )
        implicit_accept = accept - explicit_accept
        abandon = sum(1 for turn in turns if "abandon" in turn.signals)
        escalation = sum(
            1 for turn in turns if "escalation" in turn.signals
        )
        accepted = sum(1 for turn in turns if turn.accepted)
        edit_distances = [
            float(turn.normalized_edit_distance)
            for turn in turns
            if turn.normalized_edit_distance is not None
        ]
        edit_accepted = sum(
            1 for turn in turns if "edit" in turn.signals and turn.accepted
        )
        outcomes = Counter(turn.outcome for turn in turns)
        signal_counts = Counter(
            signal for turn in turns for signal in turn.signals
        )
        qualities = [
            self.config.pending_quality
            if turn.quality_proxy is None
            else float(turn.quality_proxy)
            for turn in turns
        ]
        return {
            "requests": total,
            "retry_count": retry,
            "retry_rate": _round(_rate(retry, total)),
            "edit_count": edit,
            "edit_rate": _round(_rate(edit, total)),
            "edit_distance_mean": _round(_mean(edit_distances)),
            "edit_distance_median": _round(_median(edit_distances)),
            "edit_accept_count": edit_accepted,
            "edit_accept_rate": _round(_rate(edit_accepted, edit)),
            "copy_count": copy,
            "copy_rate": _round(_rate(copy, total)),
            "accept_count": accept,
            "explicit_accept_count": explicit_accept,
            "implicit_accept_count": implicit_accept,
            "acceptance_count": accepted,
            "acceptance_rate": _round(_rate(accepted, total)),
            "abandonment_count": abandon,
            "abandonment_rate": _round(_rate(abandon, total)),
            "escalation_count": escalation,
            "escalation_rate": _round(_rate(escalation, total)),
            "pending_count": outcomes.get("pending", 0),
            "quality_proxy": _round(_mean(qualities)),
            "outcomes": dict(sorted(outcomes.items())),
            "signal_counts": dict(sorted(signal_counts.items())),
        }

    def snapshot(self) -> dict:
        """Compute aggregate, per-prompt, and per-session signal metrics."""
        with self._lock:
            turns = list(self.turns)
            events = [dict(event) for event in self.events]
            sessions = list(self._sessions.values())
        aggregate = self._aggregate(turns)
        prompt_groups: dict[str, list[Turn]] = {}
        for turn in turns:
            key = prompt_key(turn.query) or "(empty)"
            prompt_groups.setdefault(key, []).append(turn)
        per_prompt: list[dict] = []
        for key in sorted(prompt_groups):
            group = prompt_groups[key]
            row = {"prompt_key": key, "example_query": group[0].query}
            row.update(self._aggregate(group))
            per_prompt.append(row)
        per_prompt.sort(
            key=lambda row: (-row["quality_proxy"], row["prompt_key"])
        )
        per_session: list[dict] = []
        for session in sorted(sessions, key=lambda item: item.session_id):
            row = {
                "session_id": session.session_id,
                "user_id": session.user_id,
            }
            row.update(self._aggregate(session.turns))
            per_session.append(row)
        return {
            **aggregate,
            "per_prompt": per_prompt,
            "per_session": per_session,
            "events": events,
            "event_count": len(events),
        }


@dataclass
class PromptSpec:
    """One simulated prompt with a hidden quality tier."""

    prompt: str
    tier: str


PROMPT_CATALOG: list[PromptSpec] = [
    PromptSpec("What is a cat?", "good"),
    PromptSpec("Where did the robot live?", "medium"),
    PromptSpec("Explain why the dragon flew over the castle.", "poor"),
    PromptSpec("Tell me about the little dragon.", "good"),
    PromptSpec("What color was the ball?", "medium"),
    PromptSpec("Compare the dog and the robot stories.", "poor"),
    PromptSpec("What did the dog chase?", "good"),
    PromptSpec("How many stories are there?", "medium"),
    PromptSpec("Write code to count the stories in the corpus.", "poor"),
    PromptSpec("Who baked the cookies?", "good"),
    PromptSpec("What is the story about?", "medium"),
    PromptSpec("Why did the girl build a robot?", "poor"),
]

PROMPT_ANSWERS: dict[str, str] = {
    "what is a cat": (
        "A cat is a small furry animal that likes to play and sleep."
    ),
    "where did the robot live": (
        "The robot lived in a small house near the garden."
    ),
    "explain why the dragon flew over the castle": (
        "The dragon flew over the castle to find its friends in the valley."
    ),
    "tell me about the little dragon": (
        "The little dragon is friendly and likes to fly over the garden."
    ),
    "what color was the ball": (
        "The ball was bright red and rolled across the grass."
    ),
    "compare the dog and the robot stories": (
        "The dog story is playful while the robot story is about helping."
    ),
    "what did the dog chase": (
        "The dog chased a butterfly through the garden."
    ),
    "how many stories are there": (
        "There are forty stories in the library collection."
    ),
    "write code to count the stories in the corpus": (
        "Here is code to count stories: print(len(stories))."
    ),
    "who baked the cookies": (
        "The girl baked the cookies for her friends."
    ),
    "what is the story about": (
        "The story is about a brave child who helps a lost animal."
    ),
    "why did the girl build a robot": (
        "The girl built a robot to help her carry the books."
    ),
}

FEEDBACK_PROBS: dict[str, dict[str, float]] = {
    "good": {
        "copy": 0.30,
        "accept": 0.25,
        "light_edit": 0.15,
        "heavy_edit": 0.02,
        "retry": 0.03,
        "implicit_retry": 0.02,
        "escalation": 0.01,
        "abandon": 0.02,
        "implicit_accept": 0.20,
    },
    "medium": {
        "copy": 0.12,
        "accept": 0.15,
        "light_edit": 0.18,
        "heavy_edit": 0.08,
        "retry": 0.12,
        "implicit_retry": 0.05,
        "escalation": 0.05,
        "abandon": 0.05,
        "implicit_accept": 0.20,
    },
    "poor": {
        "copy": 0.02,
        "accept": 0.05,
        "light_edit": 0.05,
        "heavy_edit": 0.15,
        "retry": 0.28,
        "implicit_retry": 0.10,
        "escalation": 0.15,
        "abandon": 0.15,
        "implicit_accept": 0.05,
    },
}


def _simulated_answer(prompt: str) -> str:
    key = prompt_key(prompt)
    if key in PROMPT_ANSWERS:
        return PROMPT_ANSWERS[key]
    words = [
        token
        for token in _tokens(key)
        if token not in STOPWORDS and len(token) >= 3
    ]
    topic = words[0] if words else "story"
    return f"The story is about {topic} and its friends."


class SimulatedGenerator:
    """Deterministic prompt-aware generator for the session simulation."""

    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.answers = {
            prompt_key(key): value
            for key, value in (answers or PROMPT_ANSWERS).items()
        }
        self.calls = 0

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self.calls += 1
        key = prompt_key(prompt)
        text = self.answers.get(key)
        if text is None:
            text = _simulated_answer(prompt)
        return GenerationResult(
            text=text,
            prompt_tokens=max(1, len(prompt.split())),
            completion_tokens=max(1, len(text.split())),
        )


def _choose_action(
    tier: str, rng: random.Random, is_last: bool
) -> str:
    probs = dict(FEEDBACK_PROBS[tier])
    if is_last:
        probs.pop("implicit_accept", None)
        probs.pop("implicit_retry", None)
    total = sum(probs.values())
    draw = rng.random() * total
    cumulative = 0.0
    for action in sorted(probs):
        cumulative += probs[action]
        if draw <= cumulative:
            return action
    return sorted(probs)[-1]


def _make_light_edit(answer: str) -> str:
    if "story" in answer.lower():
        edited = re.sub(r"story", "tale", answer, count=1, flags=re.I)
    else:
        edited = answer.rstrip() + " (edited)"
    if normalized_edit_distance(answer, edited) > 0.25:
        edited = (answer[:-1] + "!") if answer else "ok"
    return edited


def _make_heavy_edit(answer: str) -> str:
    edited = (
        "I rewrote this response with different wording and extra "
        "details about the topic."
    )
    if normalized_edit_distance(answer, edited) <= 0.25:
        edited = (
            "Completely different text that shares almost nothing with "
            "the original answer."
        )
    return edited


def _retry_variant(query: str) -> str:
    return f"Please try again: {query}"


def simulate_session_workload(
    num_sessions: int = 24,
    turns_per_session: int = 4,
    seed: int = 1337,
    max_new_tokens: int = 16,
) -> dict:
    """Run a deterministic simulated session workload through the gateway."""
    num_sessions = int(num_sessions)
    turns_per_session = int(turns_per_session)
    seed = int(seed)
    max_new_tokens = int(max_new_tokens)
    if num_sessions < 1:
        raise ValueError("num_sessions must be positive")
    if turns_per_session < 1:
        raise ValueError("turns_per_session must be positive")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    signal_config = SignalConfig(seed=seed)
    recorder = ImplicitSignalRecorder(signal_config)
    gateway_config = GatewayConfig(
        rate_limit_per_min=1000,
        token_budget_per_user=100000,
        cache_similarity_threshold=0.9,
        cache_max_entries=256,
        fallback_timeout_s=5.0,
        tiny_model_max_chars=80,
        seed=seed,
    )
    generator = SimulatedGenerator()
    gateway = Gateway(
        primary_generator=generator,
        config=gateway_config,
        signal_recorder=recorder,
    )
    rng = random.Random(seed)
    catalog_size = len(PROMPT_CATALOG)
    for session_index in range(num_sessions):
        session_id = f"session_{session_index + 1:03d}"
        user_id = f"user_{(session_index % 4) + 1}"
        specs = [
            PROMPT_CATALOG[(session_index * 3 + turn) % catalog_size]
            for turn in range(turns_per_session)
        ]
        pending_retry_query: str | None = None
        for turn_index, spec in enumerate(specs):
            query = pending_retry_query or spec.prompt
            pending_retry_query = None
            result = gateway.handle(
                user_id,
                query,
                max_new_tokens=max_new_tokens,
                session_id=session_id,
            )
            answer = result["answer"]
            is_last = turn_index == turns_per_session - 1
            action = _choose_action(spec.tier, rng, is_last)
            if action == "copy":
                gateway.record_feedback(
                    session_id, "copy", copied_text=answer
                )
            elif action == "accept":
                gateway.record_feedback(session_id, "accept")
            elif action == "light_edit":
                gateway.record_feedback(
                    session_id,
                    "edit",
                    edited_text=_make_light_edit(answer),
                )
            elif action == "heavy_edit":
                gateway.record_feedback(
                    session_id,
                    "edit",
                    edited_text=_make_heavy_edit(answer),
                )
            elif action == "retry":
                gateway.record_feedback(session_id, "retry")
                pending_retry_query = _retry_variant(query)
            elif action == "implicit_retry":
                pending_retry_query = _retry_variant(query)
            elif action == "escalation":
                gateway.record_feedback(session_id, "escalation")
                break
            elif action == "abandon":
                gateway.record_feedback(session_id, "abandon")
                break
            elif action == "implicit_accept":
                pass
        recorder.finalize_session(session_id)
    recorder.finalize_all()
    snapshot = recorder.snapshot()
    tier_by_key = {
        prompt_key(spec.prompt): spec.tier for spec in PROMPT_CATALOG
    }
    for row in snapshot["per_prompt"]:
        row["tier"] = tier_by_key.get(row["prompt_key"], "unknown")
    gateway_metrics = gateway.metrics.snapshot()
    cache_stats = gateway.cache.stats()
    cache_lookups = cache_stats["hits"] + cache_stats["misses"]
    routes = Counter(turn.route or "unknown" for turn in recorder.turns)
    return {
        "recorder": recorder,
        "snapshot": snapshot,
        "gateway": gateway,
        "gateway_metrics": gateway_metrics,
        "cache_stats": cache_stats,
        "cache_hit_rate": (
            cache_stats["hits"] / cache_lookups if cache_lookups else 0.0
        ),
        "routes": dict(sorted(routes.items())),
        "generator_calls": generator.calls,
        "config": {
            "num_sessions": num_sessions,
            "turns_per_session": turns_per_session,
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "signal_config": {
                "retry_threshold": signal_config.retry_threshold,
                "edit_accept_threshold": (
                    signal_config.edit_accept_threshold
                ),
                "copy_similarity_threshold": (
                    signal_config.copy_similarity_threshold
                ),
                "abandonment_timeout_s": (
                    signal_config.abandonment_timeout_s
                ),
                "pending_quality": signal_config.pending_quality,
                "implicit_accept_quality": (
                    signal_config.implicit_accept_quality
                ),
            },
            "feedback_probs": FEEDBACK_PROBS,
            "prompt_catalog": [
                {"prompt": spec.prompt, "tier": spec.tier}
                for spec in PROMPT_CATALOG
            ],
        },
    }


def run_implicit_signals_benchmark(
    num_sessions: int = 24,
    turns_per_session: int = 4,
    seed: int = 1337,
    max_new_tokens: int = 16,
    results_path: str = DEFAULT_RESULTS_PATH,
) -> dict:
    """Simulate a session workload and write the implicit-signals report."""
    simulation = simulate_session_workload(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        seed=seed,
        max_new_tokens=max_new_tokens,
    )
    snapshot = simulation["snapshot"]
    recorder = simulation["recorder"]
    gateway_metrics = simulation["gateway_metrics"]
    summary = {
        "sessions": simulation["config"]["num_sessions"],
        "requests": snapshot["requests"],
        "retry_rate": snapshot["retry_rate"],
        "edit_distance_mean": snapshot["edit_distance_mean"],
        "edit_distance_median": snapshot["edit_distance_median"],
        "acceptance_rate": snapshot["acceptance_rate"],
        "abandonment_rate": snapshot["abandonment_rate"],
        "escalation_rate": snapshot["escalation_rate"],
        "overall_quality_proxy": snapshot["quality_proxy"],
        "prompts": len(snapshot["per_prompt"]),
        "events": snapshot["event_count"],
    }
    verdict = (
        f"Simulated {summary['sessions']} sessions "
        f"({summary['requests']} requests): acceptance "
        f"{summary['acceptance_rate']:.1%}, retry "
        f"{summary['retry_rate']:.1%}, abandonment "
        f"{summary['abandonment_rate']:.1%}, escalation "
        f"{summary['escalation_rate']:.1%}, mean normalized edit "
        f"distance {summary['edit_distance_mean']:.3f}, quality proxy "
        f"{summary['overall_quality_proxy']:.3f}."
    )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": simulation["config"],
        "signal_model": {
            "signals": list(SIGNAL_TYPES),
            "outcomes": list(OUTCOME_TYPES),
            "definitions": {
                "retry": (
                    "Explicit retry feedback or a follow-up query that "
                    "matches the previous query (content Jaccard >= "
                    "retry_threshold, retry cues, or near-identical text)."
                ),
                "edit": (
                    "User edits the response; normalized Levenshtein "
                    "distance = distance / max(len(a), len(b)) after "
                    "lowercasing and stripping punctuation/whitespace. "
                    "Edits at or below edit_accept_threshold count as "
                    "accepted with edits."
                ),
                "copy": (
                    "User copies the response; copied text similarity "
                    "must be >= copy_similarity_threshold when provided."
                ),
                "accept": (
                    "Explicit accept feedback, or implicit acceptance when "
                    "the user moves on to an unrelated query within the "
                    "abandonment timeout."
                ),
                "abandon": (
                    "Explicit abandon feedback, a timeout gap larger than "
                    "abandonment_timeout_s, or a session ending with a "
                    "pending turn."
                ),
                "escalation": (
                    "Explicit escalation feedback or a follow-up query "
                    "asking for a human, supervisor, manager, or support."
                ),
            },
            "quality_proxy": (
                "Per-turn proxy: explicit copy/accept=1.0; implicit "
                "accept=0.8; edit=max(0, 1-normalized_edit_distance); "
                "retry/abandon/escalation=0.0; pending=0.5. Multiple "
                "signals on one turn take the minimum. Per-prompt quality "
                "is the mean over turns grouped by prompt_key."
            ),
            "normalization": (
                "lowercase, punctuation to spaces, collapse whitespace; "
                "Levenshtein distance normalized by the longer string."
            ),
        },
        "metrics": {
            key: value
            for key, value in snapshot.items()
            if key not in {"per_prompt", "per_session", "events"}
        },
        "per_prompt": snapshot["per_prompt"],
        "sessions": snapshot["per_session"],
        "events_sample": recorder.events[:20],
        "event_count": snapshot["event_count"],
        "gateway": {
            "requests": gateway_metrics["requests_total"],
            "cache_hits": simulation["cache_stats"]["hits"],
            "cache_misses": simulation["cache_stats"]["misses"],
            "cache_hit_rate": round(simulation["cache_hit_rate"], 6),
            "rate_limited": gateway_metrics["rate_limited"],
            "fallbacks": gateway_metrics["fallbacks"],
            "tokens_in": gateway_metrics["tokens_in"],
            "tokens_out": gateway_metrics["tokens_out"],
            "routes": simulation["routes"],
            "generator_calls": simulation["generator_calls"],
        },
        "caveats": [
            "The session workload is simulated with a deterministic "
            "prompt-aware stub generator and seeded user-behavior "
            "probabilities; it measures the signal model and gateway hooks, "
            "not real user behavior.",
            "The per-prompt quality proxy is a heuristic aggregate of "
            "implicit signals, not a ground-truth quality score.",
            "Timestamps come from the wall clock; the simulation runs well "
            "within the abandonment timeout, so abandonment is driven by "
            "explicit feedback and session end rather than timeouts.",
        ],
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 10 implicit production signals simulation."
        )
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=24,
        help="number of simulated sessions (default: 24)",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=4,
        help="turns per simulated session (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
        help="max new tokens per simulated request (default: 16)",
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS_PATH,
        help=(
            "path for the results JSON "
            f"(default: {DEFAULT_RESULTS_PATH})"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_implicit_signals_benchmark(
            num_sessions=args.sessions,
            turns_per_session=args.turns,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            results_path=args.results,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote implicit signals results: {args.results}")
    print(
        f"sessions={summary['sessions']} "
        f"requests={summary['requests']} "
        f"retry_rate={summary['retry_rate']:.4f} "
        f"edit_distance_mean={summary['edit_distance_mean']:.4f} "
        f"acceptance_rate={summary['acceptance_rate']:.4f} "
        f"abandonment_rate={summary['abandonment_rate']:.4f} "
        f"escalation_rate={summary['escalation_rate']:.4f} "
        f"quality_proxy={summary['overall_quality_proxy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
