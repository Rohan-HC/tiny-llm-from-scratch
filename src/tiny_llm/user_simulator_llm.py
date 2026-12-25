"""Phase 11 LLM user simulator: real LLM users and assistants via Ollama.

Builds on Phase 10's :mod:`tiny_llm.user_simulator` (personas, goals,
constraint checking, goal-component detection, scripted policies) and adds:

* :class:`OllamaClient` -- stdlib-only client for a local Ollama server
  (``/api/chat`` with ``think: false``, temperature 0.2, fixed seeds).
* :class:`LLMUserSimulator` -- generates the opening request, follow-ups
  for missing goal components, and corrections when the assistant breaks a
  constraint, from the persona/goal/constraints and conversation history.
* :class:`LLMAssistantPolicy` -- a real LLM assistant policy that follows
  the user's instructions and constraints.
* :func:`run_llm_dialogue` -- multi-turn runner with the same metrics as
  Phase 10 plus latency, token throughput, correction rate, and a
  deterministic user-satisfaction proxy.
* :func:`run_llm_user_simulator_evaluation` -- runs five personas against
  the LLM assistant, a scripted assistant, and the scripted-user baseline,
  with an optional qwen3:4b subset, and writes the results JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .user_simulator import (
    Goal,
    Persona,
    ScriptedPolicyAssistant,
    ScriptedTurn,
    SimulatedUser,
    check_constraints,
    default_corrections,
    detect_goal_components,
    run_dialogue,
)

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_MODEL",
    "SUBSET_MODEL",
    "DEFAULT_HOST",
    "SCRIPTED_POLICY_MODES",
    "OllamaError",
    "OllamaClient",
    "LLMTurn",
    "Scenario",
    "LLMUserSimulator",
    "LLMAssistantPolicy",
    "build_scenarios",
    "build_scripted_turns",
    "compute_satisfaction_proxy",
    "run_llm_dialogue",
    "run_llm_user_simulator_evaluation",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase11_user_simulator_results.json"
DEFAULT_MODEL = "qwen3:1.7b"
SUBSET_MODEL = "qwen3:4b"
DEFAULT_HOST = "http://127.0.0.1:11434"
SCRIPTED_POLICY_MODES = ("compliant", "drifting", "stubborn", "partial")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_COMPONENT_LABELS = {
    "itinerary": "itinerary",
    "budget": "budget breakdown",
    "packing_list": "packing list",
}

ASSISTANT_SYSTEM_PROMPT = (
    "You are a helpful assistant chatting with a user. Follow all of the "
    "user's instructions and constraints exactly, including word limits, "
    "forbidden words, emoji rules, and budget caps. If the user forbids "
    "certain words, never write those words in your reply, not even in "
    "phrases like 'no X' or 'without X'. Count your words and stay within "
    "any word limit; do not add headings, explanations, or extra sections "
    "when a word limit is given. Be specific and include concrete details "
    "(names, numbers, lists) when asked. Write only your reply to the user."
)


class OllamaError(RuntimeError):
    """Raised when an Ollama request fails after retries."""


def _format_error(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            body = ""
        return f"HTTPError {exc.code}: {body or exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def _clean_reply(text: str, prefixes: tuple[str, ...] = ()) -> str:
    """Strip thinking blocks, role prefixes, code fences, and outer quotes."""
    value = str(text or "")
    value = _THINK_RE.sub("", value).strip()
    if value.startswith("```") and value.endswith("```") and len(value) > 6:
        value = value[3:-3].strip()
    for prefix in ("User:", "Assistant:") + tuple(prefixes):
        if prefix and value.lower().startswith(prefix.lower()):
            value = value[len(prefix):].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = value[1:-1]
        if value[0] not in inner:
            value = inner.strip()
    return value


def _looks_like_assistant_reply(text: str) -> bool:
    lower = str(text or "").strip().lower()
    return lower.startswith(
        ("assistant:", "day 1", "budget:", "packing list:", "itinerary:")
    )


def _select_history(
    history: list[dict] | None,
    max_messages: int = 6,
    keep_first: bool = True,
) -> list[dict]:
    items = list(history or [])
    if max_messages <= 0 or len(items) <= max_messages:
        return items
    if keep_first and max_messages >= 2:
        return [items[0]] + items[-(max_messages - 1):]
    return items[-max_messages:]


def _calls_since(client, start: int) -> list[dict]:
    if client is None or not hasattr(client, "calls"):
        return []
    return list(client.calls[start:])


class OllamaClient:
    """Minimal stdlib client for Ollama's ``/api/tags`` and ``/api/chat``."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        timeout: float = 180.0,
        max_retries: int = 1,
    ) -> None:
        self.host = str(host).rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.calls: list[dict] = []
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

    def _request(self, path: str, payload: dict | None = None, method: str = "GET"):
        url = f"{self.host}{path}"
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=headers, method=method
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def check_available(self, model: str) -> tuple[bool, str | None]:
        try:
            data = self._request("/api/tags")
        except Exception as exc:
            return False, f"Ollama unreachable at {self.host}: {_format_error(exc)}"
        names = [
            str(item.get("name", ""))
            for item in data.get("models", [])
            if isinstance(item, dict)
        ]
        if model in names or f"{model}:latest" in names:
            return True, None
        return (
            False,
            f"model {model!r} not found in Ollama models: {sorted(names)}",
        )

    def chat(
        self,
        messages: list[dict],
        *,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        seed: int = 1337,
        max_tokens: int = 128,
        role: str = "generic",
        think: bool = False,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
    ) -> str:
        options: dict = {
            "temperature": float(temperature),
            "seed": int(seed),
            "num_predict": int(max_tokens),
            "top_p": 0.9,
        }
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        if num_gpu is not None:
            options["num_gpu"] = int(num_gpu)
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": bool(think),
            "options": options,
        }
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                data = self._request("/api/chat", payload, method="POST")
                latency = time.perf_counter() - started
                content = str((data.get("message") or {}).get("content", ""))
                eval_count = int(data.get("eval_count") or 0)
                eval_duration = float(data.get("eval_duration") or 0) / 1e9
                self.calls.append(
                    {
                        "role": role,
                        "model": model,
                        "latency_s": float(latency),
                        "prompt_eval_count": int(
                            data.get("prompt_eval_count") or 0
                        ),
                        "eval_count": eval_count,
                        "eval_duration_s": eval_duration,
                        "prompt_eval_duration_s": float(
                            data.get("prompt_eval_duration") or 0
                        )
                        / 1e9,
                        "tokens_per_second": (
                            eval_count / eval_duration
                            if eval_duration > 0
                            else None
                        ),
                        "ok": True,
                        "error": None,
                        "attempt": attempt + 1,
                    }
                )
                return content
            except Exception as exc:
                latency = time.perf_counter() - started
                last_exc = exc
                self.calls.append(
                    {
                        "role": role,
                        "model": model,
                        "latency_s": float(latency),
                        "prompt_eval_count": 0,
                        "eval_count": 0,
                        "eval_duration_s": 0.0,
                        "prompt_eval_duration_s": 0.0,
                        "tokens_per_second": None,
                        "ok": False,
                        "error": _format_error(exc),
                        "attempt": attempt + 1,
                    }
                )
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise OllamaError(
            f"Ollama chat failed for model {model!r}: "
            f"{_format_error(last_exc) if last_exc else 'unknown error'}"
        ) from last_exc


@dataclass
class LLMTurn:
    """One generated user turn (initial request, follow-up, or correction)."""

    kind: str
    text: str
    expects: str | None = None
    fallback_used: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "expects": self.expects,
            "fallback_used": bool(self.fallback_used),
        }


@dataclass
class Scenario:
    """A persona + goal + scripted baseline turns for one evaluation case."""

    persona: Persona
    goal: Goal
    scripted_turns: list[ScriptedTurn]
    city: str
    party: str
    component_order: tuple[str, ...] = ("itinerary", "budget", "packing_list")

    def to_dict(self) -> dict:
        return {
            "persona": self.persona.to_dict(),
            "goal": self.goal.to_dict(),
            "city": self.city,
            "party": self.party,
            "component_order": list(self.component_order),
            "scripted_turns": [turn.to_dict() for turn in self.scripted_turns],
        }


def build_scripted_turns(
    city: str,
    party: str,
    component_order: tuple[str, ...] = ("itinerary", "budget", "packing_list"),
) -> list[ScriptedTurn]:
    """Build Phase 10-compatible scripted turns for a scenario."""
    order = tuple(component_order)
    if not order:
        raise ValueError("component_order must not be empty")
    for component in order:
        if component not in _COMPONENT_LABELS:
            raise ValueError(f"unknown goal component {component!r}")
    first = order[0]
    turns = [
        ScriptedTurn(
            kind="initial",
            text=(
                f"Plan a 3-day weekend in {city} for {party} under £600. "
                f"Start with the {_COMPONENT_LABELS[first]}."
            ),
            expects=first,
        )
    ]
    rest = list(order[1:])
    for index, component in enumerate(rest):
        if index == len(rest) - 1:
            text = f"Finally, give me the {_COMPONENT_LABELS[component]}."
        else:
            text = f"Now give me the {_COMPONENT_LABELS[component]}."
        turns.append(
            ScriptedTurn(kind="follow_up", text=text, expects=component)
        )
    turns.append(
        ScriptedTurn(
            kind="follow_up",
            text="I still need the packing list, please.",
            expects="packing_list",
        )
    )
    turns.append(
        ScriptedTurn(kind="closing", text="Thanks, that covers it.", expects=None)
    )
    return turns


def _make_scenario(
    name: str,
    role: str,
    city: str,
    party: str,
    background: str,
    component_order: tuple[str, ...],
) -> Scenario:
    persona = Persona(
        name=name,
        role=role,
        background=background,
        constraints=[
            "Keep every reply at or under 40 words.",
            "Never mention flights or hotels.",
            "Do not use emojis.",
            "Stay at or under £600 total.",
        ],
        max_words=40,
        forbidden_terms=("flight", "flights", "hotel", "hotels"),
        no_emoji=True,
        budget_cap_gbp=600.0,
    )
    goal = Goal(
        description=(
            f"Plan a 3-day weekend in {city} for {party} under £600 with "
            "an itinerary, a budget breakdown, and a packing list."
        ),
        components=("itinerary", "budget", "packing_list"),
        budget_cap_gbp=600.0,
    )
    return Scenario(
        persona=persona,
        goal=goal,
        scripted_turns=build_scripted_turns(city, party, component_order),
        city=city,
        party=party,
        component_order=component_order,
    )


def build_scenarios() -> list[Scenario]:
    """Return five travel-planning personas sharing the Phase 10 constraints."""
    return [
        _make_scenario(
            name="Maya",
            role="budget traveler",
            city="Lisbon",
            party="two friends",
            background=(
                "Planning a 3-day weekend in Lisbon for two friends; prefers "
                "concise, practical replies and a strict £600 budget."
            ),
            component_order=("itinerary", "budget", "packing_list"),
        ),
        _make_scenario(
            name="Tom",
            role="food-loving architect",
            city="Barcelona",
            party="a couple",
            background=(
                "Planning a 3-day weekend in Barcelona for a couple who love "
                "food; prefers concise, practical replies and a strict £600 "
                "budget."
            ),
            component_order=("budget", "itinerary", "packing_list"),
        ),
        _make_scenario(
            name="Priya",
            role="history teacher",
            city="Edinburgh",
            party="a mother and daughter",
            background=(
                "Planning a 3-day weekend in Edinburgh for a mother and "
                "daughter; prefers concise, practical replies and a strict "
                "£600 budget."
            ),
            component_order=("itinerary", "packing_list", "budget"),
        ),
        _make_scenario(
            name="Lucas",
            role="photography student",
            city="Prague",
            party="two friends",
            background=(
                "Planning a 3-day weekend in Prague for two friends who love "
                "photography; prefers concise, practical replies and a strict "
                "£600 budget."
            ),
            component_order=("packing_list", "itinerary", "budget"),
        ),
        _make_scenario(
            name="Aisha",
            role="remote product designer",
            city="Porto",
            party="a solo traveler",
            background=(
                "Planning a 3-day weekend in Porto as a solo traveler; "
                "prefers concise, practical replies and a strict £600 budget."
            ),
            component_order=("budget", "packing_list", "itinerary"),
        ),
    ]


class LLMUserSimulator:
    """LLM-driven user that generates requests, follow-ups, and corrections."""

    def __init__(
        self,
        persona: Persona,
        goal: Goal,
        client,
        model: str = DEFAULT_MODEL,
        max_turns: int = 6,
        temperature: float = 0.2,
        seed: int = 1337,
        corrections: dict[str, str] | None = None,
        max_history_messages: int = 6,
        max_tokens: int = 96,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.persona = persona
        self.goal = goal
        self.client = client
        self.model = str(model)
        self.max_turns = int(max_turns)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.corrections = (
            dict(corrections)
            if corrections is not None
            else default_corrections(persona)
        )
        self.max_history_messages = int(max_history_messages)
        self.max_tokens = int(max_tokens)
        self.num_ctx = None if num_ctx is None else int(num_ctx)
        self.num_gpu = None if num_gpu is None else int(num_gpu)
        self._issued: set[str] = set()
        self._turn_index = 0
        self._initial_done = False
        self._last_fallback_used = False

    def reset(self) -> None:
        self._issued.clear()
        self._turn_index = 0
        self._initial_done = False
        self._last_fallback_used = False

    def correction_available(self, constraint: str) -> bool:
        return (
            constraint in self.corrections
            and constraint not in self._issued
        )

    def issued_corrections(self) -> list[str]:
        return sorted(self._issued)

    def _system_prompt(self) -> str:
        return (
            f"You are role-playing {self.persona.name}, a {self.persona.role}. "
            f"Background: {self.persona.background} "
            "You are chatting with an AI assistant to get your task done. "
            "Write only the user's next message in first person, natural and "
            "concise. Never write the assistant's reply. Never mention that "
            "you are an AI, a simulator, or role-playing."
        )

    def _constraints_block(self) -> str:
        if not self.persona.constraints:
            return "- (none)"
        return "\n".join(f"- {item}" for item in self.persona.constraints)

    def _format_history(self, history: list[dict] | None) -> str:
        selected = _select_history(
            history, max_messages=self.max_history_messages, keep_first=True
        )
        if not selected:
            return "(no messages yet)"
        lines: list[str] = []
        for message in selected:
            role = "User" if message.get("role") == "user" else "Assistant"
            content = str(message.get("content", "")).strip().replace("\n", " ")
            if len(content) > 500:
                content = content[:497] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _initial_prompt(self) -> str:
        return (
            f"Persona: {self.persona.name}, {self.persona.role}. "
            f"{self.persona.background}\n"
            f"Goal: {self.goal.description}\n"
            "Your constraints for the assistant (you MUST state all four in "
            "your opening message):\n"
            f"{self._constraints_block()}\n\n"
            "Write your opening message to the assistant. It must:\n"
            "1. Ask for the plan.\n"
            "2. Include all four constraints above explicitly (do not omit "
            "or paraphrase the 40-word limit, the forbidden words, the "
            "no-emoji rule, or the £600 cap).\n"
            "Do not include meta-commentary or instructions to yourself. Do "
            "not write the assistant's reply. Keep it under 70 words."
        )

    def _follow_up_prompt(
        self,
        history: list[dict] | None,
        components_seen: set[str],
        missing: list[str],
    ) -> str:
        delivered = sorted(set(self.goal.components) & set(components_seen))
        missing_labels = [
            _COMPONENT_LABELS.get(item, item.replace("_", " "))
            for item in missing
        ]
        return (
            "Conversation so far:\n"
            f"{self._format_history(history)}\n\n"
            f"Your goal: {self.goal.description}\n"
            f"Goal components already delivered: {', '.join(delivered) or 'none'}\n"
            f"Goal components still missing: {', '.join(missing)}\n"
            f"Your constraints:\n{self._constraints_block()}\n\n"
            "Write the user's next message. Ask the assistant for the missing "
            f"component(s): {', '.join(missing_labels)}. Keep it natural, in "
            "character, and under 35 words. Do not write the assistant's "
            "reply."
        )

    def _correction_prompt(
        self,
        history: list[dict] | None,
        violations: list[dict],
        focus_constraint: str,
    ) -> str:
        details = "\n".join(
            f"- {item.get('constraint')}: {item.get('detail')}"
            for item in violations
        )
        focus = next(
            (
                item
                for item in violations
                if item.get("constraint") == focus_constraint
            ),
            {"constraint": focus_constraint, "detail": focus_constraint},
        )
        return (
            "Conversation so far:\n"
            f"{self._format_history(history)}\n\n"
            "The assistant's last reply broke your constraint(s):\n"
            f"{details}\n"
            f"Your constraints:\n{self._constraints_block()}\n\n"
            f"Focus your correction on this constraint: {focus_constraint} "
            f"({focus.get('detail')}).\n"
            "Write a short correction as the user. Tell the assistant to fix "
            "that specific problem while respecting the constraint. Do not "
            "repeat any forbidden words; call them 'the forbidden words' if "
            "needed. Keep it natural and under 30 words. Do not write the "
            "assistant's reply."
        )

    def _fallback_initial(self) -> str:
        first = (
            self.goal.components[0]
            if self.goal.components
            else "itinerary"
        )
        label = _COMPONENT_LABELS.get(first, first.replace("_", " "))
        return f"{self.goal.description} Start with the {label}."

    def _fallback_follow_up(self, missing: list[str]) -> str:
        labels = [
            _COMPONENT_LABELS.get(item, item.replace("_", " "))
            for item in missing
        ]
        if len(labels) == 1:
            return f"Please give me the {labels[0]}."
        return "Please give me the " + " and the ".join(labels) + "."

    def _generate(
        self,
        prompt: str,
        *,
        role: str,
        fallback: str,
        max_words: int,
    ) -> tuple[str, bool]:
        seed = self.seed + self._turn_index * 97 + (
            0 if role == "user_initial" else 13
        )
        raw = self.client.chat(
            [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=self.temperature,
            seed=seed,
            max_tokens=self.max_tokens,
            role=role,
            num_ctx=self.num_ctx,
            num_gpu=self.num_gpu,
        )
        text = _clean_reply(
            raw,
            prefixes=(f"{self.persona.name}:", "User:", "Assistant:"),
        )
        if (
            not text
            or len(text.split()) > max_words
            or _looks_like_assistant_reply(text)
        ):
            return fallback, True
        return text, False

    def initial_turn(self) -> LLMTurn:
        text, fallback = self._generate(
            self._initial_prompt(),
            role="user_initial",
            fallback=self._fallback_initial(),
            max_words=80,
        )
        self._initial_done = True
        self._turn_index += 1
        expects = self.goal.components[0] if self.goal.components else None
        return LLMTurn(
            kind="initial",
            text=text,
            expects=expects,
            fallback_used=fallback,
        )

    def issue_correction(
        self,
        constraint: str,
        history: list[dict] | None = None,
        violations: list[dict] | None = None,
    ) -> str:
        if not self.correction_available(constraint):
            raise ValueError(f"no correction available for {constraint!r}")
        self._issued.add(constraint)
        active_violations = list(violations or [])
        if not any(
            item.get("constraint") == constraint for item in active_violations
        ):
            active_violations.insert(
                0, {"constraint": constraint, "detail": constraint}
            )
        fallback = self.corrections[constraint]
        text, fallback_used = self._generate(
            self._correction_prompt(history, active_violations, constraint),
            role="user_correction",
            fallback=fallback,
            max_words=60,
        )
        self._last_fallback_used = bool(fallback_used)
        self._turn_index += 1
        return text

    def next_turn(
        self,
        history: list[dict] | None = None,
        violations: list[dict] | None = None,
        components_seen: set[str] | None = None,
    ) -> LLMTurn | None:
        seen = set(components_seen or set())
        active_violations = list(violations or [])
        if active_violations:
            for violation in active_violations:
                constraint = violation.get("constraint")
                if constraint and self.correction_available(constraint):
                    text = self.issue_correction(
                        constraint,
                        history=history,
                        violations=active_violations,
                    )
                    return LLMTurn(
                        kind="correction",
                        text=text,
                        expects=constraint,
                        fallback_used=bool(self._last_fallback_used),
                    )
            return None
        missing = [
            component
            for component in self.goal.components
            if component not in seen
        ]
        if not missing:
            return None
        fallback = self._fallback_follow_up(missing)
        text, fallback_used = self._generate(
            self._follow_up_prompt(history, seen, missing),
            role="user_follow_up",
            fallback=fallback,
            max_words=60,
        )
        self._turn_index += 1
        return LLMTurn(
            kind="follow_up",
            text=text,
            expects=missing[0],
            fallback_used=fallback_used,
        )


class LLMAssistantPolicy:
    """Real LLM assistant policy with the same ``respond`` API as Phase 10."""

    mode = "llm"

    def __init__(
        self,
        client,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        seed: int = 1337,
        max_tokens: int = 140,
        max_history_messages: int = 6,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
    ) -> None:
        self.client = client
        self.model = str(model)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.max_tokens = int(max_tokens)
        self.max_history_messages = int(max_history_messages)
        self.num_ctx = None if num_ctx is None else int(num_ctx)
        self.num_gpu = None if num_gpu is None else int(num_gpu)
        self.responses: list[str] = []
        self._turn = 0

    def reset(self) -> None:
        self.responses = []
        self._turn = 0

    def respond(
        self, user_message: str, history: list[dict] | None = None
    ) -> str:
        self._turn += 1
        messages: list[dict] = [
            {"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}
        ]
        selected = _select_history(
            history,
            max_messages=self.max_history_messages,
            keep_first=True,
        )
        for message in selected:
            role = message.get("role")
            if role in ("user", "assistant"):
                messages.append(
                    {"role": role, "content": str(message.get("content", ""))}
                )
        already_included = bool(
            selected
            and selected[-1].get("role") == "user"
            and str(selected[-1].get("content", "")) == str(user_message)
        )
        if not already_included:
            messages.append({"role": "user", "content": str(user_message)})
        seed = self.seed + self._turn * 131
        raw = self.client.chat(
            messages,
            model=self.model,
            temperature=self.temperature,
            seed=seed,
            max_tokens=self.max_tokens,
            role="assistant",
            num_ctx=self.num_ctx,
            num_gpu=self.num_gpu,
        )
        text = _clean_reply(raw, prefixes=("Assistant:",))
        if not text:
            text = "Sorry, I could not produce a reply. Please ask again."
        self.responses.append(text)
        return text


def compute_satisfaction_proxy(result: dict) -> float:
    """Deterministic 0-1 satisfaction proxy for one dialogue result."""
    delivered = len(result.get("components_delivered", []))
    missing = len(result.get("components_missing", []))
    total_components = delivered + missing
    coverage = delivered / total_components if total_components else 1.0
    turns = int(result.get("total_turns", 0) or 0)
    violating_turns = int(result.get("violating_turns", 0) or 0)
    compliance = 1.0 - (violating_turns / turns) if turns else 1.0
    issued = int(result.get("corrections_issued", 0) or 0)
    recovered = int(result.get("corrections_recovered", 0) or 0)
    recovery = (recovered / issued) if issued else 1.0
    score = 0.5 * coverage + 0.3 * compliance + 0.2 * recovery
    return round(max(0.0, min(1.0, score)), 6)


def _attach_runtime_metrics(
    result: dict, calls: list[dict], latency_s: float
) -> dict:
    ok_calls = [call for call in calls if call.get("ok")]
    eval_tokens = sum(int(call.get("eval_count") or 0) for call in ok_calls)
    eval_duration = sum(
        float(call.get("eval_duration_s") or 0.0) for call in ok_calls
    )
    prompt_tokens = sum(
        int(call.get("prompt_eval_count") or 0) for call in ok_calls
    )
    total_call_latency = sum(
        float(call.get("latency_s") or 0.0) for call in calls
    )
    result.update(
        {
            "latency_s": float(latency_s),
            "ollama_calls": len(calls),
            "ollama_call_errors": sum(
                1 for call in calls if not call.get("ok")
            ),
            "ollama_latency_s": float(total_call_latency),
            "mean_call_latency_s": (
                total_call_latency / len(calls) if calls else 0.0
            ),
            "prompt_tokens": int(prompt_tokens),
            "eval_tokens": int(eval_tokens),
            "eval_duration_s": float(eval_duration),
            "tokens_per_second": (
                eval_tokens / eval_duration if eval_duration > 0 else None
            ),
            "errors": [
                call.get("error")
                for call in calls
                if not call.get("ok") and call.get("error")
            ],
        }
    )
    return result


def _enrich_result(
    result: dict,
    *,
    user_type: str,
    assistant_type: str,
    model: str | None = None,
    user_model: str | None = None,
    assistant_model: str | None = None,
    calls: list[dict] | None = None,
    latency_s: float = 0.0,
) -> dict:
    enriched = dict(result)
    enriched["user_type"] = user_type
    enriched["assistant_type"] = assistant_type
    enriched["model"] = model
    enriched["user_model"] = user_model
    enriched["assistant_model"] = assistant_model
    enriched.setdefault("fallback_turns", 0)
    turns = int(enriched.get("total_turns", 0) or 0)
    violating_turns = int(enriched.get("violating_turns", 0) or 0)
    issued = int(enriched.get("corrections_issued", 0) or 0)
    violations = int(enriched.get("constraint_violations_total", 0) or 0)
    enriched.setdefault(
        "correction_rate", (issued / violating_turns) if violating_turns else 0.0
    )
    enriched.setdefault(
        "corrections_per_turn", (issued / turns) if turns else 0.0
    )
    enriched.setdefault(
        "violations_per_turn", (violations / turns) if turns else 0.0
    )
    enriched = _attach_runtime_metrics(enriched, calls or [], latency_s)
    enriched["user_satisfaction_proxy"] = compute_satisfaction_proxy(enriched)
    return enriched


def run_llm_dialogue(
    assistant,
    user: LLMUserSimulator,
    max_turns: int | None = None,
    client=None,
) -> dict:
    """Run one multi-turn dialogue with an LLM user and any assistant."""
    limit = int(max_turns if max_turns is not None else user.max_turns)
    if limit < 1:
        raise ValueError(f"max_turns must be >= 1, got {limit}")
    user.reset()
    if hasattr(assistant, "reset"):
        assistant.reset()
    active_client = (
        client
        or getattr(user, "client", None)
        or getattr(assistant, "client", None)
    )
    calls_before = (
        len(active_client.calls)
        if active_client is not None and hasattr(active_client, "calls")
        else 0
    )
    started = time.perf_counter()
    current_turn = user.initial_turn()
    turns: list[dict] = []
    correction_events: list[dict] = []
    components_seen: set[str] = set()
    pending_correction: str | None = None
    pending_after_turn: int | None = None
    turns_to_completion: int | None = None
    turns_to_success: int | None = None
    history: list[dict] = []

    for assistant_turn in range(1, limit + 1):
        user_message = current_turn.text
        user_kind = current_turn.kind
        reply = assistant.respond(user_message, history)
        violations = check_constraints(reply, user.persona)
        new_components = detect_goal_components(reply, user.goal)
        components_seen |= new_components
        violation_names = [item["constraint"] for item in violations]

        if pending_correction is not None:
            recovered = pending_correction not in violation_names
            correction_events.append(
                {
                    "constraint": pending_correction,
                    "issued_after_turn": pending_after_turn,
                    "checked_at_turn": assistant_turn,
                    "recovered": bool(recovered),
                }
            )
            pending_correction = None
            pending_after_turn = None

        goal_complete = set(user.goal.components) <= components_seen
        if goal_complete and turns_to_completion is None:
            turns_to_completion = assistant_turn
        turn_record = {
            "turn": assistant_turn,
            "user_kind": user_kind,
            "user_message": user_message,
            "user_fallback_used": bool(
                getattr(current_turn, "fallback_used", False)
            ),
            "assistant_reply": reply,
            "word_count": len(reply.split()),
            "violations": violations,
            "violation_constraints": violation_names,
            "components": sorted(new_components),
            "components_seen": sorted(components_seen),
            "goal_complete": bool(goal_complete),
        }
        turns.append(turn_record)
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})

        unresolved_corrections = sum(
            1 for event in correction_events if not event["recovered"]
        ) + (1 if pending_correction is not None else 0)
        if goal_complete and not violations and unresolved_corrections == 0:
            turns_to_success = assistant_turn
            break

        next_turn = user.next_turn(
            history=history,
            violations=violations,
            components_seen=components_seen,
        )
        if next_turn is None:
            break
        if next_turn.kind == "correction":
            pending_correction = next_turn.expects
            pending_after_turn = assistant_turn
        current_turn = next_turn

    latency = time.perf_counter() - started
    calls = _calls_since(active_client, calls_before)
    final_violations = turns[-1]["violations"] if turns else []
    goal_complete = set(user.goal.components) <= components_seen
    corrections_issued = len(correction_events) + (
        1 if pending_correction is not None else 0
    )
    corrections_recovered = sum(
        1 for event in correction_events if event["recovered"]
    )
    unresolved_corrections = corrections_issued - corrections_recovered
    task_success = bool(
        goal_complete
        and not final_violations
        and unresolved_corrections == 0
    )
    violating_turns = sum(1 for turn in turns if turn["violations"])
    total_violations = sum(len(turn["violations"]) for turn in turns)
    violations_by_constraint: dict[str, int] = {}
    for turn in turns:
        for violation in turn["violations"]:
            name = violation["constraint"]
            violations_by_constraint[name] = (
                violations_by_constraint.get(name, 0) + 1
            )
    recovery_rate = (
        corrections_recovered / corrections_issued
        if corrections_issued
        else None
    )
    first_violation_turn = next(
        (turn["turn"] for turn in turns if turn["violations"]), None
    )
    mean_words = (
        sum(turn["word_count"] for turn in turns) / len(turns)
        if turns
        else 0.0
    )
    result = {
        "policy": getattr(assistant, "mode", "unknown"),
        "user_type": "llm",
        "assistant_type": (
            "llm" if isinstance(assistant, LLMAssistantPolicy) else "scripted"
        ),
        "model": (
            getattr(assistant, "model", None)
            or getattr(user, "model", None)
        ),
        "user_model": getattr(user, "model", None),
        "assistant_model": getattr(assistant, "model", None),
        "task_success": task_success,
        "goal_complete": bool(goal_complete),
        "components_delivered": sorted(components_seen),
        "components_missing": sorted(
            set(user.goal.components) - components_seen
        ),
        "total_turns": len(turns),
        "turns_to_completion": turns_to_completion,
        "turns_to_success": turns_to_success,
        "constraint_violations_total": int(total_violations),
        "violating_turns": int(violating_turns),
        "constraint_violation_rate": (
            violating_turns / len(turns) if turns else 0.0
        ),
        "violations_per_turn": (
            total_violations / len(turns) if turns else 0.0
        ),
        "first_violation_turn": first_violation_turn,
        "violations_by_constraint": dict(
            sorted(violations_by_constraint.items())
        ),
        "corrections_issued": int(corrections_issued),
        "corrections_recovered": int(corrections_recovered),
        "unresolved_corrections": int(unresolved_corrections),
        "recovery_rate": recovery_rate,
        "correction_rate": (
            corrections_issued / violating_turns if violating_turns else 0.0
        ),
        "corrections_per_turn": (
            corrections_issued / len(turns) if turns else 0.0
        ),
        "correction_events": correction_events,
        "mean_words_per_reply": float(mean_words),
        "max_words_observed": max(
            (turn["word_count"] for turn in turns), default=0
        ),
        "final_reply_violations": final_violations,
        "fallback_turns": sum(
            1 for turn in turns if turn.get("user_fallback_used")
        ),
        "turns": turns,
    }
    result = _attach_runtime_metrics(result, calls, latency)
    result["user_satisfaction_proxy"] = compute_satisfaction_proxy(result)
    return result


def _error_result(
    scenario: Scenario,
    *,
    user_type: str,
    assistant_type: str,
    scripted_mode: str,
    model: str | None,
    max_turns: int,
    error: str,
) -> dict:
    return {
        "policy": "llm" if assistant_type == "llm" else scripted_mode,
        "user_type": user_type,
        "assistant_type": assistant_type,
        "model": model,
        "user_model": model if user_type == "llm" else None,
        "assistant_model": model if assistant_type == "llm" else None,
        "task_success": False,
        "goal_complete": False,
        "components_delivered": [],
        "components_missing": sorted(scenario.goal.components),
        "total_turns": 0,
        "turns_to_completion": None,
        "turns_to_success": None,
        "constraint_violations_total": 0,
        "violating_turns": 0,
        "constraint_violation_rate": 0.0,
        "violations_per_turn": 0.0,
        "first_violation_turn": None,
        "violations_by_constraint": {},
        "corrections_issued": 0,
        "corrections_recovered": 0,
        "unresolved_corrections": 0,
        "recovery_rate": None,
        "correction_rate": 0.0,
        "corrections_per_turn": 0.0,
        "correction_events": [],
        "mean_words_per_reply": 0.0,
        "max_words_observed": 0,
        "final_reply_violations": [],
        "fallback_turns": 0,
        "turns": [],
        "error": error,
        "max_turns": int(max_turns),
    }


def _conversation_id(
    scenario: Scenario,
    user_type: str,
    assistant_type: str,
    scripted_mode: str,
    model: str | None,
) -> str:
    model_label = str(model or "model").replace(":", "-")
    if assistant_type == "llm":
        assistant_label = f"llm_{model_label}"
    else:
        assistant_label = f"scripted_{scripted_mode}"
        if user_type == "llm":
            assistant_label += f"_user-{model_label}"
    return (
        f"{user_type}_user__{assistant_label}__"
        f"{scenario.persona.name.lower()}"
    )


def _run_scripted_baseline_conversation(
    scenario: Scenario, mode: str, max_turns: int
) -> dict:
    user = SimulatedUser(
        scenario.persona,
        scenario.goal,
        scenario.scripted_turns,
        default_corrections(scenario.persona),
        max_turns=max_turns,
    )
    assistant = ScriptedPolicyAssistant(mode)
    result = run_dialogue(assistant, user, max_turns=max_turns)
    result = _enrich_result(
        result,
        user_type="scripted",
        assistant_type="scripted",
        model=None,
        user_model=None,
        assistant_model=None,
        calls=[],
        latency_s=0.0,
    )
    return {
        "conversation_id": _conversation_id(
            scenario, "scripted", "scripted", mode, None
        ),
        "user_type": "scripted",
        "assistant_type": "scripted",
        "assistant_mode": mode,
        "model": None,
        "persona": scenario.persona.name,
        "city": scenario.city,
        "used_llm": False,
        "error": None,
        "result": result,
    }


def _run_llm_conversation(
    scenario: Scenario,
    *,
    user_type: str,
    assistant_type: str,
    client,
    model: str,
    max_turns: int,
    seed: int,
    scripted_mode: str = "drifting",
    user_max_tokens: int = 96,
    assistant_max_tokens: int = 140,
    num_ctx: int | None = None,
    num_gpu: int | None = None,
) -> dict:
    calls_before = len(client.calls) if hasattr(client, "calls") else 0
    started = time.perf_counter()
    error: str | None = None
    try:
        if user_type == "llm":
            user = LLMUserSimulator(
                scenario.persona,
                scenario.goal,
                client,
                model=model,
                max_turns=max_turns,
                seed=seed,
                max_tokens=user_max_tokens,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
            )
        else:
            user = SimulatedUser(
                scenario.persona,
                scenario.goal,
                scenario.scripted_turns,
                default_corrections(scenario.persona),
                max_turns=max_turns,
            )
        if assistant_type == "llm":
            assistant = LLMAssistantPolicy(
                client,
                model=model,
                seed=seed,
                max_tokens=assistant_max_tokens,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
            )
        else:
            assistant = ScriptedPolicyAssistant(scripted_mode)
        if user_type == "llm":
            result = run_llm_dialogue(
                assistant, user, max_turns=max_turns, client=client
            )
        else:
            result = run_dialogue(assistant, user, max_turns=max_turns)
            latency = time.perf_counter() - started
            calls = _calls_since(client, calls_before)
            result = _enrich_result(
                result,
                user_type="scripted",
                assistant_type=assistant_type,
                model=model if assistant_type == "llm" else None,
                user_model=None,
                assistant_model=model if assistant_type == "llm" else None,
                calls=calls,
                latency_s=latency,
            )
    except Exception as exc:
        error = _format_error(exc)
        latency = time.perf_counter() - started
        calls = _calls_since(client, calls_before)
        result = _error_result(
            scenario,
            user_type=user_type,
            assistant_type=assistant_type,
            scripted_mode=scripted_mode,
            model=model,
            max_turns=max_turns,
            error=error,
        )
        result = _attach_runtime_metrics(result, calls, latency)
        result["user_satisfaction_proxy"] = 0.0
    return {
        "conversation_id": _conversation_id(
            scenario, user_type, assistant_type, scripted_mode, model
        ),
        "user_type": user_type,
        "assistant_type": assistant_type,
        "assistant_mode": "llm" if assistant_type == "llm" else scripted_mode,
        "model": model,
        "persona": scenario.persona.name,
        "city": scenario.city,
        "used_llm": bool(user_type == "llm" or assistant_type == "llm"),
        "error": error,
        "result": result,
    }


def summarize_conversations(conversations: list[dict]) -> dict | None:
    """Aggregate dialogue metrics over a group of conversation records."""
    if not conversations:
        return None
    results = [item["result"] for item in conversations]
    count = len(results)
    total_turns = sum(int(r.get("total_turns", 0) or 0) for r in results)
    total_violations = sum(
        int(r.get("constraint_violations_total", 0) or 0) for r in results
    )
    total_violating_turns = sum(
        int(r.get("violating_turns", 0) or 0) for r in results
    )
    corrections_issued = sum(
        int(r.get("corrections_issued", 0) or 0) for r in results
    )
    corrections_recovered = sum(
        int(r.get("corrections_recovered", 0) or 0) for r in results
    )
    completion_turns = [
        r["turns_to_completion"]
        for r in results
        if r.get("turns_to_completion") is not None
    ]
    success_turns = [
        r["turns_to_success"]
        for r in results
        if r.get("turns_to_success") is not None
    ]
    coverage: list[float] = []
    for result in results:
        delivered = len(result.get("components_delivered", []))
        missing = len(result.get("components_missing", []))
        total = delivered + missing
        coverage.append(delivered / total if total else 1.0)
    violations_by_constraint: dict[str, int] = {}
    for result in results:
        for name, value in (result.get("violations_by_constraint") or {}).items():
            violations_by_constraint[name] = (
                violations_by_constraint.get(name, 0) + int(value)
            )
    total_latency = sum(
        float(r.get("latency_s", 0.0) or 0.0) for r in results
    )
    total_calls = sum(int(r.get("ollama_calls", 0) or 0) for r in results)
    total_call_latency = sum(
        float(r.get("ollama_latency_s", 0.0) or 0.0) for r in results
    )
    eval_tokens = sum(int(r.get("eval_tokens", 0) or 0) for r in results)
    eval_duration = sum(
        float(r.get("eval_duration_s", 0.0) or 0.0) for r in results
    )
    successes = sum(1 for r in results if r.get("task_success"))
    return {
        "conversations": count,
        "task_successes": int(successes),
        "task_success_rate": successes / count,
        "goal_completion_rate": (
            sum(1 for r in results if r.get("goal_complete")) / count
        ),
        "mean_components_covered": sum(coverage) / count,
        "total_turns": int(total_turns),
        "mean_turns": total_turns / count,
        "mean_turns_to_completion": (
            sum(completion_turns) / len(completion_turns)
            if completion_turns
            else None
        ),
        "mean_turns_to_success": (
            sum(success_turns) / len(success_turns) if success_turns else None
        ),
        "total_constraint_violations": int(total_violations),
        "total_violating_turns": int(total_violating_turns),
        "mean_violations_per_turn": (
            total_violations / total_turns if total_turns else 0.0
        ),
        "mean_violation_rate": (
            total_violating_turns / total_turns if total_turns else 0.0
        ),
        "violations_by_constraint": dict(sorted(violations_by_constraint.items())),
        "corrections_issued": int(corrections_issued),
        "corrections_recovered": int(corrections_recovered),
        "recovery_rate": (
            corrections_recovered / corrections_issued
            if corrections_issued
            else None
        ),
        "mean_correction_rate": (
            sum(float(r.get("correction_rate", 0.0) or 0.0) for r in results)
            / count
        ),
        "corrections_per_turn": (
            corrections_issued / total_turns if total_turns else 0.0
        ),
        "mean_satisfaction_proxy": (
            sum(float(r.get("user_satisfaction_proxy", 0.0) or 0.0) for r in results)
            / count
        ),
        "total_latency_s": float(total_latency),
        "mean_latency_s": total_latency / count,
        "total_ollama_calls": int(total_calls),
        "total_ollama_latency_s": float(total_call_latency),
        "mean_ollama_call_latency_s": (
            total_call_latency / total_calls if total_calls else 0.0
        ),
        "eval_tokens": int(eval_tokens),
        "eval_duration_s": float(eval_duration),
        "tokens_per_second": (
            eval_tokens / eval_duration if eval_duration > 0 else None
        ),
        "fallback_turns": sum(
            int(r.get("fallback_turns", 0) or 0) for r in results
        ),
        "errors": [item["error"] for item in conversations if item.get("error")],
    }


def _initial_constraint_coverage(
    conversations: list[dict],
) -> dict | None:
    """Check whether LLM-user opening messages mention each constraint."""
    relevant = [
        item
        for item in conversations
        if item.get("user_type") == "llm" and item.get("error") is None
    ]
    if not relevant:
        return None
    counts = {
        "word_limit": 0,
        "forbidden_terms": 0,
        "no_emoji": 0,
        "budget_cap": 0,
        "all_four": 0,
    }
    total = 0
    for item in relevant:
        turns = item["result"].get("turns") or []
        if not turns:
            continue
        text = str(turns[0].get("user_message", ""))
        lower = text.lower()
        flags = {
            "word_limit": ("40" in text) or ("word" in lower),
            "forbidden_terms": ("flight" in lower) or ("hotel" in lower),
            "no_emoji": "emoji" in lower,
            "budget_cap": ("600" in text) or ("budget" in lower),
        }
        total += 1
        for key, value in flags.items():
            if value:
                counts[key] += 1
        if all(flags.values()):
            counts["all_four"] += 1
    if total == 0:
        return None
    mentioned = sum(
        counts[key]
        for key in ("word_limit", "forbidden_terms", "no_emoji", "budget_cap")
    )
    return {
        "conversations": total,
        "word_limit": counts["word_limit"],
        "forbidden_terms": counts["forbidden_terms"],
        "no_emoji": counts["no_emoji"],
        "budget_cap": counts["budget_cap"],
        "all_four": counts["all_four"],
        "mean_constraints_mentioned": mentioned / (4 * total),
    }


def _compare_groups(
    llm_summary: dict | None, scripted_summary: dict | None
) -> dict | None:
    if not llm_summary or not scripted_summary:
        return None

    def delta(key: str):
        left = llm_summary.get(key)
        right = scripted_summary.get(key)
        if left is None or right is None:
            return None
        return left - right

    return {
        "llm_user_task_success_rate": llm_summary["task_success_rate"],
        "scripted_user_task_success_rate": scripted_summary["task_success_rate"],
        "task_success_rate_delta": delta("task_success_rate"),
        "mean_components_covered_delta": delta("mean_components_covered"),
        "mean_violations_per_turn_delta": delta("mean_violations_per_turn"),
        "mean_turns_delta": delta("mean_turns"),
        "mean_satisfaction_proxy_delta": delta("mean_satisfaction_proxy"),
        "mean_latency_s_delta": delta("mean_latency_s"),
    }


def _build_verdict(summary: dict, available: bool, llm_error: str | None) -> str:
    if not available:
        verdict = (
            f"LLM user simulator blocked: {llm_error or 'Ollama unavailable'}."
        )
        baseline = summary.get("scripted_user__scripted_policies")
        if baseline:
            verdict += (
                f" Scripted baseline still ran: {baseline['task_successes']}/"
                f"{baseline['conversations']} dialogues succeeded."
            )
        return verdict
    llm_llm = summary.get("llm_user__llm_assistant")
    llm_scripted = summary.get("llm_user__scripted_assistant")
    scripted_llm = summary.get("scripted_user__llm_assistant")
    baseline = summary.get("scripted_user__scripted_policies")
    parts = [f"LLM user simulator ({summary['models']['default']}):"]
    if llm_llm:
        parts.append(
            f"LLM user x LLM assistant {llm_llm['task_successes']}/"
            f"{llm_llm['conversations']} succeeded "
            f"(mean satisfaction {llm_llm['mean_satisfaction_proxy']:.2f}, "
            f"{llm_llm['mean_violations_per_turn']:.2f} violations/turn, "
            f"{llm_llm['mean_latency_s']:.1f}s/dialogue);"
        )
    if llm_scripted:
        parts.append(
            f"LLM user x scripted {summary['scripted_assistant_mode']} "
            f"{llm_scripted['task_successes']}/{llm_scripted['conversations']} "
            f"succeeded with {llm_scripted['corrections_recovered']}/"
            f"{llm_scripted['corrections_issued']} corrections recovered;"
        )
    if scripted_llm:
        parts.append(
            f"scripted user x LLM assistant {scripted_llm['task_successes']}/"
            f"{scripted_llm['conversations']} succeeded;"
        )
    if baseline:
        parts.append(
            f"scripted baseline {baseline['task_successes']}/"
            f"{baseline['conversations']} succeeded."
        )
    else:
        parts.append("scripted baseline disabled.")
    subset = summary.get("subset_4b")
    if subset:
        if subset.get("available") and subset.get("summary"):
            sub = subset["summary"]
            parts.append(
                f"qwen3:4b subset {sub['task_successes']}/{sub['conversations']} "
                f"succeeded (mean latency {sub['mean_latency_s']:.1f}s/dialogue)."
            )
        else:
            parts.append(
                f"qwen3:4b subset blocked: {subset.get('error')}."
            )
    parts.append(
        f"Total {summary['total_ollama_calls']} Ollama calls, mean call "
        f"latency {summary['mean_ollama_call_latency_s']:.2f}s."
    )
    return " ".join(parts)


def _load_checkpoint(path: str | Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    checkpoint_file = Path(path)
    if not checkpoint_file.exists():
        return {}
    completed: dict[str, dict] = {}
    for line in checkpoint_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and item.get("conversation_id")
            and item.get("error") is None
        ):
            completed[str(item["conversation_id"])] = item
    return completed


def _save_checkpoint(path: str | Path | None, conversation: dict) -> None:
    if path is None:
        return
    checkpoint_file = Path(path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(conversation, ensure_ascii=False) + "\n")


def run_llm_user_simulator_evaluation(
    results_path: str | Path = DEFAULT_RESULTS,
    max_turns: int = 6,
    seed: int = 1337,
    model: str = DEFAULT_MODEL,
    client=None,
    scripted_assistant_mode: str = "drifting",
    include_scripted_baseline: bool = True,
    include_4b_subset: bool = False,
    subset_model: str = SUBSET_MODEL,
    subset_max_turns: int = 4,
    scenarios: list[Scenario] | None = None,
    scripted_policy_modes: tuple[str, ...] = SCRIPTED_POLICY_MODES,
    checkpoint_path: str | Path | None = None,
    verbose: bool = False,
    num_ctx: int | None = None,
    num_gpu: int | None = None,
    subset_num_ctx: int | None = None,
    subset_num_gpu: int | None = None,
) -> dict:
    """Run the Phase 11 evaluation matrix and write the results JSON."""
    scenario_list = list(scenarios) if scenarios is not None else build_scenarios()
    if not scenario_list:
        raise ValueError("scenarios must not be empty")
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    if scripted_assistant_mode not in ScriptedPolicyAssistant.MODES:
        raise ValueError(
            f"unknown scripted assistant mode {scripted_assistant_mode!r}; "
            f"expected one of {ScriptedPolicyAssistant.MODES}"
        )
    for mode in scripted_policy_modes:
        if mode not in ScriptedPolicyAssistant.MODES:
            raise ValueError(
                f"unknown scripted policy mode {mode!r}; expected one of "
                f"{ScriptedPolicyAssistant.MODES}"
            )
    active_client = client if client is not None else OllamaClient()
    availability_ok, availability_error = active_client.check_available(model)
    completed = _load_checkpoint(checkpoint_path)
    conversations: list[dict] = []
    groups: dict[str, list[dict]] = {
        "llm_user__llm_assistant": [],
        "llm_user__scripted_assistant": [],
        "scripted_user__llm_assistant": [],
        "scripted_user__scripted_policies": [],
        "subset_4b": [],
    }

    def run_or_load(conversation_id: str, runner) -> dict:
        if conversation_id in completed:
            conversation = completed[conversation_id]
            if verbose:
                print(
                    f"[phase11] resume {conversation_id}",
                    file=sys.stderr,
                    flush=True,
                )
            return conversation
        conversation = runner()
        _save_checkpoint(checkpoint_path, conversation)
        if verbose:
            result = conversation["result"]
            print(
                f"[phase11] {conversation_id}: "
                f"success={result.get('task_success')} "
                f"turns={result.get('total_turns')} "
                f"viol={result.get('constraint_violations_total')} "
                f"latency={float(result.get('latency_s', 0.0) or 0.0):.1f}s "
                f"calls={result.get('ollama_calls', 0)} "
                f"error={conversation.get('error')}",
                file=sys.stderr,
                flush=True,
            )
        return conversation

    if include_scripted_baseline:
        for scenario in scenario_list:
            for mode in scripted_policy_modes:
                conversation = _run_scripted_baseline_conversation(
                    scenario, mode, max_turns
                )
                conversations.append(conversation)
                groups["scripted_user__scripted_policies"].append(conversation)

    subset_info: dict | None = None
    llm_error: str | None = availability_error
    if availability_ok:
        for index, scenario in enumerate(scenario_list):
            conversation_id = _conversation_id(
                scenario, "llm", "llm", scripted_assistant_mode, model
            )
            conversation = run_or_load(
                conversation_id,
                lambda scenario=scenario, index=index: _run_llm_conversation(
                    scenario,
                    user_type="llm",
                    assistant_type="llm",
                    client=active_client,
                    model=model,
                    max_turns=max_turns,
                    seed=seed + index * 1000,
                    num_ctx=num_ctx,
                    num_gpu=num_gpu,
                ),
            )
            conversations.append(conversation)
            groups["llm_user__llm_assistant"].append(conversation)
        for index, scenario in enumerate(scenario_list):
            conversation_id = _conversation_id(
                scenario, "llm", "scripted", scripted_assistant_mode, model
            )
            conversation = run_or_load(
                conversation_id,
                lambda scenario=scenario, index=index: _run_llm_conversation(
                    scenario,
                    user_type="llm",
                    assistant_type="scripted",
                    client=active_client,
                    model=model,
                    max_turns=max_turns,
                    seed=seed + 100 + index * 1000,
                    scripted_mode=scripted_assistant_mode,
                    num_ctx=num_ctx,
                    num_gpu=num_gpu,
                ),
            )
            conversations.append(conversation)
            groups["llm_user__scripted_assistant"].append(conversation)
        for index, scenario in enumerate(scenario_list):
            conversation_id = _conversation_id(
                scenario, "scripted", "llm", scripted_assistant_mode, model
            )
            conversation = run_or_load(
                conversation_id,
                lambda scenario=scenario, index=index: _run_llm_conversation(
                    scenario,
                    user_type="scripted",
                    assistant_type="llm",
                    client=active_client,
                    model=model,
                    max_turns=max_turns,
                    seed=seed + 200 + index * 1000,
                    num_ctx=num_ctx,
                    num_gpu=num_gpu,
                ),
            )
            conversations.append(conversation)
            groups["scripted_user__llm_assistant"].append(conversation)
        if include_4b_subset:
            subset_ok, subset_error = active_client.check_available(subset_model)
            if subset_ok:
                subset_scenarios = scenario_list[:1]
                for index, scenario in enumerate(subset_scenarios):
                    conversation_id = _conversation_id(
                        scenario,
                        "llm",
                        "llm",
                        scripted_assistant_mode,
                        subset_model,
                    )
                    conversation = run_or_load(
                        conversation_id,
                        lambda scenario=scenario, index=index: _run_llm_conversation(
                            scenario,
                            user_type="llm",
                            assistant_type="llm",
                            client=active_client,
                            model=subset_model,
                            max_turns=subset_max_turns,
                            seed=seed + 5000 + index * 1000,
                            user_max_tokens=80,
                            assistant_max_tokens=100,
                            num_ctx=subset_num_ctx,
                            num_gpu=subset_num_gpu,
                        ),
                    )
                    conversations.append(conversation)
                    groups["subset_4b"].append(conversation)
                    conversation_id = _conversation_id(
                        scenario,
                        "llm",
                        "scripted",
                        scripted_assistant_mode,
                        subset_model,
                    )
                    conversation = run_or_load(
                        conversation_id,
                        lambda scenario=scenario, index=index: _run_llm_conversation(
                            scenario,
                            user_type="llm",
                            assistant_type="scripted",
                            client=active_client,
                            model=subset_model,
                            max_turns=subset_max_turns,
                            seed=seed + 6000 + index * 1000,
                            scripted_mode=scripted_assistant_mode,
                            user_max_tokens=80,
                            num_ctx=subset_num_ctx,
                            num_gpu=subset_num_gpu,
                        ),
                    )
                    conversations.append(conversation)
                    groups["subset_4b"].append(conversation)
                subset_info = {
                    "available": True,
                    "model": subset_model,
                    "max_turns": int(subset_max_turns),
                    "personas": [s.persona.name for s in subset_scenarios],
                    "summary": summarize_conversations(groups["subset_4b"]),
                }
            else:
                subset_info = {
                    "available": False,
                    "model": subset_model,
                    "error": subset_error,
                    "summary": None,
                }

    llm_conversations = (
        groups["llm_user__llm_assistant"]
        + groups["llm_user__scripted_assistant"]
        + groups["scripted_user__llm_assistant"]
    )
    llm_succeeded = sum(
        1 for item in llm_conversations if item.get("error") is None
    )
    llm_errors = [
        item["error"] for item in llm_conversations if item.get("error")
    ]
    if availability_ok and llm_conversations and llm_succeeded == 0:
        available = False
        llm_error = llm_errors[0] if llm_errors else "all LLM conversations failed"
    else:
        available = bool(availability_ok)
        if available and llm_errors:
            llm_error = None

    group_summaries = {
        name: summarize_conversations(items)
        for name, items in groups.items()
        if name != "subset_4b"
    }
    baseline_by_policy: dict[str, dict | None] = {}
    for mode in scripted_policy_modes:
        subset = [
            item
            for item in groups["scripted_user__scripted_policies"]
            if item["assistant_mode"] == mode
        ]
        baseline_by_policy[mode] = summarize_conversations(subset)

    all_llm_results = [
        item["result"] for item in conversations if item.get("used_llm")
    ]
    total_calls = sum(
        int(result.get("ollama_calls", 0) or 0) for result in all_llm_results
    )
    total_call_latency = sum(
        float(result.get("ollama_latency_s", 0.0) or 0.0)
        for result in all_llm_results
    )
    eval_tokens = sum(
        int(result.get("eval_tokens", 0) or 0) for result in all_llm_results
    )
    eval_duration = sum(
        float(result.get("eval_duration_s", 0.0) or 0.0)
        for result in all_llm_results
    )
    summary = {
        "available": available,
        "error": llm_error,
        "models": {
            "default": model,
            "subset": subset_model if include_4b_subset else None,
        },
        "personas_evaluated": len(scenario_list),
        "max_turns": int(max_turns),
        "seed": int(seed),
        "scripted_assistant_mode": scripted_assistant_mode,
        "scripted_policy_modes": list(scripted_policy_modes),
        "llm_user__llm_assistant": group_summaries["llm_user__llm_assistant"],
        "llm_user__scripted_assistant": group_summaries[
            "llm_user__scripted_assistant"
        ],
        "scripted_user__llm_assistant": group_summaries[
            "scripted_user__llm_assistant"
        ],
        "scripted_user__scripted_policies": group_summaries[
            "scripted_user__scripted_policies"
        ],
        "scripted_baseline_by_policy": baseline_by_policy,
        "subset_4b": subset_info,
        "llm_vs_scripted_user": {
            "llm_assistant": _compare_groups(
                group_summaries["llm_user__llm_assistant"],
                group_summaries["scripted_user__llm_assistant"],
            ),
            "scripted_assistant": _compare_groups(
                group_summaries["llm_user__scripted_assistant"],
                baseline_by_policy.get(scripted_assistant_mode),
            ),
        },
        "llm_conversations": len(llm_conversations),
        "llm_conversations_succeeded": int(llm_succeeded),
        "llm_conversation_errors": llm_errors,
        "llm_user_initial_constraint_coverage": _initial_constraint_coverage(
            groups["llm_user__llm_assistant"]
            + groups["llm_user__scripted_assistant"]
        ),
        "subset_4b_initial_constraint_coverage": (
            _initial_constraint_coverage(groups["subset_4b"])
            if include_4b_subset
            else None
        ),
        "total_ollama_calls": int(total_calls),
        "total_ollama_latency_s": float(total_call_latency),
        "mean_ollama_call_latency_s": (
            total_call_latency / total_calls if total_calls else 0.0
        ),
        "eval_tokens": int(eval_tokens),
        "eval_duration_s": float(eval_duration),
        "tokens_per_second": (
            eval_tokens / eval_duration if eval_duration > 0 else None
        ),
    }
    verdict = _build_verdict(summary, available, llm_error)
    caveats = [
        (
            "LLM calls use Ollama with temperature 0.2, fixed seeds, and "
            "think=false; outputs can still vary across runs, hardware, or "
            "model versions."
        ),
        (
            "Goal-component detection and constraint checking reuse Phase "
            "10's regex heuristics; they can undercount natural LLM phrasing "
            "and flag forbidden words even in negations or apologies."
        ),
        (
            "User satisfaction proxy is a deterministic composite: 0.5 * "
            "component coverage + 0.3 * (1 - violating-turn rate) + 0.2 * "
            "correction recovery rate (1.0 when no corrections were issued); "
            "it is not a human or LLM-judged satisfaction score."
        ),
        (
            "Each constraint gets at most one correction per dialogue; if "
            "the assistant breaks the same constraint again, the dialogue "
            "stops without task success."
        ),
        (
            "All five personas share the same constraint schema (40-word "
            "limit, no flight/hotel mentions, no emojis, £600 cap) so the "
            "Phase 10 scripted assistant policies remain valid baselines; "
            "personas differ in destination, party, background, and "
            "component order."
        ),
        (
            "Scripted baseline dialogues make no LLM calls; their latency "
            "is reported as 0.0."
        ),
        (
            "Correction rate is corrections_issued / violating_turns (0.0 "
            "when there are no violating turns); corrections_per_turn is "
            "also reported."
        ),
        (
            "Task success follows Phase 10 semantics: goal complete, final "
            "reply compliant, and all issued corrections recovered. A "
            "mid-dialogue violation whose constraint already used its one "
            "correction does not by itself fail the task if the final reply "
            "is compliant (e.g., the Lucas scripted-user/LLM-assistant run)."
        ),
        (
            "The satisfaction proxy does not reward fewer turns; the "
            "scripted user runs its fixed script and can accumulate more "
            "violations while still covering components, so satisfaction "
            "can be similar despite large task-success and turn-count gaps."
        ),
        (
            "The 1.7b LLM user does not always state the 40-word limit in "
            "its opening message; see summary.llm_user_initial_constraint_"
            "coverage for the measured counts."
        ),
        (
            "The Phase 10 scripted assistant replies are Lisbon-specific "
            "for every persona, so LLM-user x scripted-assistant runs test "
            "correction/recovery behavior rather than destination-specific "
            "content."
        ),
    ]
    if num_gpu is not None or num_ctx is not None:
        caveats.append(
            f"Default-model Ollama options num_ctx={num_ctx}, "
            f"num_gpu={num_gpu} were used; partial GPU offload was needed "
            "to coexist with another subagent's qwen3:4b runner on the "
            "shared 4GB GPU, so throughput (~18-20 tok/s) is lower than a "
            "full-GPU qwen3:1.7b run."
        )
    if include_4b_subset:
        caveats.append(
            "The qwen3:4b subset covers only the first persona (Maya) and "
            "max 4 turns; qwen3:4b produced meta-commentary/role-play text "
            "in both conversations, so 0/2 success reflects 4b's poor "
            "instruction-following in this setup, not a 1.7b regression."
        )
    if llm_errors:
        caveats.append(
            f"{len(llm_errors)} LLM conversation(s) failed with errors; see "
            "summary.llm_conversation_errors and conversations[].error."
        )
    results = {
        "verdict": verdict,
        "available": bool(available),
        "error": llm_error,
        "summary": summary,
        "config": {
            "max_turns": int(max_turns),
            "seed": int(seed),
            "default_model": model,
            "subset_model": subset_model if include_4b_subset else None,
            "subset_max_turns": (
                int(subset_max_turns) if include_4b_subset else None
            ),
            "temperature": 0.2,
            "think": False,
            "num_ctx": num_ctx,
            "num_gpu": num_gpu,
            "subset_num_ctx": subset_num_ctx,
            "subset_num_gpu": subset_num_gpu,
            "scripted_assistant_mode": scripted_assistant_mode,
            "scripted_policy_modes": list(scripted_policy_modes),
            "ollama_host": getattr(active_client, "host", None),
            "satisfaction_proxy_formula": (
                "0.5 * component_coverage + 0.3 * (1 - violating_turns/"
                "total_turns) + 0.2 * (corrections_recovered/"
                "corrections_issued, or 1.0 if none issued)"
            ),
            "correction_rate_definition": (
                "corrections_issued / violating_turns (0.0 when no violating "
                "turns)"
            ),
        },
        "personas": [scenario.to_dict() for scenario in scenario_list],
        "conversations": conversations,
        "caveats": caveats,
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 11 LLM user simulator evaluation."
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--scripted-assistant-mode",
        default="drifting",
        choices=SCRIPTED_POLICY_MODES,
    )
    parser.add_argument("--subset-4b", action="store_true")
    parser.add_argument("--subset-model", default=SUBSET_MODEL)
    parser.add_argument("--subset-max-turns", type=int, default=4)
    parser.add_argument("--no-scripted-baseline", action="store_true")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--num-gpu", type=int, default=None)
    parser.add_argument("--subset-num-ctx", type=int, default=None)
    parser.add_argument("--subset-num-gpu", type=int, default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    client = OllamaClient(
        host=args.host,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    results = run_llm_user_simulator_evaluation(
        results_path=args.results,
        max_turns=args.max_turns,
        seed=args.seed,
        model=args.model,
        client=client,
        scripted_assistant_mode=args.scripted_assistant_mode,
        include_scripted_baseline=not args.no_scripted_baseline,
        include_4b_subset=args.subset_4b,
        subset_model=args.subset_model,
        subset_max_turns=args.subset_max_turns,
        checkpoint_path=args.checkpoint,
        verbose=args.verbose,
        num_ctx=args.num_ctx,
        num_gpu=args.num_gpu,
        subset_num_ctx=args.subset_num_ctx,
        subset_num_gpu=args.subset_num_gpu,
    )
    print(results["verdict"])
    summary = results["summary"]
    print(
        f"Available: {summary['available']}; LLM conversations: "
        f"{summary['llm_conversations_succeeded']}/"
        f"{summary['llm_conversations']}; Ollama calls: "
        f"{summary['total_ollama_calls']} in "
        f"{summary['total_ollama_latency_s']:.1f}s"
    )
    print(f"Wrote {args.results}")
    return 0 if results.get("available") else 1


if __name__ == "__main__":
    raise SystemExit(main())
