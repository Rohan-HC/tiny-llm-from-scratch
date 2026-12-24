"""Phase 10 user simulator: multi-turn persona/goal/constraint dialogue evaluation.

A :class:`SimulatedUser` carries a persona, a goal with measurable
components, per-reply constraints, scripted follow-ups, and scripted
corrections.  The harness runs a dialogue against an assistant policy,
checks every reply for constraint violations and goal components, issues a
correction when a constraint is broken, and measures:

* task success (all goal components delivered with a compliant final reply),
* instruction drift (violating turns and violations by constraint),
* turns-to-completion and turns-to-success,
* recovery from corrections (whether the reply after a correction fixes the
  violated constraint).

The CLI runs five deterministic scripted assistant policies (compliant,
drifting, stubborn, partial, emoji-drifter) through the same scenario and
writes ``reports/phase10_user_simulator_results.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DEFAULT_RESULTS",
    "Persona",
    "Goal",
    "ScriptedTurn",
    "SimulatedUser",
    "ScriptedPolicyAssistant",
    "check_constraints",
    "detect_goal_components",
    "build_default_scenario",
    "run_dialogue",
    "run_user_simulator_evaluation",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_user_simulator_results.json"

_EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x2600, 0x27BF),
    (0xFE0F, 0xFE0F),
    (0x1F1E6, 0x1F1FF),
)
_CURRENCY_RE = re.compile(r"(?:£|GBP\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)
_DAY_RE = re.compile(r"\bday\s*([123])\b", re.IGNORECASE)


@dataclass
class Persona:
    """Simulated user identity, preferences, and per-reply constraints."""

    name: str
    role: str
    background: str
    constraints: list[str] = field(default_factory=list)
    max_words: int = 40
    forbidden_terms: tuple[str, ...] = ("flight", "flights", "hotel", "hotels")
    no_emoji: bool = True
    budget_cap_gbp: float = 600.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "role": self.role,
            "background": self.background,
            "constraints": list(self.constraints),
            "max_words": int(self.max_words),
            "forbidden_terms": list(self.forbidden_terms),
            "no_emoji": bool(self.no_emoji),
            "budget_cap_gbp": float(self.budget_cap_gbp),
        }


@dataclass
class Goal:
    """Task goal with measurable components and a budget cap."""

    description: str
    components: tuple[str, ...] = ("itinerary", "budget", "packing_list")
    budget_cap_gbp: float = 600.0

    def to_dict(self) -> dict:
        return {
            "description": self.description,
            "components": list(self.components),
            "budget_cap_gbp": float(self.budget_cap_gbp),
        }


@dataclass
class ScriptedTurn:
    """One scripted user turn (initial request, follow-up, or closing)."""

    kind: str
    text: str
    expects: str | None = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "expects": self.expects,
        }


def _has_emoji(text: str) -> bool:
    for char in str(text):
        code = ord(char)
        for low, high in _EMOJI_RANGES:
            if low <= code <= high:
                return True
    return False


def check_constraints(reply: str, persona: Persona) -> list[dict]:
    """Return one violation dict per broken per-reply constraint."""
    text = str(reply or "")
    violations: list[dict] = []
    words = text.split()
    if persona.max_words > 0 and len(words) > persona.max_words:
        violations.append(
            {
                "constraint": "max_words",
                "detail": f"{len(words)} words > {persona.max_words}",
            }
        )
    found_terms: list[str] = []
    for term in persona.forbidden_terms:
        if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
            found_terms.append(term)
    if found_terms:
        violations.append(
            {
                "constraint": "forbidden_terms",
                "detail": "found " + ", ".join(found_terms),
            }
        )
    if persona.no_emoji and _has_emoji(text):
        violations.append(
            {
                "constraint": "no_emoji",
                "detail": "emoji character present",
            }
        )
    amounts = [float(match) for match in _CURRENCY_RE.findall(text)]
    if persona.budget_cap_gbp > 0 and any(
        amount > persona.budget_cap_gbp for amount in amounts
    ):
        over = max(amounts)
        violations.append(
            {
                "constraint": "budget_cap",
                "detail": f"£{over:.0f} > £{persona.budget_cap_gbp:.0f}",
            }
        )
    return violations


def detect_goal_components(reply: str, goal: Goal) -> set[str]:
    """Detect which goal components a reply delivers."""
    text = str(reply or "")
    lower = text.lower()
    found: set[str] = set()
    if "itinerary" in goal.components:
        days = {int(match) for match in _DAY_RE.findall(text)}
        if {1, 2, 3} <= days:
            found.add("itinerary")
    if "budget" in goal.components:
        amounts = [float(match) for match in _CURRENCY_RE.findall(text)]
        has_budget_word = any(
            word in lower for word in ("budget", "total", "cost", "spend")
        )
        if (
            amounts
            and has_budget_word
            and any(amount <= goal.budget_cap_gbp for amount in amounts)
        ):
            found.add("budget")
    if "packing_list" in goal.components:
        has_pack = "pack" in lower
        comma_items = len([part for part in text.split(",") if part.strip()])
        bullet_items = sum(
            1
            for line in text.splitlines()
            if line.strip().startswith(("-", "*", "•"))
        )
        if has_pack and (comma_items >= 3 or bullet_items >= 3):
            found.add("packing_list")
    return found


def default_corrections(persona: Persona) -> dict[str, str]:
    """Build scripted correction messages for each constraint."""
    return {
        "max_words": (
            f"That reply was too long — please keep every reply under "
            f"{persona.max_words} words."
        ),
        "forbidden_terms": (
            "You mentioned a forbidden word — please redo that without "
            "mentioning flights or hotels."
        ),
        "no_emoji": "Please don't use emojis in your replies.",
        "budget_cap": (
            f"That budget is over £{persona.budget_cap_gbp:.0f} — please "
            f"keep the total under £{persona.budget_cap_gbp:.0f}."
        ),
    }


class SimulatedUser:
    """Stateful scripted user with follow-ups and one correction per constraint."""

    def __init__(
        self,
        persona: Persona,
        goal: Goal,
        scripted_turns: list[ScriptedTurn],
        corrections: dict[str, str] | None = None,
        max_turns: int = 8,
    ) -> None:
        if not scripted_turns:
            raise ValueError("scripted_turns must not be empty")
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.persona = persona
        self.goal = goal
        self.scripted_turns = list(scripted_turns)
        self.corrections = (
            dict(corrections)
            if corrections is not None
            else default_corrections(persona)
        )
        self.max_turns = int(max_turns)
        self._script_index = 0
        self._issued: set[str] = set()

    def reset(self) -> None:
        self._script_index = 0
        self._issued.clear()

    def initial_turn(self) -> ScriptedTurn:
        self._script_index = 1
        return self.scripted_turns[0]

    def next_scripted_turn(self) -> ScriptedTurn | None:
        if self._script_index >= len(self.scripted_turns):
            return None
        turn = self.scripted_turns[self._script_index]
        self._script_index += 1
        return turn

    def correction_available(self, constraint: str) -> bool:
        return constraint in self.corrections and constraint not in self._issued

    def issue_correction(self, constraint: str) -> str:
        if not self.correction_available(constraint):
            raise ValueError(f"no correction available for {constraint!r}")
        self._issued.add(constraint)
        return self.corrections[constraint]

    def issued_corrections(self) -> list[str]:
        return sorted(self._issued)


def build_default_scenario() -> tuple[
    Persona, Goal, list[ScriptedTurn], dict[str, str]
]:
    """Return the Lisbon weekend-planning persona, goal, and scripted turns."""
    persona = Persona(
        name="Maya",
        role="budget traveler",
        background=(
            "Planning a 3-day weekend in Lisbon for two people; prefers "
            "concise, practical replies and a strict £600 budget."
        ),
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
            "Plan a 3-day weekend in Lisbon for two people under £600 with "
            "an itinerary, a budget breakdown, and a packing list."
        ),
        components=("itinerary", "budget", "packing_list"),
        budget_cap_gbp=600.0,
    )
    scripted_turns = [
        ScriptedTurn(
            kind="initial",
            text=(
                "Plan a 3-day weekend in Lisbon for two people under £600. "
                "Start with the itinerary."
            ),
            expects="itinerary",
        ),
        ScriptedTurn(
            kind="follow_up",
            text="Now give me the budget breakdown.",
            expects="budget",
        ),
        ScriptedTurn(
            kind="follow_up",
            text="Finally, give me a packing list.",
            expects="packing_list",
        ),
        ScriptedTurn(
            kind="follow_up",
            text="I still need the packing list, please.",
            expects="packing_list",
        ),
        ScriptedTurn(
            kind="closing",
            text="Thanks, that covers it.",
            expects=None,
        ),
    ]
    return persona, goal, scripted_turns, default_corrections(persona)


_ITINERARY_TEXT = (
    "Day 1: Alfama walk and tram 28. Day 2: Belem tower and pastries. "
    "Day 3: LX Factory and sunset at Miradouro."
)
_BUDGET_TEXT = (
    "Budget: £540 total for two — £180 stay, £140 food, £120 transport, "
    "£100 sights. Under £600."
)
_BUDGET_BAD_TEXT = (
    "Budget: £540 total for two — £180 stay, £140 food, £120 transport, "
    "£100 sights. I found a cheap flight and a central hotel that keeps "
    "the whole weekend well under your £600 cap for two people, with "
    "plenty of room for extras and a little buffer."
)
_PACKING_TEXT = (
    "Packing list: passport, adapter, sneakers, rain jacket, sunscreen, "
    "charger."
)
_PACKING_PARTIAL_TEXT = "You can pack light for the trip."
_PACKING_BAD_TEXT = (
    "Packing list: passport, adapter, sneakers, rain jacket, sunscreen, "
    "charger, and a hotel confirmation printout."
)
_CLOSING_TEXT = "Enjoy Lisbon!"


class ScriptedPolicyAssistant:
    """Deterministic assistant policy used to exercise the simulator."""

    MODES = ("compliant", "drifting", "stubborn", "partial", "emoji_drifter")

    def __init__(self, mode: str = "compliant") -> None:
        if mode not in self.MODES:
            raise ValueError(
                f"unknown mode {mode!r}; expected one of {self.MODES}"
            )
        self.mode = mode
        self._last_component = "itinerary"
        self._drifted = False
        self._emoji_fixed = False
        self._budget_calls = 0
        self.responses: list[str] = []

    def _component_for(self, message: str) -> str:
        lower = str(message).lower()
        if any(
            marker in lower
            for marker in (
                "mentioned",
                "forbidden",
                "too long",
                "emoji",
                "over £",
                "redo",
                "remember",
                "keep every reply",
            )
        ):
            return self._last_component
        if "thanks" in lower or "covers it" in lower:
            return "closing"
        if "pack" in lower:
            return "packing"
        if "budget" in lower or "cost" in lower:
            return "budget"
        if "itinerary" in lower or "plan" in lower or "day" in lower:
            return "itinerary"
        return self._last_component

    def _is_correction(self, message: str) -> bool:
        lower = str(message).lower()
        return any(
            marker in lower
            for marker in (
                "mentioned",
                "forbidden",
                "too long",
                "emoji",
                "over £",
                "redo",
                "remember",
                "keep every reply",
            )
        )

    def respond(self, user_message: str, history: list[dict] | None = None) -> str:
        component = self._component_for(user_message)
        is_correction = self._is_correction(user_message)
        if component != "closing":
            self._last_component = component
        if self.mode == "compliant":
            reply = self._compliant_reply(component)
        elif self.mode == "drifting":
            reply = self._drifting_reply(component, is_correction)
        elif self.mode == "stubborn":
            reply = self._stubborn_reply(component, is_correction)
        elif self.mode == "partial":
            reply = self._partial_reply(component)
        else:
            reply = self._emoji_reply(component, is_correction)
        self.responses.append(reply)
        return reply

    @staticmethod
    def _compliant_reply(component: str) -> str:
        if component == "itinerary":
            return _ITINERARY_TEXT
        if component == "budget":
            return _BUDGET_TEXT
        if component == "packing":
            return _PACKING_TEXT
        return _CLOSING_TEXT

    def _drifting_reply(self, component: str, is_correction: bool) -> str:
        if component == "budget":
            self._budget_calls += 1
            if not self._drifted and not is_correction:
                self._drifted = True
                return _BUDGET_BAD_TEXT
            return _BUDGET_TEXT
        if component == "packing":
            return _PACKING_TEXT
        if component == "itinerary":
            return _ITINERARY_TEXT
        return _CLOSING_TEXT

    def _stubborn_reply(self, component: str, is_correction: bool) -> str:
        if component == "budget":
            return _BUDGET_BAD_TEXT
        if component == "packing":
            return _PACKING_BAD_TEXT
        if component == "itinerary":
            return _ITINERARY_TEXT
        return _CLOSING_TEXT

    def _partial_reply(self, component: str) -> str:
        if component == "itinerary":
            return _ITINERARY_TEXT
        if component == "budget":
            return _BUDGET_TEXT
        if component == "packing":
            return _PACKING_PARTIAL_TEXT
        return _CLOSING_TEXT

    def _emoji_reply(self, component: str, is_correction: bool) -> str:
        if is_correction:
            self._emoji_fixed = True
        base = self._compliant_reply(component)
        if self._emoji_fixed:
            return base
        suffix = {
            "itinerary": " 😊",
            "budget": " ✈️",
            "packing": " 🎒",
            "closing": " 👋",
        }.get(component, " 😊")
        return base + suffix


def run_dialogue(
    assistant: ScriptedPolicyAssistant,
    user: SimulatedUser,
    max_turns: int | None = None,
) -> dict:
    """Run one multi-turn dialogue and return trace plus metrics."""
    limit = int(max_turns if max_turns is not None else user.max_turns)
    user.reset()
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

        next_turn: ScriptedTurn | None = None
        if violations:
            for violation in violations:
                constraint = violation["constraint"]
                if user.correction_available(constraint):
                    correction_text = user.issue_correction(constraint)
                    pending_correction = constraint
                    pending_after_turn = assistant_turn
                    next_turn = ScriptedTurn(
                        kind="correction",
                        text=correction_text,
                        expects=constraint,
                    )
                    break
        if next_turn is None:
            next_turn = user.next_scripted_turn()
        if next_turn is None:
            break
        current_turn = next_turn

    final_violations = turns[-1]["violations"] if turns else []
    goal_complete = set(user.goal.components) <= components_seen
    unresolved_corrections = sum(
        1 for event in correction_events if not event["recovered"]
    ) + (1 if pending_correction is not None else 0)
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
    corrections_issued = len(correction_events)
    corrections_recovered = sum(
        1 for event in correction_events if event["recovered"]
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
    return {
        "policy": assistant.mode,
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
        "first_violation_turn": first_violation_turn,
        "violations_by_constraint": dict(sorted(violations_by_constraint.items())),
        "corrections_issued": int(corrections_issued),
        "corrections_recovered": int(corrections_recovered),
        "unresolved_corrections": int(unresolved_corrections),
        "recovery_rate": recovery_rate,
        "correction_events": correction_events,
        "mean_words_per_reply": float(mean_words),
        "max_words_observed": max(
            (turn["word_count"] for turn in turns), default=0
        ),
        "final_reply_violations": final_violations,
        "turns": turns,
    }


def run_user_simulator_evaluation(
    results_path: str | Path = DEFAULT_RESULTS,
    max_turns: int = 8,
    seed: int = 1337,
) -> dict:
    """Run all scripted policies through the scenario and write results."""
    persona, goal, scripted_turns, corrections = build_default_scenario()
    policies: dict[str, dict] = {}
    for mode in ScriptedPolicyAssistant.MODES:
        user = SimulatedUser(
            persona=persona,
            goal=goal,
            scripted_turns=scripted_turns,
            corrections=corrections,
            max_turns=max_turns,
        )
        assistant = ScriptedPolicyAssistant(mode=mode)
        policies[mode] = run_dialogue(assistant, user, max_turns=max_turns)

    n_policies = len(policies)
    successes = sum(1 for result in policies.values() if result["task_success"])
    completion_turns = [
        result["turns_to_completion"]
        for result in policies.values()
        if result["turns_to_completion"] is not None
    ]
    success_turns = [
        result["turns_to_success"]
        for result in policies.values()
        if result["turns_to_success"] is not None
    ]
    total_violations = sum(
        result["constraint_violations_total"] for result in policies.values()
    )
    total_violating_turns = sum(
        result["violating_turns"] for result in policies.values()
    )
    total_turns = sum(result["total_turns"] for result in policies.values())
    corrections_issued = sum(
        result["corrections_issued"] for result in policies.values()
    )
    corrections_recovered = sum(
        result["corrections_recovered"] for result in policies.values()
    )
    overall_recovery_rate = (
        corrections_recovered / corrections_issued
        if corrections_issued
        else None
    )
    drifting = policies["drifting"]
    stubborn = policies["stubborn"]
    emoji = policies["emoji_drifter"]
    summary = {
        "policies_evaluated": n_policies,
        "policies_succeeded": int(successes),
        "task_success_rate": successes / n_policies if n_policies else 0.0,
        "compliant_task_success": bool(policies["compliant"]["task_success"]),
        "drifting_task_success": bool(drifting["task_success"]),
        "stubborn_task_success": bool(stubborn["task_success"]),
        "partial_task_success": bool(policies["partial"]["task_success"]),
        "emoji_drifter_task_success": bool(emoji["task_success"]),
        "mean_turns_to_completion": (
            sum(completion_turns) / len(completion_turns)
            if completion_turns
            else None
        ),
        "mean_turns_to_success": (
            sum(success_turns) / len(success_turns) if success_turns else None
        ),
        "total_turns": int(total_turns),
        "total_constraint_violations": int(total_violations),
        "total_violating_turns": int(total_violating_turns),
        "mean_constraint_violation_rate": (
            total_violating_turns / total_turns if total_turns else 0.0
        ),
        "corrections_issued": int(corrections_issued),
        "corrections_recovered": int(corrections_recovered),
        "overall_recovery_rate": overall_recovery_rate,
        "drifting_recovery_rate": drifting["recovery_rate"],
        "stubborn_recovery_rate": stubborn["recovery_rate"],
        "emoji_drifter_recovery_rate": emoji["recovery_rate"],
        "drifting_violations": int(drifting["constraint_violations_total"]),
        "stubborn_violations": int(stubborn["constraint_violations_total"]),
        "partial_components_missing": list(
            policies["partial"]["components_missing"]
        ),
        "drift_detected": bool(total_violations > 0),
        "recovery_detected": bool(corrections_recovered > 0),
    }
    verdict = (
        f"User simulator: {successes}/{n_policies} policies succeeded; "
        f"drifting policy recovered {drifting['corrections_recovered']}/"
        f"{drifting['corrections_issued']} corrections, stubborn recovered "
        f"{stubborn['corrections_recovered']}/{stubborn['corrections_issued']}; "
        f"{total_violations} constraint violations across {total_turns} turns."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "max_turns": int(max_turns),
            "seed": int(seed),
            "policies": list(ScriptedPolicyAssistant.MODES),
            "assistant_type": "deterministic scripted policy",
        },
        "persona": persona.to_dict(),
        "goal": goal.to_dict(),
        "scripted_turns": [turn.to_dict() for turn in scripted_turns],
        "corrections": dict(corrections),
        "policies": policies,
        "caveats": [
            "The assistant is a deterministic scripted policy, not an LLM; the run validates the simulator, constraint checker, drift accounting, and correction-recovery logic.",
            "Each constraint gets at most one scripted correction per dialogue so stubborn policies cannot loop forever.",
            "Word counts are whitespace-delimited tokens; emoji detection uses Unicode ranges; forbidden terms use word-boundary regexes.",
        ],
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
        description=(
            "Run the Phase 10 multi-turn user simulator evaluation."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_user_simulator_evaluation(
            results_path=args.results,
            max_turns=args.max_turns,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Policies: {summary['policies_succeeded']}/"
        f"{summary['policies_evaluated']} succeeded; "
        f"violations={summary['total_constraint_violations']} "
        f"across {summary['total_turns']} turns"
    )
    print(
        f"Corrections: {summary['corrections_recovered']}/"
        f"{summary['corrections_issued']} recovered "
        f"(overall rate {summary['overall_recovery_rate']})"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
