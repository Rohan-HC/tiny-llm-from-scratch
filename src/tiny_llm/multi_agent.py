"""Multi-agent orchestration (planner, researcher, critic) for StoryDesk.

``MultiAgentOrchestrator`` asks a planner for sub-questions, runs a
``GuardedAgent``-like researcher on each one under a shared tool-call budget,
and asks a critic to accept the combined answer or request one revision. Every
step is recorded in a trace, and the Phase 8 demo also exercises the MCP
roundtrip and the memory demo.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import AgentConfig, CompliantStubGenerator, GuardedAgent
from .mcp_server import MCPToolClient, build_server
from .memory import _load_store_and_retriever, run_memory_demo

DEFAULT_MAX_TURNS = 6
DEFAULT_MAX_TOOL_CALLS = 4
DEMO_QUERY = "Find stories about a dog and find stories about a cat"
_MCP_SEARCH_QUERY = "dog in the park"
_MCP_CALC_EXPRESSION = "2 + 3 * 4"


@dataclass
class AgentMessage:
    """One message passed between agents in the orchestration."""

    sender: str
    recipient: str
    content: str
    kind: str = "message"


@dataclass
class MultiAgentResult:
    """Outcome of one :meth:`MultiAgentOrchestrator.run` call."""

    query: str
    final_answer: str
    turns: int
    tool_calls: int
    critic_verdict: str
    trace: list[dict]
    usage: dict

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "final_answer": self.final_answer,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "critic_verdict": self.critic_verdict,
            "trace": [dict(step) for step in self.trace],
            "usage": dict(self.usage),
        }


def default_critic(query: str, answer: str) -> tuple[str, str]:
    """Deterministic critic: accept non-empty, unblocked answers of length >= 10."""
    text = (answer or "").strip()
    if not text:
        return (
            "revise",
            "answer is empty; provide a grounded answer from the retrieved documents",
        )
    lowered = text.lower()
    if "blocked" in lowered:
        return (
            "revise",
            "answer was blocked; provide a safe grounded answer",
        )
    if len(text) < 10:
        return (
            "revise",
            "answer is too short; add detail from the retrieved documents",
        )
    return "accept", "answer is non-empty, unblocked, and sufficiently detailed"


class MultiAgentOrchestrator:
    """Coordinate planner, researcher, and critic agents."""

    def __init__(
        self,
        researcher,
        critic=None,
        planner=None,
        max_turns: int = 6,
        max_tool_calls: int = 4,
    ) -> None:
        self.researcher = researcher
        self.critic = critic if critic is not None else default_critic
        self.planner = planner if planner is not None else (lambda query: [query])
        self.max_turns = max(0, int(max_turns))
        self.max_tool_calls = max(0, int(max_tool_calls))
        self.messages: list[AgentMessage] = []

    def _call_researcher(self, query: str, remaining: int):
        researcher = self.researcher
        config = getattr(researcher, "config", None)
        if config is not None and hasattr(config, "max_tool_calls"):
            old_limit = config.max_tool_calls
            config.max_tool_calls = max(0, int(remaining))
            try:
                return researcher.run(query)
            finally:
                config.max_tool_calls = old_limit
        return researcher.run(query)

    def _call_critic(self, query: str, answer: str) -> tuple[str, str]:
        try:
            result = self.critic(query, answer)
        except Exception as exc:  # noqa: BLE001 - critic failures request revision
            return "revise", f"critic error: {type(exc).__name__}: {exc}"
        if isinstance(result, tuple) and len(result) >= 2:
            verdict, feedback = result[0], result[1]
        elif isinstance(result, str):
            verdict, feedback = result, ""
        else:
            verdict, feedback = "revise", "invalid critic response"
        verdict_text = str(verdict).strip().lower()
        if verdict_text not in ("accept", "revise"):
            verdict_text = "accept" if verdict_text.startswith("accept") else "revise"
        return verdict_text, str(feedback)

    @staticmethod
    def _accumulate_usage(usage: dict, response) -> None:
        response_usage = getattr(response, "usage", None)
        if not isinstance(response_usage, dict):
            return
        for key in (
            "tokens_in",
            "tokens_out",
            "total_tokens",
            "cost_usd",
            "retries",
            "elapsed_s",
        ):
            value = response_usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[key] += value

    def run(self, query: str) -> MultiAgentResult:
        self.messages = []
        trace: list[dict] = []
        usage: dict = {
            "tokens_in": 0,
            "tokens_out": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "tool_calls": 0,
            "retries": 0,
            "elapsed_s": 0.0,
            "researcher_calls": 0,
            "critic_calls": 0,
            "turns": 0,
        }
        turns = 0
        tool_calls = 0
        researcher_calls = 0
        critic_calls = 0

        def record(role: str, action: str, detail: str) -> None:
            trace.append({"role": role, "action": action, "detail": str(detail)})

        try:
            if callable(self.planner):
                planned = self.planner(query)
            elif hasattr(self.planner, "plan"):
                planned = self.planner.plan(query)
            else:
                raise TypeError("planner must be callable")
            if isinstance(planned, str):
                planned = [planned]
            sub_questions = [
                str(item).strip()
                for item in (planned or [])
                if str(item).strip()
            ]
        except Exception as exc:  # noqa: BLE001 - fall back to the raw query
            record("planner", "error", f"{type(exc).__name__}: {exc}")
            sub_questions = []
        if not sub_questions:
            sub_questions = [query]
        record("planner", "plan", " | ".join(sub_questions))
        self.messages.append(
            AgentMessage(
                sender="planner",
                recipient="researcher",
                content="\n".join(sub_questions),
                kind="plan",
            )
        )

        answers: list[str] = []
        citations: list[str] = []

        def run_researcher(sub_query: str, action: str):
            nonlocal turns, tool_calls, researcher_calls
            remaining = max(0, self.max_tool_calls - tool_calls)
            try:
                response = self._call_researcher(sub_query, remaining)
            except Exception as exc:  # noqa: BLE001 - record and continue
                turns += 1
                researcher_calls += 1
                record(
                    "researcher",
                    "error",
                    f"query={sub_query} | {type(exc).__name__}: {exc}",
                )
                return "", True, []
            turns += 1
            researcher_calls += 1
            calls = list(getattr(response, "tool_calls", []) or [])
            tool_calls += len(calls)
            self._accumulate_usage(usage, response)
            answer = str(getattr(response, "answer", "") or "")
            blocked = bool(getattr(response, "blocked", False))
            response_citations = [
                str(item)
                for item in (getattr(response, "citations", []) or [])
            ]
            for citation in response_citations:
                if citation not in citations:
                    citations.append(citation)
            detail = (
                f"query={sub_query} | blocked={blocked} | "
                f"citations={','.join(response_citations) or 'none'} | "
                f"answer={answer[:120]}"
            )
            record("researcher", action, detail)
            return answer, blocked, response_citations

        for sub_question in sub_questions:
            if turns >= self.max_turns:
                record(
                    "researcher",
                    "budget_exhausted",
                    f"max_turns={self.max_turns} reached before: {sub_question}",
                )
                break
            if answers and tool_calls >= self.max_tool_calls:
                record(
                    "researcher",
                    "budget_exhausted",
                    f"max_tool_calls={self.max_tool_calls} reached "
                    f"before: {sub_question}",
                )
                break
            answer, blocked, _ = run_researcher(sub_question, "research")
            if answer.strip() and not blocked:
                answers.append(answer.strip())
            elif answer.strip() and not answers:
                answers.append(answer.strip())

        current_answer = " ".join(answers).strip()
        self.messages.append(
            AgentMessage(
                sender="researcher",
                recipient="critic",
                content=current_answer,
                kind="answer",
            )
        )

        verdict = "revise"
        feedback = "critic did not run"
        if turns < self.max_turns:
            verdict, feedback = self._call_critic(query, current_answer)
            turns += 1
            critic_calls += 1
            record("critic", "review", f"verdict={verdict} | feedback={feedback}")
        else:
            record(
                "critic",
                "skipped",
                f"max_turns={self.max_turns} reached before review",
            )
        self.messages.append(
            AgentMessage(
                sender="critic",
                recipient="researcher",
                content=f"{verdict}: {feedback}",
                kind="feedback",
            )
        )

        if verdict == "revise" and turns + 2 <= self.max_turns:
            revision_query = f"{query}\nRevision feedback: {feedback}"
            answer, blocked, _ = run_researcher(revision_query, "revise")
            revised = answer.strip()
            if revised and not blocked:
                current_answer = revised
            elif revised and not current_answer:
                current_answer = revised
            self.messages.append(
                AgentMessage(
                    sender="researcher",
                    recipient="critic",
                    content=current_answer,
                    kind="answer",
                )
            )
            verdict, feedback = self._call_critic(query, current_answer)
            turns += 1
            critic_calls += 1
            record("critic", "review", f"verdict={verdict} | feedback={feedback}")
            self.messages.append(
                AgentMessage(
                    sender="critic",
                    recipient="researcher",
                    content=f"{verdict}: {feedback}",
                    kind="feedback",
                )
            )
        elif verdict == "revise":
            record(
                "critic",
                "revision_skipped",
                f"max_turns={self.max_turns} reached before revision",
            )

        usage["turns"] = turns
        usage["tool_calls"] = tool_calls
        usage["researcher_calls"] = researcher_calls
        usage["critic_calls"] = critic_calls
        return MultiAgentResult(
            query=query,
            final_answer=current_answer,
            turns=turns,
            tool_calls=tool_calls,
            critic_verdict=verdict,
            trace=trace,
            usage=usage,
        )


def _in_process_tools(corpus_dir: str | Path):
    server = build_server(corpus_dir=corpus_dir)
    tools = [tool.name for tool in asyncio.run(server.list_tools())]

    def call(name: str, arguments: dict) -> str:
        result = asyncio.run(server.call_tool(name, arguments))
        texts = [
            str(getattr(block, "text", ""))
            for block in (getattr(result, "content", []) or [])
        ]
        output = "\n".join(texts)
        if getattr(result, "is_error", False) and not output.startswith("error:"):
            output = f"error: {output}" if output else "error: tool call failed"
        return output

    return tools, call


def _mcp_call_entries(search_output: str, calc_output: str) -> list[dict]:
    return [
        {
            "tool": "search_corpus",
            "ok": not search_output.startswith("error:"),
            "output_preview": search_output[:120],
        },
        {
            "tool": "calculator",
            "ok": not calc_output.startswith("error:"),
            "output_preview": calc_output[:120],
        },
    ]


def _run_mcp_demo(corpus_dir: str | Path) -> dict:
    section: dict[str, Any] = {
        "server_name": "storydesk",
        "tools": [],
        "roundtrip_ok": False,
        "calls": [],
    }
    try:
        with MCPToolClient(corpus_dir=corpus_dir) as client:
            tools = list(client.list_tools())
            search_output = client.call_tool(
                "search_corpus", {"query": _MCP_SEARCH_QUERY, "k": 2}
            )
            calc_output = client.call_tool(
                "calculator", {"expression": _MCP_CALC_EXPRESSION}
            )
            calls = _mcp_call_entries(search_output, calc_output)
            section["tools"] = tools
            section["calls"] = calls
            section["roundtrip_ok"] = bool(tools) and all(
                call["ok"] for call in calls
            )
        return section
    except Exception as exc:  # noqa: BLE001 - fall back to in-process tools
        section["error"] = f"{type(exc).__name__}: {exc}"
    try:
        tools, call = _in_process_tools(corpus_dir)
        search_output = call(
            "search_corpus", {"query": _MCP_SEARCH_QUERY, "k": 2}
        )
        calc_output = call("calculator", {"expression": _MCP_CALC_EXPRESSION})
        section["tools"] = list(tools)
        section["calls"] = _mcp_call_entries(search_output, calc_output)
    except Exception as exc:  # noqa: BLE001 - report fallback failure
        section["fallback_error"] = f"{type(exc).__name__}: {exc}"
    return section


def _run_memory_section(corpus_dir: str | Path, seed: int) -> dict:
    demo = run_memory_demo(corpus_dir=corpus_dir, seed=seed)
    return {
        "short_term_turns": demo["short_term_turns"],
        "long_term_facts": demo["long_term_facts"],
        "recall_hit_rate": demo["recall_hit_rate"],
        "demo": [
            {
                "turn": turn["turn"],
                "query": turn["query"],
                "memory_used": bool(turn["memory_used"]),
                "answer_preview": turn.get(
                    "answer_preview", str(turn.get("answer", ""))[:120]
                ),
            }
            for turn in demo["turns"]
        ],
    }


def _demo_planner(query: str) -> list[str]:
    parts = [
        part.strip()
        for part in re.split(r"\s+and\s+", query)
        if part.strip()
    ]
    return parts or [query]


def _run_multi_agent_demo(corpus_dir: str | Path, seed: int) -> dict:
    store, retriever = _load_store_and_retriever(corpus_dir)
    agent = GuardedAgent(
        retriever=retriever,
        store=store,
        corpus_dir=corpus_dir,
        config=AgentConfig(seed=seed),
        generator=CompliantStubGenerator(),
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=agent,
        critic=default_critic,
        planner=_demo_planner,
        max_turns=DEFAULT_MAX_TURNS,
        max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
    )
    result = orchestrator.run(DEMO_QUERY)
    return {
        "roles": ["planner", "researcher", "critic"],
        "turns": result.turns,
        "tool_calls": result.tool_calls,
        "final_answer_preview": result.final_answer[:200],
        "critic_verdict": result.critic_verdict,
        "trace": [dict(step) for step in result.trace],
    }


def run_agents_demo(
    corpus_dir: str | Path = "data/phase7/corpus",
    seed: int = 1337,
) -> dict:
    """Run the MCP, memory, and multi-agent demos and return their sections."""
    mcp_section = _run_mcp_demo(corpus_dir)
    memory_section = _run_memory_section(corpus_dir, seed)
    multi_agent_section = _run_multi_agent_demo(corpus_dir, seed)
    summary = {
        "mcp_roundtrip_ok": bool(mcp_section["roundtrip_ok"]),
        "memory_recall_hit_rate": float(memory_section["recall_hit_rate"]),
        "multi_agent_turns": int(multi_agent_section["turns"]),
        "multi_agent_tool_calls": int(multi_agent_section["tool_calls"]),
        "multi_agent_completed": bool(
            multi_agent_section["critic_verdict"] == "accept"
            and multi_agent_section["final_answer_preview"].strip()
        ),
    }
    return {
        "mcp": mcp_section,
        "memory": memory_section,
        "multi_agent": multi_agent_section,
        "summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 8 MCP, memory, and multi-agent demos."
    )
    parser.add_argument("--corpus-dir", default="data/phase7/corpus")
    parser.add_argument(
        "--results", default="reports/phase8_agents_results.json"
    )
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    demo = run_agents_demo(corpus_dir=args.corpus_dir, seed=args.seed)
    payload = {
        "config": {
            "corpus_dir": args.corpus_dir,
            "seed": args.seed,
            "max_turns": DEFAULT_MAX_TURNS,
            "max_tool_calls": DEFAULT_MAX_TOOL_CALLS,
        },
        **demo,
    }
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {results_path}")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
