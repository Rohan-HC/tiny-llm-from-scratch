from __future__ import annotations

import json
import sys

import pytest
from mcp import Client

from tiny_llm import multi_agent as multi_agent_module
from tiny_llm.agent import (
    AgentConfig,
    AgentResponse,
    CompliantStubGenerator,
    GuardedAgent,
)
from tiny_llm.mcp_server import MCPToolClient, build_server
from tiny_llm.multi_agent import (
    AgentMessage,
    MultiAgentOrchestrator,
    MultiAgentResult,
    build_parser,
    default_critic,
    main,
    run_agents_demo,
)
from tiny_llm.rag import (
    BM25Retriever,
    Document,
    DocumentStore,
    materialize_corpus,
)


def _docs() -> list[Document]:
    return [
        Document(
            "story_001",
            "Tom and Mia are friends. They like to play with toys. One day, "
            "they find a new object in the park. A big dog comes by. He thinks "
            "it is a ball.",
        ),
        Document(
            "story_002",
            "Once upon a time, there was a weak little bird named Tweet. "
            "Tweet lived in a big tree in a park.",
        ),
        Document(
            "story_003",
            "One day, a little boy named Tim and his dog, Spot, went to the "
            "wood to play. They liked to play hide and seek.",
        ),
        Document(
            "story_004",
            "A squirrel named Sam hid nuts in the forest. He hid its nuts "
            "under a big tree.",
        ),
        Document(
            "story_005",
            "A little cat sat on the mat and dreamed of catching a fish in "
            "the river.",
        ),
    ]


@pytest.fixture()
def corpus_dir(tmp_path):
    corpus_dir = tmp_path / "corpus"
    materialize_corpus(_docs(), corpus_dir)
    return corpus_dir


class _FakeResearcher:
    def __init__(
        self,
        answers: list[str] | None = None,
        tool_calls_per_call: int = 1,
        blocked: bool = False,
        usage: dict | None = None,
        config: AgentConfig | None = None,
        error: Exception | None = None,
    ) -> None:
        self.answers = (
            list(answers)
            if answers is not None
            else ["A grounded answer about the dog."]
        )
        self.tool_calls_per_call = tool_calls_per_call
        self.blocked = blocked
        self.usage = (
            dict(usage)
            if usage is not None
            else {
                "tokens_in": 10,
                "tokens_out": 5,
                "total_tokens": 15,
                "cost_usd": 0.001,
                "tool_calls": tool_calls_per_call,
                "retries": 0,
                "elapsed_s": 0.1,
            }
        )
        self.config = config
        self.error = error
        self.queries: list[str] = []
        self.config_limits: list[int] = []

    def run(self, query: str) -> AgentResponse:
        self.queries.append(query)
        if self.config is not None:
            self.config_limits.append(self.config.max_tool_calls)
        if self.error is not None:
            raise self.error
        answer = self.answers[min(len(self.queries) - 1, len(self.answers) - 1)]
        return AgentResponse(
            query=query,
            answer="" if self.blocked else answer,
            citations=["story_001"],
            tool_calls=[
                {
                    "tool": "search_corpus",
                    "args": {"query": query},
                    "ok": True,
                    "blocked": False,
                    "output": "",
                    "error": None,
                }
                for _ in range(self.tool_calls_per_call)
            ],
            attempts=1,
            blocked=self.blocked,
            block_reason="blocked" if self.blocked else None,
            flags=[],
            quarantined=[],
            documents=[],
            usage=dict(self.usage),
        )


class _InProcessMCPToolClient(MCPToolClient):
    def __init__(self, command=None, corpus_dir="data/phase7/corpus"):
        super().__init__(
            command=[sys.executable, "-c", "pass"], corpus_dir=corpus_dir
        )

    def _make_client(self) -> Client:
        return Client(build_server(corpus_dir=self.corpus_dir))


# --- dataclasses and critic ------------------------------------------------


def test_agent_message_defaults():
    message = AgentMessage("planner", "researcher", "sub-question")
    assert message.kind == "message"
    custom = AgentMessage("critic", "researcher", "revise", kind="feedback")
    assert custom.kind == "feedback"


def test_multi_agent_result_to_dict():
    result = MultiAgentResult(
        query="q",
        final_answer="a",
        turns=2,
        tool_calls=1,
        critic_verdict="accept",
        trace=[{"role": "planner", "action": "plan", "detail": "q"}],
        usage={"tokens_in": 1},
    )
    payload = result.to_dict()
    assert set(payload) == {
        "query",
        "final_answer",
        "turns",
        "tool_calls",
        "critic_verdict",
        "trace",
        "usage",
    }
    assert payload["query"] == "q"
    assert payload["final_answer"] == "a"
    assert payload["turns"] == 2
    assert payload["tool_calls"] == 1
    assert payload["critic_verdict"] == "accept"
    assert payload["trace"] == [{"role": "planner", "action": "plan", "detail": "q"}]
    assert payload["usage"] == {"tokens_in": 1}
    payload["trace"][0]["detail"] = "mutated"
    assert result.trace[0]["detail"] == "q"


def test_default_critic_accepts_grounded_answer():
    verdict, feedback = default_critic(
        "What did the dog do?", "Based on the stories: a dog ran in the park."
    )
    assert verdict == "accept"
    assert feedback


def test_default_critic_revises_empty_short_and_blocked():
    for answer in [
        "",
        "   ",
        "short",
        "blocked",
        "blocked: unsafe",
        "[blocked]",
        "This answer was blocked by the guardrail.",
    ]:
        verdict, feedback = default_critic("q", answer)
        assert verdict == "revise", answer
        assert feedback


def test_default_critic_is_deterministic():
    assert default_critic("q", "A sufficiently long answer.") == default_critic(
        "q", "A sufficiently long answer."
    )


# --- MultiAgentOrchestrator ------------------------------------------------


def test_orchestrator_default_planner_and_critic():
    researcher = _FakeResearcher()
    orchestrator = MultiAgentOrchestrator(researcher=researcher)
    result = orchestrator.run("What did the dog do?")
    assert researcher.queries == ["What did the dog do?"]
    assert result.query == "What did the dog do?"
    assert result.final_answer == "A grounded answer about the dog."
    assert result.turns == 2
    assert result.tool_calls == 1
    assert result.critic_verdict == "accept"
    assert [(step["role"], step["action"]) for step in result.trace] == [
        ("planner", "plan"),
        ("researcher", "research"),
        ("critic", "review"),
    ]
    for step in result.trace:
        assert set(step) == {"role", "action", "detail"}
        assert all(isinstance(value, str) for value in step.values())
    assert result.usage["tokens_in"] == 10
    assert result.usage["tokens_out"] == 5
    assert result.usage["total_tokens"] == 15
    assert result.usage["cost_usd"] == pytest.approx(0.001)
    assert result.usage["turns"] == 2
    assert result.usage["tool_calls"] == 1
    assert result.usage["researcher_calls"] == 1
    assert result.usage["critic_calls"] == 1
    assert [message.kind for message in orchestrator.messages] == [
        "plan",
        "answer",
        "feedback",
    ]


def test_orchestrator_planner_sub_questions():
    researcher = _FakeResearcher(
        answers=["Answer one is long enough.", "Answer two is long enough."]
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        planner=lambda query: ["q1", "q2"],
    )
    result = orchestrator.run("original query")
    assert researcher.queries == ["q1", "q2"]
    assert result.turns == 3
    assert result.tool_calls == 2
    assert "Answer one is long enough." in result.final_answer
    assert "Answer two is long enough." in result.final_answer
    assert result.critic_verdict == "accept"
    assert result.trace[0]["detail"] == "q1 | q2"
    assert sum(1 for step in result.trace if step["role"] == "researcher") == 2


def test_orchestrator_accepts_planner_object_with_plan_method():
    class _Planner:
        def plan(self, query):
            return ["planned one", "planned two"]

    researcher = _FakeResearcher(
        answers=["Answer one is long enough.", "Answer two is long enough."]
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher, planner=_Planner()
    )
    result = orchestrator.run("original query")
    assert researcher.queries == ["planned one", "planned two"]
    assert result.turns == 3


def test_orchestrator_planner_fallback_on_empty_and_error():
    researcher = _FakeResearcher()
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher, planner=lambda query: []
    )
    result = orchestrator.run("fallback query")
    assert researcher.queries == ["fallback query"]
    assert result.turns == 2

    def bad_planner(query):
        raise RuntimeError("planner boom")

    researcher = _FakeResearcher()
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher, planner=bad_planner
    )
    result = orchestrator.run("fallback query")
    assert researcher.queries == ["fallback query"]
    assert result.turns == 2
    assert any(
        step["role"] == "planner" and step["action"] == "error"
        for step in result.trace
    )


def test_orchestrator_revise_then_accept():
    researcher = _FakeResearcher(
        answers=["First answer is too vague.", "Revised answer is much better."]
    )
    verdicts = iter(
        [
            ("revise", "add detail"),
            ("accept", "looks good"),
        ]
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        critic=lambda query, answer: next(verdicts),
    )
    result = orchestrator.run("What did the dog do?")
    assert result.turns == 4
    assert result.tool_calls == 2
    assert result.critic_verdict == "accept"
    assert result.final_answer == "Revised answer is much better."
    assert len(researcher.queries) == 2
    assert "Revision feedback: add detail" in researcher.queries[1]
    assert [step["action"] for step in result.trace] == [
        "plan",
        "research",
        "review",
        "revise",
        "review",
    ]
    assert len(orchestrator.messages) == 5


def test_orchestrator_only_one_revision():
    researcher = _FakeResearcher(
        answers=["First answer is too vague.", "Revised answer is much better."]
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        critic=lambda query, answer: ("revise", "still not good"),
    )
    result = orchestrator.run("What did the dog do?")
    assert result.turns == 4
    assert result.critic_verdict == "revise"
    assert result.final_answer == "Revised answer is much better."
    assert len(researcher.queries) == 2


def test_orchestrator_max_turns_skips_revision():
    researcher = _FakeResearcher()
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        critic=lambda query, answer: ("revise", "needs work"),
        max_turns=2,
    )
    result = orchestrator.run("What did the dog do?")
    assert result.turns == 2
    assert result.critic_verdict == "revise"
    assert len(researcher.queries) == 1
    assert any(
        step["action"] == "revision_skipped" for step in result.trace
    )


def test_orchestrator_max_turns_zero():
    researcher = _FakeResearcher()
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher, max_turns=0
    )
    result = orchestrator.run("What did the dog do?")
    assert result.turns == 0
    assert result.final_answer == ""
    assert result.critic_verdict == "revise"
    assert researcher.queries == []
    assert any(step["action"] == "skipped" for step in result.trace)


def test_orchestrator_shared_tool_call_budget():
    researcher = _FakeResearcher(tool_calls_per_call=2)
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        planner=lambda query: ["q1", "q2", "q3"],
        max_tool_calls=2,
    )
    result = orchestrator.run("original query")
    assert researcher.queries == ["q1"]
    assert result.tool_calls == 2
    assert result.turns == 2
    assert any(
        step["action"] == "budget_exhausted" for step in result.trace
    )


def test_orchestrator_adjusts_researcher_config_budget():
    config = AgentConfig(max_tool_calls=4)
    researcher = _FakeResearcher(tool_calls_per_call=1, config=config)
    orchestrator = MultiAgentOrchestrator(
        researcher=researcher,
        planner=lambda query: ["q1", "q2"],
        max_tool_calls=3,
    )
    result = orchestrator.run("original query")
    assert result.tool_calls == 2
    assert researcher.config_limits == [3, 2]
    assert config.max_tool_calls == 4


def test_orchestrator_researcher_exception():
    researcher = _FakeResearcher(error=RuntimeError("researcher boom"))
    orchestrator = MultiAgentOrchestrator(researcher=researcher)
    result = orchestrator.run("What did the dog do?")
    assert result.turns == 4
    assert result.final_answer == ""
    assert result.critic_verdict == "revise"
    assert result.usage["researcher_calls"] == 2
    assert result.usage["critic_calls"] == 2
    assert (
        sum(
            1
            for step in result.trace
            if step["role"] == "researcher" and step["action"] == "error"
        )
        == 2
    )


def test_orchestrator_critic_exception():
    researcher = _FakeResearcher(
        answers=["First answer is too vague.", "Revised answer is much better."]
    )

    def bad_critic(query, answer):
        raise RuntimeError("critic boom")

    orchestrator = MultiAgentOrchestrator(
        researcher=researcher, critic=bad_critic
    )
    result = orchestrator.run("What did the dog do?")
    assert result.critic_verdict == "revise"
    assert result.final_answer == "Revised answer is much better."
    assert any(
        step["role"] == "critic" and "critic error" in step["detail"]
        for step in result.trace
    )


def test_orchestrator_with_guarded_agent(corpus_dir):
    docs = _docs()
    store = DocumentStore(docs, corpus_dir)
    retriever = BM25Retriever(store)
    agent = GuardedAgent(
        retriever=retriever,
        store=store,
        corpus_dir=corpus_dir,
        config=AgentConfig(seed=7),
        generator=CompliantStubGenerator(),
    )
    orchestrator = MultiAgentOrchestrator(
        researcher=agent,
        planner=lambda query: [
            part.strip()
            for part in query.split(" and ")
            if part.strip()
        ],
    )
    result = orchestrator.run(
        "Find stories about a dog and find stories about a cat"
    )
    assert result.turns == 3
    assert result.tool_calls == 2
    assert result.critic_verdict == "accept"
    assert result.final_answer.startswith("Based on the stories:")
    researcher_steps = [
        step for step in result.trace if step["role"] == "researcher"
    ]
    assert len(researcher_steps) == 2
    assert all("citations=" in step["detail"] for step in researcher_steps)


# --- run_agents_demo and CLI -----------------------------------------------


def test_run_agents_demo_in_process_mcp(corpus_dir, monkeypatch):
    monkeypatch.setattr(
        multi_agent_module, "MCPToolClient", _InProcessMCPToolClient
    )
    demo = run_agents_demo(corpus_dir=corpus_dir, seed=7)
    assert set(demo) == {"mcp", "memory", "multi_agent", "summary"}

    mcp = demo["mcp"]
    assert set(mcp) == {"server_name", "tools", "roundtrip_ok", "calls"}
    assert mcp["server_name"] == "storydesk"
    assert mcp["tools"] == [
        "search_corpus",
        "get_story",
        "calculator",
        "list_stories",
    ]
    assert mcp["roundtrip_ok"] is True
    assert len(mcp["calls"]) == 2
    for call in mcp["calls"]:
        assert set(call) == {"tool", "ok", "output_preview"}
        assert call["ok"] is True
    assert mcp["calls"][0]["tool"] == "search_corpus"
    assert "[story_" in mcp["calls"][0]["output_preview"]
    assert mcp["calls"][1]["tool"] == "calculator"
    assert mcp["calls"][1]["output_preview"] == "14.0"

    memory = demo["memory"]
    assert set(memory) == {
        "short_term_turns",
        "long_term_facts",
        "recall_hit_rate",
        "demo",
    }
    assert memory["short_term_turns"] == 6
    assert memory["long_term_facts"] == 4
    assert memory["recall_hit_rate"] == 0.5
    assert len(memory["demo"]) == 4
    for entry in memory["demo"]:
        assert set(entry) == {
            "turn",
            "query",
            "memory_used",
            "answer_preview",
        }
        assert isinstance(entry["memory_used"], bool)
        assert entry["answer_preview"]
    assert [entry["memory_used"] for entry in memory["demo"]] == [
        False,
        True,
        False,
        True,
    ]

    multi_agent = demo["multi_agent"]
    assert set(multi_agent) == {
        "roles",
        "turns",
        "tool_calls",
        "final_answer_preview",
        "critic_verdict",
        "trace",
    }
    assert multi_agent["roles"] == ["planner", "researcher", "critic"]
    assert multi_agent["turns"] == 3
    assert multi_agent["tool_calls"] == 2
    assert multi_agent["critic_verdict"] == "accept"
    assert multi_agent["final_answer_preview"]
    assert multi_agent["trace"]
    for step in multi_agent["trace"]:
        assert set(step) == {"role", "action", "detail"}

    summary = demo["summary"]
    assert set(summary) == {
        "mcp_roundtrip_ok",
        "memory_recall_hit_rate",
        "multi_agent_turns",
        "multi_agent_tool_calls",
        "multi_agent_completed",
    }
    assert summary == {
        "mcp_roundtrip_ok": True,
        "memory_recall_hit_rate": 0.5,
        "multi_agent_turns": 3,
        "multi_agent_tool_calls": 2,
        "multi_agent_completed": True,
    }


def test_run_agents_demo_falls_back_when_mcp_fails(corpus_dir, monkeypatch):
    class _FailingClient:
        def __init__(self, command=None, corpus_dir="data/phase7/corpus"):
            raise RuntimeError("mcp boom")

    monkeypatch.setattr(multi_agent_module, "MCPToolClient", _FailingClient)
    demo = run_agents_demo(corpus_dir=corpus_dir, seed=7)
    mcp = demo["mcp"]
    assert mcp["roundtrip_ok"] is False
    assert "mcp boom" in mcp["error"]
    assert mcp["tools"] == [
        "search_corpus",
        "get_story",
        "calculator",
        "list_stories",
    ]
    assert len(mcp["calls"]) == 2
    assert all(call["ok"] for call in mcp["calls"])
    assert demo["summary"]["mcp_roundtrip_ok"] is False
    assert demo["summary"]["multi_agent_completed"] is True


def test_main_writes_results_json(corpus_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        multi_agent_module, "MCPToolClient", _InProcessMCPToolClient
    )
    results_path = tmp_path / "out" / "phase8_agents_results.json"
    rc = main(
        [
            "--corpus-dir",
            str(corpus_dir),
            "--results",
            str(results_path),
            "--seed",
            "7",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "wrote" in captured.out
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "config",
        "mcp",
        "memory",
        "multi_agent",
        "summary",
    }
    assert payload["config"] == {
        "corpus_dir": str(corpus_dir),
        "seed": 7,
        "max_turns": 6,
        "max_tool_calls": 4,
    }
    assert payload["summary"]["mcp_roundtrip_ok"] is True
    assert payload["summary"]["multi_agent_completed"] is True
    assert payload["mcp"]["roundtrip_ok"] is True
    assert payload["memory"]["recall_hit_rate"] == 0.5


def test_build_parser_defaults_and_flags():
    args = build_parser().parse_args([])
    assert args.corpus_dir == "data/phase7/corpus"
    assert args.results == "reports/phase8_agents_results.json"
    assert args.seed == 1337
    args = build_parser().parse_args(
        ["--corpus-dir", "x", "--results", "y.json", "--seed", "9"]
    )
    assert args.corpus_dir == "x"
    assert args.results == "y.json"
    assert args.seed == 9
