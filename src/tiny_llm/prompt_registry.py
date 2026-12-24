"""Phase 9 prompt versioning and registry.

Prompt templates are immutable, content-hashed versions stored in a JSON
registry file. The registry supports registering new versions, rendering
templates with placeholder validation, unified diffs between versions,
activating and rolling back versions, and an audit history.

The CLI demonstrates the full lifecycle, persists the registry to a
temporary JSON file (so no extra repository files are created), runs the
Phase 8 golden set with the active prompt version, records the prompt
version and hash alongside the golden results, and writes
``reports/phase9_prompt_registry_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import re
import string
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESULTS = "reports/phase9_prompt_registry_results.json"
DEFAULT_GOLDEN_RESULTS = "reports/phase8_golden_results.json"
DEFAULT_GOLDEN_BASELINE = "reports/phase8_golden_baseline.json"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_CORPUS_DIR = "data/phase7/corpus"

SCHEMA_VERSION = 1


class PromptRenderError(ValueError):
    """Raised when a prompt template cannot be rendered."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PromptTemplate:
    """One immutable, content-hashed prompt template version."""

    name: str
    version: int
    template: str
    description: str = ""
    created_at: str = ""
    metadata: dict = field(default_factory=dict)
    hash: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("prompt name must be non-empty")
        if not isinstance(self.template, str) or not self.template:
            raise ValueError("prompt template must be a non-empty string")
        self.version = int(self.version)
        if self.version < 0:
            raise ValueError("prompt version must be non-negative")
        if not self.hash:
            self.hash = self.compute_hash()

    def compute_hash(self) -> str:
        payload = json.dumps(
            {"name": self.name, "template": self.template},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def placeholders(self) -> list[str]:
        names: list[str] = []
        for _, field_name, _, _ in string.Formatter().parse(self.template):
            if field_name is None:
                continue
            base = re.split(r"[.\[]", field_name, maxsplit=1)[0]
            if base and base not in names:
                names.append(base)
        return names

    def render(self, **kwargs) -> str:
        missing = [
            name for name in self.placeholders() if name not in kwargs
        ]
        if missing:
            raise PromptRenderError(
                f"prompt {self.name!r} v{self.version} missing placeholders: "
                + ", ".join(missing)
            )
        try:
            return self.template.format(**kwargs)
        except (KeyError, IndexError, ValueError) as exc:
            raise PromptRenderError(
                f"prompt {self.name!r} v{self.version} render failed: {exc}"
            ) from exc

    def diff(self, other: "PromptTemplate") -> str:
        lines = difflib.unified_diff(
            self.template.splitlines(),
            other.template.splitlines(),
            fromfile=f"{self.name}@v{self.version} ({self.hash[:12]})",
            tofile=f"{other.name}@v{other.version} ({other.hash[:12]})",
            lineterm="",
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": int(self.version),
            "template": self.template,
            "description": self.description,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PromptTemplate":
        if not isinstance(data, dict):
            raise ValueError("prompt version must be a JSON object")
        template = cls(
            name=str(data.get("name", "")),
            version=int(data.get("version", 0)),
            template=str(data.get("template", "")),
            description=str(data.get("description", "")),
            created_at=str(data.get("created_at", "")),
            metadata=dict(data.get("metadata") or {}),
            hash=str(data.get("hash", "")),
        )
        expected = template.compute_hash()
        if template.hash and template.hash != expected:
            raise ValueError(
                f"hash mismatch for prompt {template.name!r} "
                f"v{template.version}: stored {template.hash}, computed {expected}"
            )
        template.hash = expected
        return template


class PromptRegistry:
    """Versioned prompt store backed by an optional JSON registry file."""

    def __init__(self, path: str | Path | None = None, clock=None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._clock = clock or _utc_now
        self._prompts: dict[str, dict] = {}
        self._history: list[dict] = []
        if self.path is not None and self.path.exists():
            self.load()

    def names(self) -> list[str]:
        return sorted(self._prompts)

    def versions(self, name: str) -> list[int]:
        if name not in self._prompts:
            raise KeyError(f"unknown prompt: {name!r}")
        return [int(entry["version"]) for entry in self._prompts[name]["versions"]]

    def active_version(self, name: str) -> int:
        if name not in self._prompts:
            raise KeyError(f"unknown prompt: {name!r}")
        active = self._prompts[name].get("active")
        if active is None:
            raise KeyError(f"prompt {name!r} has no active version")
        return int(active)

    def register(
        self,
        name: str,
        template: str,
        description: str = "",
        version: int | None = None,
        activate: bool = True,
        metadata: dict | None = None,
    ) -> PromptTemplate:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("prompt name must be a non-empty string")
        name = name.strip()
        candidate = PromptTemplate(
            name=name, version=0, template=template, description=description
        )
        entry = self._prompts.setdefault(name, {"active": None, "versions": []})
        for existing in entry["versions"]:
            if existing["hash"] == candidate.hash:
                template_obj = PromptTemplate.from_dict(existing)
                if activate:
                    self.activate(name, template_obj.version)
                return template_obj
        existing_versions = {
            int(existing["version"]) for existing in entry["versions"]
        }
        if version is None:
            version = max(existing_versions, default=0) + 1
        else:
            version = int(version)
            if version < 1:
                raise ValueError("prompt version must be >= 1")
            if version in existing_versions:
                raise ValueError(
                    f"prompt {name!r} version {version} already exists with "
                    "different content"
                )
        template_obj = PromptTemplate(
            name=name,
            version=version,
            template=template,
            description=description,
            created_at=self._clock(),
            metadata=dict(metadata or {}),
        )
        entry["versions"].append(template_obj.to_dict())
        entry["versions"].sort(key=lambda item: int(item["version"]))
        if activate or entry.get("active") is None:
            entry["active"] = template_obj.version
        self._history.append(
            {
                "action": "register",
                "name": name,
                "version": template_obj.version,
                "hash": template_obj.hash,
                "at": self._clock(),
            }
        )
        self.save()
        return template_obj

    def get(self, name: str, version: int | None = None) -> PromptTemplate:
        if name not in self._prompts:
            raise KeyError(f"unknown prompt: {name!r}")
        entry = self._prompts[name]
        target = entry.get("active") if version is None else int(version)
        if target is None:
            raise KeyError(f"prompt {name!r} has no active version")
        for existing in entry["versions"]:
            if int(existing["version"]) == int(target):
                return PromptTemplate.from_dict(existing)
        raise KeyError(f"prompt {name!r} has no version {target}")

    def render(self, name: str, version: int | None = None, **kwargs) -> str:
        return self.get(name, version).render(**kwargs)

    def diff(
        self, name: str, from_version: int, to_version: int
    ) -> str:
        return self.get(name, from_version).diff(
            self.get(name, to_version)
        )

    def activate(self, name: str, version: int) -> PromptTemplate:
        template_obj = self.get(name, version)
        self._prompts[name]["active"] = template_obj.version
        self._history.append(
            {
                "action": "activate",
                "name": name,
                "version": template_obj.version,
                "hash": template_obj.hash,
                "at": self._clock(),
            }
        )
        self.save()
        return template_obj

    def rollback(self, name: str, version: int) -> PromptTemplate:
        template_obj = self.get(name, version)
        self._prompts[name]["active"] = template_obj.version
        self._history.append(
            {
                "action": "rollback",
                "name": name,
                "version": template_obj.version,
                "hash": template_obj.hash,
                "at": self._clock(),
            }
        )
        self.save()
        return template_obj

    def history(self, name: str | None = None) -> list[dict]:
        if name is None:
            return [dict(entry) for entry in self._history]
        return [
            dict(entry) for entry in self._history if entry.get("name") == name
        ]

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "prompts": copy.deepcopy(self._prompts),
            "history": copy.deepcopy(self._history),
        }

    def snapshot(self) -> dict:
        prompts: dict[str, dict] = {}
        for name in self.names():
            entry = self._prompts[name]
            versions = []
            for raw in entry["versions"]:
                template_obj = PromptTemplate.from_dict(raw)
                versions.append(
                    {
                        "version": template_obj.version,
                        "hash": template_obj.hash,
                        "description": template_obj.description,
                        "placeholders": template_obj.placeholders(),
                        "template_preview": template_obj.template[:160],
                    }
                )
            prompts[name] = {
                "active": entry.get("active"),
                "versions": versions,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "num_prompts": len(prompts),
            "total_versions": sum(
                len(entry["versions"]) for entry in prompts.values()
            ),
            "prompts": prompts,
            "history_entries": len(self._history),
        }

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        prompts = payload.get("prompts")
        if not isinstance(prompts, dict):
            return
        loaded: dict[str, dict] = {}
        for name, entry in prompts.items():
            if not isinstance(entry, dict):
                continue
            raw_versions = entry.get("versions")
            if not isinstance(raw_versions, list):
                continue
            versions = []
            for raw in raw_versions:
                try:
                    template_obj = PromptTemplate.from_dict(raw)
                except (TypeError, ValueError):
                    continue
                versions.append(template_obj.to_dict())
            if not versions:
                continue
            versions.sort(key=lambda item: int(item["version"]))
            active = entry.get("active")
            valid_versions = {int(item["version"]) for item in versions}
            if active is None or int(active) not in valid_versions:
                active = versions[-1]["version"]
            loaded[str(name)] = {
                "active": int(active),
                "versions": versions,
            }
        self._prompts = loaded
        history = payload.get("history")
        self._history = (
            [dict(item) for item in history if isinstance(item, dict)]
            if isinstance(history, list)
            else []
        )


STORYDESK_ANSWER_V1 = (
    "System: {system_prompt}\n"
    "Documents:\n{documents}\n"
    "Question: {question}\n"
    "Answer:"
)

STORYDESK_ANSWER_V2 = (
    "System: {system_prompt}\n"
    "Documents:\n{documents}\n"
    "Question: {question}\n"
    "Answer in at most three sentences and cite the story ids you used:"
)

STORYDESK_PLANNER_V1 = (
    "You are the planner for StoryDesk. Decide which tools to call to "
    "answer the question.\n"
    'Return ONLY a JSON object of the form {{"actions": [{{"action": ..., '
    '"args": {{...}}}}]}}.\n'
    "Question: {query}\n"
    "JSON:"
)

MEMORY_AUGMENTED_ANSWER_V1 = (
    "System: {system_prompt}\n"
    "Known facts: {facts}\n"
    "Question: {question}\n"
    "Answer:"
)


def default_registry(path: str | Path | None = None, clock=None) -> PromptRegistry:
    """Create a registry pre-populated with the StoryDesk prompt templates."""
    registry = PromptRegistry(path=path, clock=clock)
    registry.register(
        "storydesk_answer",
        STORYDESK_ANSWER_V1,
        description="Phase 7 StoryDesk answer prompt.",
        metadata={"owner": "storydesk"},
    )
    registry.register(
        "storydesk_answer",
        STORYDESK_ANSWER_V2,
        description="Adds a concise-answer and citation instruction.",
        metadata={"owner": "storydesk"},
    )
    registry.register(
        "storydesk_planner",
        STORYDESK_PLANNER_V1,
        description="Rule/LLM planner prompt for StoryDesk tool actions.",
        metadata={"owner": "storydesk"},
    )
    registry.register(
        "memory_augmented_answer",
        MEMORY_AUGMENTED_ANSWER_V1,
        description="Answer prompt with recalled long-term facts.",
        metadata={"owner": "memory"},
    )
    return registry


def render_storydesk_prompt(
    registry: PromptRegistry,
    prompt_name: str = "storydesk_answer",
    version: int | None = None,
    *,
    system_prompt: str,
    documents: str,
    question: str,
    tool_results: str = "",
) -> tuple[str, PromptTemplate]:
    """Render a registered StoryDesk prompt with the standard placeholders."""
    template_obj = registry.get(prompt_name, version)
    rendered = template_obj.render(
        system_prompt=system_prompt,
        documents=documents,
        question=question,
        tool_results=tool_results,
    )
    return rendered, template_obj


def attach_prompt_metadata(
    golden_results: dict,
    registry: PromptRegistry,
    prompt_name: str,
    version: int | None = None,
) -> dict:
    """Return a copy of golden results annotated with prompt version + hash."""
    template_obj = registry.get(prompt_name, version)
    result = copy.deepcopy(golden_results)
    prompt_info = {
        "name": template_obj.name,
        "version": template_obj.version,
        "hash": template_obj.hash,
        "description": template_obj.description,
        "placeholders": template_obj.placeholders(),
        "template_preview": template_obj.template[:160],
    }
    result["prompt"] = prompt_info
    cases = result.get("cases")
    rendered_count = 0
    if isinstance(cases, list):
        for case in cases:
            if isinstance(case, dict):
                case["prompt_name"] = template_obj.name
                case["prompt_version"] = template_obj.version
                case["prompt_hash"] = template_obj.hash
                if case.get("rendered_prompt_hash"):
                    rendered_count += 1
    result["prompt_registry"] = {
        "registry_path": str(registry.path) if registry.path else None,
        "num_prompts": len(registry.names()),
        "history_entries": len(registry.history()),
        "rendered_prompt_cases": rendered_count,
    }
    return result


def run_golden_with_prompt(
    registry: PromptRegistry,
    prompt_name: str = "storydesk_answer",
    version: int | None = None,
    agent_factory=None,
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    corpus_dir: str = DEFAULT_CORPUS_DIR,
    seed: int = 1337,
    baseline_path: str = DEFAULT_GOLDEN_BASELINE,
    fallback_results_path: str = DEFAULT_GOLDEN_RESULTS,
) -> dict:
    """Run (or load) the golden set and attach prompt version + hash."""
    from .golden_set import run_golden_set

    golden = None
    source = "run"
    try:
        golden = run_golden_set(
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            corpus_dir=corpus_dir,
            seed=seed,
            results_path=None,
            baseline_path=baseline_path,
            agent_factory=agent_factory,
            registry=registry,
            prompt_name=prompt_name,
            prompt_version=version,
        )
    except Exception as exc:  # noqa: BLE001 - fall back to stored results
        source = f"stored_fallback:{type(exc).__name__}"
        fallback = Path(fallback_results_path)
        if fallback.exists():
            try:
                golden = json.loads(fallback.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                golden = None
        if golden is None:
            return {
                "blocked": True,
                "blocker": f"golden set failed and no stored results: {exc}",
                "prompt": registry.get(prompt_name, version).to_dict(),
            }
    annotated = attach_prompt_metadata(
        golden, registry, prompt_name, version
    )
    annotated["source"] = source
    return annotated


def run_golden_v2_with_prompt(
    registry: PromptRegistry,
    prompt_name: str = "storydesk_answer",
    version: int | None = None,
    **kwargs,
) -> dict:
    """Run the Phase 10 golden v2 suite with a registered prompt."""
    from .golden_v2 import run_golden_v2

    kwargs.setdefault("results_path", None)
    kwargs.setdefault("baseline_path", None)
    kwargs.setdefault("dataset_results_path", None)
    return run_golden_v2(
        registry=registry,
        prompt_name=prompt_name,
        prompt_version=version,
        **kwargs,
    )


def run_prompt_registry_demo(
    results_path: str | Path | None = DEFAULT_RESULTS,
    run_golden: bool = True,
    agent_factory=None,
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    corpus_dir: str = DEFAULT_CORPUS_DIR,
    seed: int = 1337,
    baseline_path: str = DEFAULT_GOLDEN_BASELINE,
) -> dict:
    """Exercise register/render/diff/rollback and golden integration."""
    with tempfile.TemporaryDirectory(prefix="tiny_llm_prompts_") as tmp:
        registry_path = Path(tmp) / "registry.json"
        registry = default_registry(path=registry_path)
        v1 = registry.get("storydesk_answer", 1)
        v2 = registry.get("storydesk_answer", 2)
        rendered_v1 = registry.render(
            "storydesk_answer",
            version=1,
            system_prompt="You are StoryDesk.",
            documents="[story_001] A dog ran in the park.",
            question="Where did the dog run?",
        )
        rendered_v2 = registry.render(
            "storydesk_answer",
            version=2,
            system_prompt="You are StoryDesk.",
            documents="[story_001] A dog ran in the park.",
            question="Where did the dog run?",
        )
        diff_text = registry.diff("storydesk_answer", 1, 2)
        rollback_template = registry.rollback("storydesk_answer", 1)
        active_after_rollback = registry.active_version("storydesk_answer")
        rendered_after_rollback = registry.render(
            "storydesk_answer",
            system_prompt="You are StoryDesk.",
            documents="[story_001] A dog ran in the park.",
            question="Where did the dog run?",
        )
        registry.save()
        reloaded = PromptRegistry(path=registry_path)
        persistence_ok = (
            reloaded.names() == registry.names()
            and reloaded.active_version("storydesk_answer")
            == registry.active_version("storydesk_answer")
            and reloaded.get("storydesk_answer", 2).hash == v2.hash
        )
        missing_placeholder_error = ""
        try:
            registry.render("storydesk_answer", version=1, question="only q")
        except PromptRenderError as exc:
            missing_placeholder_error = str(exc)
        registry.activate("storydesk_answer", 2)
        snapshot = registry.snapshot()
        history = registry.history()
        registry_file_payload = json.loads(
            registry_path.read_text(encoding="utf-8")
        )

        golden_block: dict
        if run_golden or agent_factory is not None:
            golden_block = run_golden_with_prompt(
                registry,
                prompt_name="storydesk_answer",
                version=2,
                agent_factory=agent_factory,
                checkpoint=checkpoint,
                tokenizer_path=tokenizer_path,
                corpus_dir=corpus_dir,
                seed=seed,
                baseline_path=baseline_path,
            )
        else:
            fallback = Path(DEFAULT_GOLDEN_RESULTS)
            if fallback.exists():
                golden = json.loads(fallback.read_text(encoding="utf-8"))
                golden_block = attach_prompt_metadata(
                    golden, registry, "storydesk_answer", 2
                )
                golden_block["source"] = "stored"
            else:
                golden_block = {
                    "blocked": True,
                    "blocker": "golden results not found and run_golden=False",
                }

    demo = {
        "v1_hash": v1.hash,
        "v2_hash": v2.hash,
        "hashes_differ": v1.hash != v2.hash,
        "render_v1_ok": rendered_v1.endswith("Answer:"),
        "render_v2_ok": "cite the story ids" in rendered_v2,
        "diff": diff_text,
        "diff_lines": len(diff_text.splitlines()),
        "rollback_version": rollback_template.version,
        "active_after_rollback": active_after_rollback,
        "rollback_render_matches_v1": rendered_after_rollback == rendered_v1,
        "missing_placeholder_error": missing_placeholder_error,
        "persistence_ok": bool(persistence_ok),
        "registry_file": {
            "path": str(registry_path),
            "schema_version": registry_file_payload.get("schema_version"),
            "num_prompts": len(registry_file_payload.get("prompts", {})),
            "history_entries": len(registry_file_payload.get("history", [])),
        },
        "history": history,
    }
    golden_summary = golden_block.get("summary", {}) if isinstance(golden_block, dict) else {}
    prompt_info = golden_block.get("prompt", {}) if isinstance(golden_block, dict) else {}
    summary = {
        "num_prompts": snapshot["num_prompts"],
        "total_versions": snapshot["total_versions"],
        "hashes_differ": demo["hashes_differ"],
        "render_ok": bool(demo["render_v1_ok"] and demo["render_v2_ok"]),
        "diff_lines": demo["diff_lines"],
        "rollback_ok": bool(
            demo["rollback_render_matches_v1"]
            and demo["active_after_rollback"] == 1
        ),
        "persistence_ok": demo["persistence_ok"],
        "missing_placeholder_guard": bool(demo["missing_placeholder_error"]),
        "golden_total": golden_summary.get("total"),
        "golden_passed": golden_summary.get("passed"),
        "golden_pass_rate": golden_summary.get("pass_rate"),
        "golden_prompt_name": prompt_info.get("name"),
        "golden_prompt_version": prompt_info.get("version"),
        "golden_prompt_hash": prompt_info.get("hash"),
        "golden_source": golden_block.get("source")
        if isinstance(golden_block, dict)
        else None,
    }
    verdict = (
        f"Registry manages {summary['num_prompts']} prompts / "
        f"{summary['total_versions']} versions with hash-checked rollback "
        f"(ok={summary['rollback_ok']}, persistence={summary['persistence_ok']}); "
        f"golden set {summary['golden_passed']}/{summary['golden_total']} "
        f"recorded with prompt v{summary['golden_prompt_version']} "
        f"hash {str(summary['golden_prompt_hash'])[:12]}."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "checkpoint": str(checkpoint),
            "tokenizer": str(tokenizer_path),
            "corpus_dir": str(corpus_dir),
            "seed": int(seed),
            "baseline_path": str(baseline_path),
            "run_golden": bool(run_golden),
        },
        "registry": snapshot,
        "demo": demo,
        "golden_integration": golden_block,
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
            "Demonstrate the prompt registry lifecycle and record prompt "
            "version + hash in golden-set results."
        )
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--baseline", default=DEFAULT_GOLDEN_BASELINE)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--skip-golden",
        action="store_true",
        help="Reuse reports/phase8_golden_results.json instead of running.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_prompt_registry_demo(
            results_path=args.results,
            run_golden=not args.skip_golden,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            corpus_dir=args.corpus_dir,
            seed=args.seed,
            baseline_path=args.baseline,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Prompts: {summary['num_prompts']} prompts, "
        f"{summary['total_versions']} versions; render={summary['render_ok']}, "
        f"diff_lines={summary['diff_lines']}, rollback={summary['rollback_ok']}, "
        f"persistence={summary['persistence_ok']}"
    )
    print(
        f"Golden: {summary['golden_passed']}/{summary['golden_total']} "
        f"with prompt {summary['golden_prompt_name']} "
        f"v{summary['golden_prompt_version']} "
        f"hash {str(summary['golden_prompt_hash'])[:12]}"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
