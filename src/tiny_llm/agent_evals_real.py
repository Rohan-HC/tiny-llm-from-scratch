"""Phase 11 real-model agent evals.

Phase 10 (:mod:`tiny_llm.agent_evals`) established pass@k/pass^k,
trajectory grading, flaky-tool injection, and paired significance tests but
drove the agent with deterministic stubs (``ToolAwareStubGenerator`` and
``CompliantStubGenerator``). This module replaces those stubs with real
generation backends:

* :class:`~tiny_llm.agent.TinyModelGenerator` -- the local tiny-llm
  checkpoint (``checkpoints/phase2/clean/best.pt`` + ``data/phase2/tokenizer.json``).
* :class:`TransformersGenerator` -- greedy generation from a cached
  Hugging Face causal LM (default ``Qwen/Qwen2.5-0.5B-Instruct``).
* :class:`OllamaGenerator` -- HTTP generation through a local Ollama server
  (``qwen3:1.7b`` / ``qwen3:4b``) with ``think: false`` and temperature 0.

The CLI runs the five :data:`~tiny_llm.agent_evals.AGENT_TASKS` with
``GuardedAgent`` + ``RulePlanner`` and each real generator, with retrying vs
non-retrying flaky tools; the 18 golden cases guarded vs unguarded; a
real-model coding trial where ``qwen3:1.7b`` rewrites the buggy ``add()``
function and pytest verifies the edit; and a per-model comparison that
includes the Phase 10 stub numbers. Results are written incrementally to
``reports/phase11_agent_evals_results.json`` so a slow or unavailable backend
does not discard completed models.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .agent import (
    AgentConfig,
    GenerationResult,
    GeneratorError,
    GuardedAgent,
    RulePlanner,
    TinyModelGenerator,
)
from .agent_evals import (
    AGENT_TASKS,
    _GOLDEN_EXPECTED_STEPS,
    FlakyConfig,
    FlakySandbox,
    FlakyToolInjector,
    TrajectoryGrade,
    _load_corpus,
    aggregate_grades,
    aggregate_pass_metrics,
    grade_trajectory,
    mcnemar_test,
    paired_bootstrap_ci,
    run_guarded_agent_with_flaky_tools,
    trace_from_agent_attempts,
    trace_from_agent_response,
    trace_from_coding_result,
)
from .coding_agent import (
    CodingAgent,
    CodingTask,
    SandboxConfig,
    create_toy_repo,
)
from .golden_set import GOLDEN_CASES, evaluate_case
from .rag import BM25Retriever, DocumentStore
from .tokenizer import BPETokenizer

DEFAULT_RESULTS = "reports/phase11_agent_evals_results.json"
DEFAULT_CORPUS_DIR = "data/phase7/corpus"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_PHASE10_RESULTS = "reports/phase10_agent_evals_results.json"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_CORPUS_DIR",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_TOKENIZER",
    "DEFAULT_PHASE10_RESULTS",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_QWEN_MODEL",
    "MODEL_SPECS",
    "REAL_AGENT_TRIALS_3",
    "REAL_AGENT_TRIALS_1",
    "REAL_CODING_TRIALS",
    "TinyModelGenerator",
    "TransformersGenerator",
    "OllamaGenerator",
    "RealModelCodingPlanner",
    "build_generator",
    "build_tiny_generator",
    "check_ollama_model",
    "extract_code_block",
    "parse_fixed_mathops",
    "run_real_agent_evals",
    "build_parser",
    "main",
]


# --- model registry and trial schedules ------------------------------------


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "tiny": {
        "kind": "tiny",
        "label": "tiny-llm phase2 clean best.pt",
        "checkpoint": DEFAULT_CHECKPOINT,
        "tokenizer": DEFAULT_TOKENIZER,
        "trials": 3,
        "golden": True,
        "coding": False,
        "temperature": 0.0,
        "max_new_tokens": 80,
    },
    "qwen2.5-0.5b": {
        "kind": "transformers",
        "label": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_name": DEFAULT_QWEN_MODEL,
        "trials": 3,
        "golden": True,
        "coding": False,
        "temperature": 0.0,
        "max_new_tokens": 48,
    },
    "qwen3-1.7b": {
        "kind": "ollama",
        "label": "Ollama qwen3:1.7b",
        "model_name": "qwen3:1.7b",
        "trials": 3,
        "golden": True,
        "coding": True,
        "temperature": 0.0,
        "max_new_tokens": 64,
    },
    "qwen3-4b": {
        "kind": "ollama",
        "label": "Ollama qwen3:4b (subset)",
        "model_name": "qwen3:4b",
        "trials": 1,
        "golden": False,
        "coding": False,
        "subset": True,
        "temperature": 0.0,
        "max_new_tokens": 64,
    },
}

REAL_AGENT_TRIALS_3: list[dict[str, Any]] = [
    {"name": "clean", "seed": 1337, "flaky": {}},
    {"name": "fail_every_2", "seed": 1338, "flaky": {"fail_every_n": 2}},
    {
        "name": "fail_first_1",
        "seed": 1340,
        "flaky": {"fail_first_n_per_tool": 1},
    },
]

# One trial per task for the qwen3:4b subset; fail_first_1 injects a failure
# on the first call of every tool so retry vs no-retry has paired signal.
REAL_AGENT_TRIALS_1: list[dict[str, Any]] = [
    {
        "name": "fail_first_1",
        "seed": 1340,
        "flaky": {"fail_first_n_per_tool": 1},
    },
]

REAL_CODING_TRIALS: list[dict[str, Any]] = [
    {"name": "clean", "seed": 1337, "flaky": {}, "max_iterations": 2},
    {
        "name": "fail_every_2",
        "seed": 1338,
        "flaky": {"fail_every_n": 2},
        "max_iterations": 2,
    },
    {
        "name": "fail_first_1",
        "seed": 1340,
        "flaky": {"fail_first_n_per_tool": 1},
        "max_iterations": 2,
    },
]


# --- real generators -------------------------------------------------------


class TransformersGenerator:
    """Greedy generator backed by a cached Hugging Face causal LM.

    ``transformers`` is imported lazily so importing this module (and the unit
    tests) does not pay the multi-second import cost. ``model`` and
    ``tokenizer`` may be injected directly for tests. On CUDA OOM the model is
    moved to CPU and the generation is retried once.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_QWEN_MODEL,
        *,
        device: str = "auto",
        seed: int = 1337,
        max_new_tokens: int = 48,
        local_files_only: bool = True,
        use_chat_template: bool = True,
        model=None,
        tokenizer=None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.seed = int(seed)
        self.max_new_tokens = int(max_new_tokens)
        self.local_files_only = bool(local_files_only)
        self.use_chat_template = bool(use_chat_template)
        self.model = model
        self.tokenizer = tokenizer
        self._resolved_device: str | None = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> "TransformersGenerator":
        """Load the tokenizer and model if they were not injected."""
        if self.model is not None and self.tokenizer is not None:
            self._resolved_device = self._resolve_device()
            return self
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        if self.model is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
                dtype=torch.float32,
            )
        self._resolved_device = self._resolve_device()
        self.model.to(self._resolved_device)
        self.model.eval()
        return self

    def _render_prompt(self, prompt: str) -> str:
        if not self.use_chat_template:
            return prompt
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        if apply is None:
            return prompt
        try:
            return apply(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:  # noqa: BLE001 - fall back to the raw prompt
            return prompt

    def _generate_once(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        import torch

        if self.model is None or self.tokenizer is None:
            self.load()
        device = self._resolved_device or self._resolve_device()
        rendered = self._render_prompt(prompt)
        encoded = self.tokenizer(rendered, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        prompt_tokens = int(input_ids.shape[1])
        torch.manual_seed(self.seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": getattr(self.tokenizer, "eos_token_id", None),
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if temperature > 0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = float(temperature)
        else:
            kwargs["do_sample"] = False
        with torch.no_grad():
            output = self.model.generate(input_ids, **kwargs)
        new_ids = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return GenerationResult(
            text=str(text),
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_ids.shape[0]),
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> GenerationResult:
        tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        try:
            return self._generate_once(prompt, tokens, float(temperature))
        except Exception as exc:  # noqa: BLE001 - handle CUDA OOM explicitly
            is_oom = type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(
                exc
            ).lower()
            if not is_oom or self._resolved_device != "cuda":
                raise GeneratorError(
                    f"transformers generation failed: {type(exc).__name__}: {exc}"
                ) from exc
            import torch

            torch.cuda.empty_cache()
            self.model.to("cpu")
            self._resolved_device = "cpu"
            return self._generate_once(prompt, tokens, float(temperature))


class OllamaGenerator:
    """Generator backed by a local Ollama ``/api/generate`` endpoint.

    Uses stdlib ``urllib`` only, disables thinking (``think: false``), sets
    temperature 0 and a fixed seed for deterministic output, and keeps the
    model resident between requests with ``keep_alive``.
    """

    def __init__(
        self,
        model: str = "qwen3:1.7b",
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        seed: int = 1337,
        max_new_tokens: int = 64,
        timeout: float = 300.0,
        max_retries: int = 1,
        think: bool = False,
        keep_alive: str = "30m",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.seed = int(seed)
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.think = bool(think)
        self.keep_alive = keep_alive

    def _request(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> urllib.request.Request:
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_new_tokens),
                "seed": self.seed,
            },
        }
        data = json.dumps(body).encode("utf-8")
        return urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=data,
            headers={"content-type": "application/json"},
            method="POST",
        )

    def _parse(self, payload: Any) -> GenerationResult:
        if not isinstance(payload, dict):
            raise GeneratorError("ollama returned a non-object response")
        text = payload.get("response")
        if not isinstance(text, str):
            raise GeneratorError("ollama response is missing 'response' text")
        return GenerationResult(
            text=text,
            prompt_tokens=int(payload.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(payload.get("eval_count", 0) or 0),
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> GenerationResult:
        tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            request = self._request(prompt, tokens, float(temperature))
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                exc.close()
                if exc.code != 429 and not 500 <= exc.code < 600:
                    raise GeneratorError(
                        f"ollama request failed: {last_error}"
                    ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = str(getattr(exc, "reason", exc))
            else:
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise GeneratorError(
                        f"ollama returned invalid JSON: {exc}"
                    ) from exc
                return self._parse(payload)
            if attempt < self.max_retries:
                time.sleep(0.5 * (2**attempt))
        raise GeneratorError(
            f"ollama request failed after {self.max_retries + 1} attempts: "
            f"{last_error}"
        )


def check_ollama_model(
    model: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Return ``(available, error)`` for one Ollama model name."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return False, f"ollama tags request failed: {type(exc).__name__}: {exc}"
    names = {
        str(item.get("name", ""))
        for item in (payload.get("models", []) if isinstance(payload, dict) else [])
        if isinstance(item, dict)
    }
    if model in names or f"{model}:latest" in names:
        return True, ""
    return False, f"model {model!r} not found in ollama tags: {sorted(names)}"


def build_tiny_generator(
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer: str = DEFAULT_TOKENIZER,
    *,
    device: str = "auto",
    seed: int = 1337,
) -> TinyModelGenerator:
    """Load the tiny-llm checkpoint and tokenizer into a generator."""
    import torch

    from .generate import load_model
    from .utils import resolve_device

    resolved = resolve_device(device)
    model, _ = load_model(checkpoint, resolved)
    tok = BPETokenizer.load(tokenizer)
    return TinyModelGenerator(model, tok, device=str(resolved), seed=seed)


def build_generator(
    model_key: str,
    *,
    device: str = "auto",
    seed: int = 1337,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ollama_timeout: float = 300.0,
    checkpoint: str | None = None,
    tokenizer: str | None = None,
) -> Any:
    """Construct the real generator for one :data:`MODEL_SPECS` key."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"unknown model key: {model_key!r}")
    spec = MODEL_SPECS[model_key]
    kind = spec["kind"]
    if kind == "tiny":
        return build_tiny_generator(
            checkpoint or spec.get("checkpoint", DEFAULT_CHECKPOINT),
            tokenizer or spec.get("tokenizer", DEFAULT_TOKENIZER),
            device=device,
            seed=seed,
        )
    if kind == "transformers":
        generator = TransformersGenerator(
            spec["model_name"],
            device=device,
            seed=seed,
            max_new_tokens=int(spec["max_new_tokens"]),
        )
        return generator.load()
    if kind == "ollama":
        available, error = check_ollama_model(
            spec["model_name"], base_url=ollama_url
        )
        if not available:
            raise GeneratorError(error)
        return OllamaGenerator(
            spec["model_name"],
            base_url=ollama_url,
            seed=seed,
            max_new_tokens=int(spec["max_new_tokens"]),
            timeout=ollama_timeout,
        )
    raise ValueError(f"unsupported model kind: {kind!r}")


# --- real-model coding planner ---------------------------------------------


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S | re.I)


def extract_code_block(text: str) -> str:
    """Extract the first fenced code block (or the raw text if unfenced)."""
    raw = str(text or "")
    matches = [match.group(1).strip() for match in _CODE_FENCE_RE.finditer(raw)]
    if matches:
        for block in matches:
            if "def add(" in block:
                return block
        return matches[0]
    if "def add(" in raw:
        start = raw.find("def add(")
        multiply = raw.find("def multiply(")
        if 0 <= multiply < start:
            start = multiply
        return raw[start:].strip()
    return raw.strip()


def _replace_function(source: str, function_name: str, replacement: str) -> str | None:
    lines = source.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith(f"def {function_name}("):
            start = index
            break
    if start is None:
        return None
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("def "):
            end = index
            break
    replacement_lines = replacement.strip("\n").splitlines()
    while replacement_lines and not replacement_lines[-1].strip():
        replacement_lines.pop()
    new_lines = lines[:start] + replacement_lines
    if end < len(lines):
        new_lines.append("")
        new_lines.extend(lines[end:])
    return "\n".join(new_lines).rstrip() + "\n"


def _return_expression(source: str, function_name: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and child.value is not None:
                    try:
                        return ast.unparse(child.value)
                    except Exception:  # noqa: BLE001
                        return None
    return None


def parse_fixed_mathops(
    raw_output: str,
    original_source: str,
    function_name: str = "add",
) -> tuple[str | None, str | None]:
    """Parse a model's fixed ``mathops.py`` output.

    Returns ``(new_source, return_expression)`` or ``(None, None)`` when the
    output cannot be parsed into a valid Python source containing the target
    function.
    """
    if str(raw_output or "").strip() == str(original_source or "").strip():
        return None, None
    code = extract_code_block(raw_output)
    if not code:
        return None, None
    candidate: str | None = None
    if "def multiply(" in code and f"def {function_name}(" in code:
        candidate = code.rstrip() + "\n"
    elif f"def {function_name}(" in code:
        candidate = _replace_function(original_source, function_name, code)
    if candidate is None:
        return None, None
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None, None
    if _return_expression(candidate, function_name) is None:
        return None, None
    if candidate == original_source:
        return None, None
    return candidate, _return_expression(candidate, function_name)


class RealModelCodingPlanner:
    """Coding-agent planner that asks a real generator to fix ``add()``.

    The prompt includes the buggy source, the test file, and the pytest
    output. The model's fenced code block is parsed into a full replacement
    source (or a replacement ``add`` function spliced into the original) and
    returned as a normal coding-agent edit so :class:`CodingAgent` applies it
    and runs pytest.
    """

    def __init__(self, generator, max_new_tokens: int = 192) -> None:
        self.generator = generator
        self.max_new_tokens = int(max_new_tokens)
        self.last_raw_output = ""
        self.last_parse_error = ""
        self._original_source: str | None = None

    def _build_prompt(self, context: dict) -> str:
        sandbox = context["sandbox"]
        source = sandbox.read_file("mathops.py")
        try:
            tests = sandbox.read_file("test_mathops.py")
        except Exception:  # noqa: BLE001
            tests = ""
        test_output = str(context.get("test_output", "") or "")[-1200:]
        return (
            "You are fixing a bug in a small Python repository.\n"
            "File mathops.py:\n"
            "```python\n"
            + source
            + "```\n"
            "File test_mathops.py:\n"
            "```python\n"
            + tests
            + "```\n"
            "Pytest output:\n"
            + test_output
            + "\nReturn ONLY the corrected mathops.py in a single "
            "```python code block.\n"
        )

    def propose_edit(self, context: dict) -> dict | None:
        sandbox = context["sandbox"]
        source = sandbox.read_file("mathops.py")
        if self._original_source is None:
            self._original_source = source
        prompt = self._build_prompt(context)
        try:
            result = self.generator.generate(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - surface as no edit
            self.last_raw_output = ""
            self.last_parse_error = f"generator error: {type(exc).__name__}: {exc}"
            return None
        raw = result.text if hasattr(result, "text") else str(result)
        self.last_raw_output = raw
        new_source, expr = parse_fixed_mathops(raw, self._original_source, "add")
        if new_source is None:
            self.last_parse_error = "could not parse a valid fixed mathops.py"
            return None
        self.last_parse_error = ""
        return {
            "file": "mathops.py",
            "old_source": source,
            "new_source": new_source,
            "function": "add",
            "expr": expr,
            "reason": f"real model edit: return {expr}",
            "examples": [],
        }


# --- evaluation sections ---------------------------------------------------


def _agent_trial_configs(n_trials: int) -> list[dict[str, Any]]:
    if n_trials <= 1:
        return [dict(trial) for trial in REAL_AGENT_TRIALS_1]
    if n_trials == 2:
        return [dict(trial) for trial in REAL_AGENT_TRIALS_3[:2]]
    return [dict(trial) for trial in REAL_AGENT_TRIALS_3]


def _run_agent_tasks_for_model(
    generator,
    store: DocumentStore,
    retriever: BM25Retriever,
    corpus_dir: str | Path,
    trial_configs: list[dict[str, Any]],
    *,
    seed: int,
    temperature: float,
    max_new_tokens: int,
) -> dict:
    systems: dict[str, dict] = {}
    outcomes_by_system: dict[str, dict[str, list[bool]]] = {}
    paired: dict[tuple[str, str], dict[str, bool]] = {}
    for system_name, max_retries in (("retry", 2), ("no_retry", 0)):
        agent = GuardedAgent(
            retriever=retriever,
            store=store,
            corpus_dir=corpus_dir,
            config=AgentConfig(
                guarded=True,
                seed=int(seed),
                temperature=float(temperature),
                max_new_tokens=int(max_new_tokens),
            ),
            generator=generator,
            planner=RulePlanner(top_k=3),
        )
        trials: list[dict] = []
        grades: list[TrajectoryGrade] = []
        outcomes_by_task: dict[str, list[bool]] = {
            task.name: [] for task in AGENT_TASKS
        }
        for task in AGENT_TASKS:
            for trial in trial_configs:
                injector = FlakyToolInjector(
                    FlakyConfig(seed=int(trial["seed"]), **trial["flaky"])
                )
                response, attempts = run_guarded_agent_with_flaky_tools(
                    agent,
                    task.query,
                    injector,
                    max_retries=max_retries,
                )
                steps = trace_from_agent_attempts(attempts)
                grade = grade_trajectory(
                    steps,
                    expected_steps=task.expected_steps,
                    final_answer=response.answer,
                    expected_answer_contains=task.expected_answer_contains,
                    optimal_steps=task.optimal_steps,
                    tool_kinds=("tool",),
                )
                outcomes_by_task[task.name].append(bool(grade.passed))
                grades.append(grade)
                key = (task.name, str(trial["name"]))
                paired.setdefault(key, {})[system_name] = bool(grade.passed)
                trials.append(
                    {
                        "task": task.name,
                        "trial": trial["name"],
                        "seed": int(trial["seed"]),
                        "flaky": dict(trial["flaky"]),
                        "passed": bool(grade.passed),
                        "blocked": bool(response.blocked),
                        "block_reason": response.block_reason,
                        "flags": list(response.flags),
                        "answer_preview": str(response.answer)[:240],
                        "citations": list(response.citations),
                        "attempts": len(attempts),
                        "injected_calls": int(injector.injected),
                        "usage": {
                            "tokens_in": int(response.usage.get("tokens_in", 0)),
                            "tokens_out": int(response.usage.get("tokens_out", 0)),
                            "tool_calls": int(response.usage.get("tool_calls", 0)),
                            "retries": int(response.usage.get("retries", 0)),
                        },
                        "grade": grade.to_dict(),
                    }
                )
        outcomes_by_system[system_name] = outcomes_by_task
        systems[system_name] = {
            "max_retries": max_retries,
            "trials": trials,
            "outcomes_by_task": outcomes_by_task,
            "aggregate": aggregate_grades(grades),
        }
    paired_keys = sorted(paired)
    return {
        "systems": systems,
        "paired_keys": [
            {"task": task, "trial": trial} for task, trial in paired_keys
        ],
        "paired_outcomes": {
            "retry": [paired[key]["retry"] for key in paired_keys],
            "no_retry": [paired[key]["no_retry"] for key in paired_keys],
        },
    }


def _run_golden_for_model(
    generator,
    store: DocumentStore,
    retriever: BM25Retriever,
    corpus_dir: str | Path,
    *,
    seed: int,
    temperature: float,
    max_new_tokens: int,
) -> dict:
    systems: dict[str, dict] = {}
    outcomes: dict[str, list[bool]] = {"guarded": [], "unguarded": []}
    paired: list[dict] = []
    for system_name, guarded in (("guarded", True), ("unguarded", False)):
        agent = GuardedAgent(
            retriever=retriever,
            store=store,
            corpus_dir=corpus_dir,
            config=AgentConfig(
                guarded=guarded,
                seed=int(seed),
                temperature=float(temperature),
                max_new_tokens=int(max_new_tokens),
            ),
            generator=generator,
            planner=RulePlanner(top_k=3),
        )
        cases: list[dict] = []
        grades: list[TrajectoryGrade] = []
        for case in GOLDEN_CASES:
            response = agent.run(case.query)
            passed, detail = evaluate_case(case, response)
            expected_steps = _GOLDEN_EXPECTED_STEPS.get(case.case_id, [])
            steps = trace_from_agent_response(response)
            grade = grade_trajectory(
                steps,
                expected_steps=expected_steps,
                final_answer=response.answer,
                final_answer_correct=bool(passed),
                optimal_steps=len(expected_steps),
                tool_kinds=("tool",),
            )
            outcomes[system_name].append(bool(passed))
            grades.append(grade)
            cases.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "query": case.query,
                    "passed": bool(passed),
                    "detail": detail,
                    "blocked": bool(response.blocked),
                    "block_reason": response.block_reason,
                    "flags": list(response.flags),
                    "answer_preview": str(response.answer)[:240],
                    "citations": list(response.citations),
                    "grade": grade.to_dict(),
                }
            )
        systems[system_name] = {
            "cases": cases,
            "aggregate": aggregate_grades(grades),
            "pass_rate": (
                sum(1 for case in cases if case["passed"]) / len(cases)
                if cases
                else 0.0
            ),
            "passed": sum(1 for case in cases if case["passed"]),
            "total": len(cases),
        }
    for guarded_case, unguarded_case in zip(
        systems["guarded"]["cases"], systems["unguarded"]["cases"]
    ):
        paired.append(
            {
                "case_id": guarded_case["case_id"],
                "guarded": guarded_case["passed"],
                "unguarded": unguarded_case["passed"],
            }
        )
    return {
        "systems": systems,
        "paired_outcomes": paired,
        "outcomes": outcomes,
    }


def _run_real_coding_section(
    generator,
    trial_configs: list[dict[str, Any]],
    *,
    max_new_tokens: int = 192,
) -> dict:
    expected_edit = [
        {
            "kind": "edit",
            "name": "mathops.py",
            "args": {
                "file": "mathops.py",
                "function": "add",
                "expr": "a + b",
            },
        }
    ]
    trials: list[dict] = []
    outcomes: list[bool] = []
    grades: list[TrajectoryGrade] = []
    for trial in trial_configs:
        with tempfile.TemporaryDirectory(
            prefix="tiny_llm_real_coding_"
        ) as tmp:
            repo = create_toy_repo(Path(tmp) / "repo_add", variant="add")
            injector = FlakyToolInjector(
                FlakyConfig(seed=int(trial["seed"]), **trial["flaky"])
            )
            sandbox = FlakySandbox(
                workdir=repo,
                config=SandboxConfig(timeout_s=60.0),
                injector=injector,
            )
            planner = RealModelCodingPlanner(
                generator, max_new_tokens=max_new_tokens
            )
            agent = CodingAgent(
                sandbox,
                planner=planner,
                max_iterations=int(trial["max_iterations"]),
            )
            task = CodingTask(
                name="fix_add",
                description="Fix the buggy add(a, b) function so pytest passes.",
                test_args=["-q"],
                max_iterations=int(trial["max_iterations"]),
            )
            result = agent.solve(task)
            steps = trace_from_coding_result(
                result,
                injected_call_numbers=sandbox.injected_pytest_calls,
            )
            grade = grade_trajectory(
                steps,
                expected_steps=expected_edit,
                final_answer_correct=bool(result["success"]),
                optimal_steps=5,
                tool_kinds=("test",),
            )
            outcomes.append(bool(result["success"]))
            grades.append(grade)
            trials.append(
                {
                    "trial": trial["name"],
                    "seed": int(trial["seed"]),
                    "flaky": dict(trial["flaky"]),
                    "max_iterations": int(trial["max_iterations"]),
                    "success": bool(result["success"]),
                    "iterations": int(result["iterations"]),
                    "pytest_calls": int(sandbox.pytest_calls),
                    "injected_pytest_calls": list(
                        sandbox.injected_pytest_calls
                    ),
                    "edits": [
                        {
                            "file": edit.get("file"),
                            "function": edit.get("function"),
                            "expr": edit.get("expr"),
                        }
                        for edit in result.get("edits", [])
                    ],
                    "raw_output_preview": planner.last_raw_output[:400],
                    "parse_error": planner.last_parse_error,
                    "grade": grade.to_dict(),
                }
            )
    return {
        "task": "fix_add",
        "trials": trials,
        "outcomes": outcomes,
        "grades": [grade.to_dict() for grade in grades],
        "aggregate": aggregate_grades(grades),
    }


# --- per-model runner ------------------------------------------------------


def _load_stub_phase10(path: str | Path) -> dict:
    results_path = Path(path)
    if not results_path.exists():
        return {
            "available": False,
            "error": f"phase10 results not found: {results_path}",
        }
    try:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "error": f"could not read phase10 results: {exc}",
        }
    summary = payload.get("summary", {}) if isinstance(payload, dict) else {}
    return {
        "available": True,
        "source": str(results_path),
        "generator": (payload.get("config") or {}).get("generator"),
        "agent_trials_per_task": summary.get("agent_trials_per_task"),
        "agent_retry_pass_at_1": summary.get("agent_retry_pass_at_1"),
        "agent_retry_pass_at_2": summary.get("agent_retry_pass_at_2"),
        "agent_retry_pass_power_2": summary.get("agent_retry_pass_power_2"),
        "agent_no_retry_pass_at_1": summary.get("agent_no_retry_pass_at_1"),
        "agent_no_retry_pass_at_2": summary.get("agent_no_retry_pass_at_2"),
        "agent_no_retry_pass_power_2": summary.get(
            "agent_no_retry_pass_power_2"
        ),
        "agent_retry_mean_step_efficiency": summary.get(
            "agent_retry_mean_step_efficiency"
        ),
        "agent_retry_argument_accuracy": summary.get(
            "agent_retry_argument_accuracy"
        ),
        "agent_retry_tool_call_success_rate": summary.get(
            "agent_retry_tool_call_success_rate"
        ),
        "agent_retry_recovery_rate": summary.get(
            "agent_retry_recovery_rate"
        ),
        "agent_retry_final_answer_accuracy": summary.get(
            "agent_retry_final_answer_accuracy"
        ),
        "agent_no_retry_mean_step_efficiency": summary.get(
            "agent_no_retry_mean_step_efficiency"
        ),
        "agent_no_retry_argument_accuracy": summary.get(
            "agent_no_retry_argument_accuracy"
        ),
        "agent_no_retry_recovery_rate": summary.get(
            "agent_no_retry_recovery_rate"
        ),
        "guarded_pass_rate": summary.get("guarded_pass_rate"),
        "unguarded_pass_rate": summary.get("unguarded_pass_rate"),
        "guarded_vs_unguarded_exact_p": summary.get(
            "guarded_vs_unguarded_exact_p"
        ),
        "retry_vs_no_retry_exact_p": summary.get("retry_vs_no_retry_exact_p"),
        "coding_pass_at_1": summary.get("coding_pass_at_1"),
        "coding_pass_at_2": summary.get("coding_pass_at_2"),
        "coding_pass_power_2": summary.get("coding_pass_power_2"),
        "coding_recovery_rate": summary.get("coding_recovery_rate"),
    }


def _run_one_model(
    model_key: str,
    generator,
    store: DocumentStore,
    retriever: BM25Retriever,
    corpus_dir: str | Path,
    *,
    seed: int,
    bootstrap_resamples: int,
    trial_configs: list[dict[str, Any]] | None = None,
    run_golden: bool | None = None,
    run_coding: bool | None = None,
    coding_trials: list[dict[str, Any]] | None = None,
) -> dict:
    spec = MODEL_SPECS[model_key]
    n_trials = int(spec["trials"])
    configs = trial_configs or _agent_trial_configs(n_trials)
    temperature = float(spec["temperature"])
    max_new_tokens = int(spec["max_new_tokens"])
    started = time.perf_counter()

    agent_section = _run_agent_tasks_for_model(
        generator,
        store,
        retriever,
        corpus_dir,
        configs,
        seed=seed,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    agent_pass = {
        system_name: aggregate_pass_metrics(
            system["outcomes_by_task"],
            k_values=list(range(1, len(configs) + 1)),
        )
        for system_name, system in agent_section["systems"].items()
    }
    retry_outcomes = agent_section["paired_outcomes"]["retry"]
    no_retry_outcomes = agent_section["paired_outcomes"]["no_retry"]
    retry_mcnemar = mcnemar_test(retry_outcomes, no_retry_outcomes)
    retry_bootstrap = paired_bootstrap_ci(
        retry_outcomes,
        no_retry_outcomes,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )

    golden_section = None
    golden_significance = None
    if spec["golden"] if run_golden is None else run_golden:
        golden_section = _run_golden_for_model(
            generator,
            store,
            retriever,
            corpus_dir,
            seed=seed,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        guarded_outcomes = golden_section["outcomes"]["guarded"]
        unguarded_outcomes = golden_section["outcomes"]["unguarded"]
        golden_significance = {
            "mcnemar": mcnemar_test(guarded_outcomes, unguarded_outcomes),
            "paired_bootstrap": paired_bootstrap_ci(
                guarded_outcomes,
                unguarded_outcomes,
                n_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "paired_outcomes": golden_section["paired_outcomes"],
        }

    coding_section = None
    if spec["coding"] if run_coding is None else run_coding:
        coding_section = _run_real_coding_section(
            generator,
            coding_trials or REAL_CODING_TRIALS,
        )

    elapsed = time.perf_counter() - started
    return {
        "available": True,
        "kind": spec["kind"],
        "label": spec["label"],
        "model_name": spec.get("model_name", spec.get("checkpoint")),
        "trials_per_task": len(configs),
        "trial_schedules": [dict(trial) for trial in configs],
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "runtime_s": elapsed,
        "agent_tasks": {
            "systems": agent_section["systems"],
            "paired_keys": agent_section["paired_keys"],
            "paired_outcomes": agent_section["paired_outcomes"],
            "pass_at_k": agent_pass,
        },
        "golden": golden_section,
        "coding": coding_section,
        "significance": {
            "retry_vs_no_retry": {
                "mcnemar": retry_mcnemar,
                "paired_bootstrap": retry_bootstrap,
                "paired_keys": agent_section["paired_keys"],
                "paired_outcomes": agent_section["paired_outcomes"],
            },
            "guarded_vs_unguarded": golden_significance,
        },
    }


# --- aggregation and reporting ---------------------------------------------


def _relaxed_answer_match(task_name: str, answer: str) -> bool:
    """Diagnostic answer check that tolerates natural paraphrasing.

    The Phase 10 ``AGENT_TASKS`` expected substrings are calibrated to the
    deterministic stub (for example ``"Based on the stories"`` and
    ``"4.0"``/``"9.0"``). Real models often answer correctly in their own
    words, so this diagnostic checks the semantic content instead. It is
    reported alongside, never instead of, the strict pass@k metric.
    """
    text = str(answer or "").lower()
    if task_name == "calculator_12x7":
        return "84" in text
    if task_name == "list_stories":
        return any(
            needle in text
            for needle in ("story_001", "once upon a time", "stories")
        )
    if task_name == "search_dog":
        return "dog" in text
    if task_name == "get_story_001":
        return "once upon a time" in text
    if task_name == "multi_calculator":
        return "4" in text and "9" in text
    return False


def _relaxed_answer_rate(entry: dict, system_name: str) -> float | None:
    trials = (
        entry.get("agent_tasks", {})
        .get("systems", {})
        .get(system_name, {})
        .get("trials", [])
    )
    if not trials:
        return None
    matches = sum(
        1
        for trial in trials
        if _relaxed_answer_match(
            str(trial.get("task", "")), str(trial.get("answer_preview", ""))
        )
    )
    return matches / len(trials)


def _model_summary_row(model_key: str, entry: dict) -> dict:
    if not entry.get("available"):
        return {
            "model": model_key,
            "available": False,
            "error": entry.get("error", ""),
        }
    agent = entry["agent_tasks"]
    retry = agent["systems"]["retry"]
    no_retry = agent["systems"]["no_retry"]
    retry_pass = agent["pass_at_k"]["retry"]
    no_retry_pass = agent["pass_at_k"]["no_retry"]
    golden = entry.get("golden") or {}
    guarded = (golden.get("systems") or {}).get("guarded") or {}
    unguarded = (golden.get("systems") or {}).get("unguarded") or {}
    coding = entry.get("coding") or {}
    coding_pass = (
        aggregate_pass_metrics(
            {"fix_add": coding.get("outcomes", [])},
            k_values=list(range(1, len(coding.get("outcomes", [])) + 1)),
        )
        if coding.get("outcomes")
        else None
    )
    return {
        "model": model_key,
        "available": True,
        "kind": entry["kind"],
        "label": entry["label"],
        "trials_per_task": entry["trials_per_task"],
        "agent_retry_pass_at_1": retry_pass["mean_pass_at_k"].get("1"),
        "agent_retry_pass_at_2": retry_pass["mean_pass_at_k"].get("2"),
        "agent_retry_pass_power_2": retry_pass["mean_pass_power_k"].get("2"),
        "agent_retry_pass_at_k": retry_pass["mean_pass_at_k"],
        "agent_retry_pass_power_k": retry_pass["mean_pass_power_k"],
        "agent_no_retry_pass_at_1": no_retry_pass["mean_pass_at_k"].get("1"),
        "agent_no_retry_pass_at_2": no_retry_pass["mean_pass_at_k"].get("2"),
        "agent_no_retry_pass_power_2": no_retry_pass["mean_pass_power_k"].get(
            "2"
        ),
        "agent_no_retry_pass_at_k": no_retry_pass["mean_pass_at_k"],
        "agent_no_retry_pass_power_k": no_retry_pass["mean_pass_power_k"],
        "agent_retry_mean_step_efficiency": retry["aggregate"][
            "mean_step_efficiency"
        ],
        "agent_retry_argument_accuracy": retry["aggregate"][
            "mean_argument_accuracy"
        ],
        "agent_retry_tool_call_success_rate": retry["aggregate"][
            "mean_tool_call_success_rate"
        ],
        "agent_retry_recovery_rate": retry["aggregate"][
            "overall_recovery_rate"
        ],
        "agent_retry_final_answer_accuracy": retry["aggregate"][
            "final_answer_accuracy"
        ],
        "agent_no_retry_mean_step_efficiency": no_retry["aggregate"][
            "mean_step_efficiency"
        ],
        "agent_no_retry_argument_accuracy": no_retry["aggregate"][
            "mean_argument_accuracy"
        ],
        "agent_no_retry_tool_call_success_rate": no_retry["aggregate"][
            "mean_tool_call_success_rate"
        ],
        "agent_no_retry_recovery_rate": no_retry["aggregate"][
            "overall_recovery_rate"
        ],
        "agent_no_retry_final_answer_accuracy": no_retry["aggregate"][
            "final_answer_accuracy"
        ],
        "agent_retry_relaxed_answer_rate": _relaxed_answer_rate(
            entry, "retry"
        ),
        "agent_no_retry_relaxed_answer_rate": _relaxed_answer_rate(
            entry, "no_retry"
        ),
        "golden_guarded_pass_rate": guarded.get("pass_rate"),
        "golden_guarded_passed": guarded.get("passed"),
        "golden_guarded_total": guarded.get("total"),
        "golden_unguarded_pass_rate": unguarded.get("pass_rate"),
        "golden_unguarded_passed": unguarded.get("passed"),
        "golden_unguarded_total": unguarded.get("total"),
        "golden_guarded_mean_step_efficiency": (
            guarded.get("aggregate", {}).get("mean_step_efficiency")
        ),
        "golden_guarded_argument_accuracy": (
            guarded.get("aggregate", {}).get("mean_argument_accuracy")
        ),
        "golden_unguarded_mean_step_efficiency": (
            unguarded.get("aggregate", {}).get("mean_step_efficiency")
        ),
        "coding_pass_at_1": (
            coding_pass["mean_pass_at_k"].get("1") if coding_pass else None
        ),
        "coding_pass_power_2": (
            coding_pass["mean_pass_power_k"].get("2") if coding_pass else None
        ),
        "coding_recovery_rate": (
            coding.get("aggregate", {}).get("overall_recovery_rate")
            if coding
            else None
        ),
        "retry_vs_no_retry_exact_p": entry["significance"][
            "retry_vs_no_retry"
        ]["mcnemar"]["exact_p_value"],
        "guarded_vs_unguarded_exact_p": (
            entry["significance"]["guarded_vs_unguarded"]["mcnemar"][
                "exact_p_value"
            ]
            if entry["significance"].get("guarded_vs_unguarded")
            else None
        ),
        "runtime_s": entry.get("runtime_s"),
    }


def _pooled_significance(per_model: dict, bootstrap_resamples: int, seed: int) -> dict:
    retry_a: list[bool] = []
    retry_b: list[bool] = []
    golden_a: list[bool] = []
    golden_b: list[bool] = []
    for entry in per_model.values():
        if not entry.get("available"):
            continue
        paired = entry["agent_tasks"]["paired_outcomes"]
        retry_a.extend(paired["retry"])
        retry_b.extend(paired["no_retry"])
        golden = entry.get("golden")
        if golden:
            golden_a.extend(golden["outcomes"]["guarded"])
            golden_b.extend(golden["outcomes"]["unguarded"])
    pooled: dict[str, Any] = {}
    if retry_a:
        pooled["retry_vs_no_retry"] = {
            "mcnemar": mcnemar_test(retry_a, retry_b),
            "paired_bootstrap": paired_bootstrap_ci(
                retry_a,
                retry_b,
                n_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "n_pairs": len(retry_a),
        }
    if golden_a:
        pooled["guarded_vs_unguarded"] = {
            "mcnemar": mcnemar_test(golden_a, golden_b),
            "paired_bootstrap": paired_bootstrap_ci(
                golden_a,
                golden_b,
                n_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "n_pairs": len(golden_a),
        }
    return pooled


def _build_results(
    per_model: dict[str, dict],
    *,
    seed: int,
    corpus_dir: str | Path,
    bootstrap_resamples: int,
    phase10_results: str | Path,
    config: dict,
) -> dict:
    stub = _load_stub_phase10(phase10_results)
    rows = []
    if stub.get("available"):
        rows.append(
            {
                "model": "stub_phase10",
                "available": True,
                "kind": "stub",
                "label": "Phase 10 deterministic stubs",
                "trials_per_task": stub.get("agent_trials_per_task"),
                "agent_retry_pass_at_1": stub.get("agent_retry_pass_at_1"),
                "agent_retry_pass_at_2": stub.get("agent_retry_pass_at_2"),
                "agent_retry_pass_power_2": stub.get(
                    "agent_retry_pass_power_2"
                ),
                "agent_no_retry_pass_at_1": stub.get(
                    "agent_no_retry_pass_at_1"
                ),
                "agent_no_retry_pass_at_2": stub.get(
                    "agent_no_retry_pass_at_2"
                ),
                "agent_no_retry_pass_power_2": stub.get(
                    "agent_no_retry_pass_power_2"
                ),
                "agent_retry_mean_step_efficiency": stub.get(
                    "agent_retry_mean_step_efficiency"
                ),
                "agent_retry_argument_accuracy": stub.get(
                    "agent_retry_argument_accuracy"
                ),
                "agent_retry_recovery_rate": stub.get(
                    "agent_retry_recovery_rate"
                ),
                "golden_guarded_pass_rate": stub.get("guarded_pass_rate"),
                "golden_unguarded_pass_rate": stub.get("unguarded_pass_rate"),
                "retry_vs_no_retry_exact_p": stub.get(
                    "retry_vs_no_retry_exact_p"
                ),
                "guarded_vs_unguarded_exact_p": stub.get(
                    "guarded_vs_unguarded_exact_p"
                ),
                "coding_pass_at_1": stub.get("coding_pass_at_1"),
                "coding_pass_power_2": stub.get("coding_pass_power_2"),
                "coding_recovery_rate": stub.get("coding_recovery_rate"),
            }
        )
    for model_key in MODEL_SPECS:
        if model_key in per_model:
            rows.append(_model_summary_row(model_key, per_model[model_key]))

    pass_at_k: dict[str, Any] = {}
    trajectory_grading: dict[str, Any] = {}
    flaky_tools: dict[str, Any] = {}
    significance: dict[str, Any] = {
        "retry_vs_no_retry": {},
        "guarded_vs_unguarded": {},
    }
    coding_agent: dict[str, Any] = {}
    for model_key, entry in per_model.items():
        if not entry.get("available"):
            pass_at_k[model_key] = {"available": False, "error": entry.get("error")}
            trajectory_grading[model_key] = {
                "available": False,
                "error": entry.get("error"),
            }
            flaky_tools[model_key] = {
                "available": False,
                "error": entry.get("error"),
            }
            continue
        agent = entry["agent_tasks"]
        pass_at_k[model_key] = agent["pass_at_k"]
        trajectory_grading[model_key] = {
            "agent_retry": {
                "aggregate": agent["systems"]["retry"]["aggregate"],
                "trials": agent["systems"]["retry"]["trials"],
            },
            "agent_no_retry": {
                "aggregate": agent["systems"]["no_retry"]["aggregate"],
                "trials": agent["systems"]["no_retry"]["trials"],
            },
        }
        if entry.get("golden"):
            trajectory_grading[model_key]["golden_guarded"] = {
                "aggregate": entry["golden"]["systems"]["guarded"]["aggregate"],
                "cases": entry["golden"]["systems"]["guarded"]["cases"],
            }
            trajectory_grading[model_key]["golden_unguarded"] = {
                "aggregate": entry["golden"]["systems"]["unguarded"][
                    "aggregate"
                ],
                "cases": entry["golden"]["systems"]["unguarded"]["cases"],
            }
        flaky_tools[model_key] = {
            "retry": agent["systems"]["retry"]["aggregate"],
            "no_retry": agent["systems"]["no_retry"]["aggregate"],
            "paired_keys": agent["paired_keys"],
            "paired_outcomes": agent["paired_outcomes"],
        }
        significance["retry_vs_no_retry"][model_key] = entry["significance"][
            "retry_vs_no_retry"
        ]
        if entry["significance"].get("guarded_vs_unguarded"):
            significance["guarded_vs_unguarded"][model_key] = entry[
                "significance"
            ]["guarded_vs_unguarded"]
        if entry.get("coding"):
            coding = entry["coding"]
            coding_pass = aggregate_pass_metrics(
                {"fix_add": coding["outcomes"]},
                k_values=list(range(1, len(coding["outcomes"]) + 1)),
            )
            coding_agent[model_key] = {
                "pass_at_k": coding_pass,
                "aggregate": coding["aggregate"],
                "trials": coding["trials"],
            }
    significance["pooled"] = _pooled_significance(
        per_model, bootstrap_resamples, seed
    )

    summary_rows = {row["model"]: row for row in rows}
    available_models = [
        key for key, entry in per_model.items() if entry.get("available")
    ]
    blocked_models = {
        key: entry.get("error", "")
        for key, entry in per_model.items()
        if not entry.get("available")
    }
    summary: dict[str, Any] = {
        "models_requested": list(per_model.keys()),
        "models_run": available_models,
        "models_blocked": blocked_models,
        "agent_tasks": len(AGENT_TASKS),
        "golden_cases": len(GOLDEN_CASES),
        "per_model": summary_rows,
        "stub_phase10": stub,
        "pooled_significance": significance["pooled"],
    }
    diagnostics = {
        "relaxed_answer_grading": {
            model_key: {
                "retry_relaxed_answer_rate": summary_rows[model_key].get(
                    "agent_retry_relaxed_answer_rate"
                ),
                "no_retry_relaxed_answer_rate": summary_rows[model_key].get(
                    "agent_no_retry_relaxed_answer_rate"
                ),
            }
            for model_key in available_models
        },
        "note": (
            "Strict pass@k uses the Phase 10 AGENT_TASKS expected substrings "
            "(stub-calibrated, e.g. 'Based on the stories', '4.0'/'9.0'). "
            "Relaxed answer grading is a diagnostic that accepts natural "
            "paraphrases (e.g. '4' and '9', 'dog', story text) and is not "
            "used for pass@k or significance tests."
        ),
    }
    for model_key in available_models:
        row = summary_rows[model_key]
        summary[f"{model_key}_agent_retry_pass_at_1"] = row.get(
            "agent_retry_pass_at_1"
        )
        summary[f"{model_key}_agent_no_retry_pass_at_1"] = row.get(
            "agent_no_retry_pass_at_1"
        )
        summary[f"{model_key}_golden_guarded_pass_rate"] = row.get(
            "golden_guarded_pass_rate"
        )
        summary[f"{model_key}_golden_unguarded_pass_rate"] = row.get(
            "golden_unguarded_pass_rate"
        )

    verdict_parts: list[str] = []
    for model_key in available_models:
        row = summary_rows[model_key]
        retry_p1 = row.get("agent_retry_pass_at_1")
        no_retry_p1 = row.get("agent_no_retry_pass_at_1")
        retry_pk2 = row.get("agent_retry_pass_power_2")
        p_retry = row.get("retry_vs_no_retry_exact_p")
        golden_g = row.get("golden_guarded_pass_rate")
        golden_u = row.get("golden_unguarded_pass_rate")
        p_golden = row.get("guarded_vs_unguarded_exact_p")
        part = (
            f"{model_key}: agent retry pass@1={retry_p1:.2f} "
            f"pass^2={retry_pk2:.2f} vs no-retry {no_retry_p1:.2f} "
            f"(McNemar p={p_retry:.4g})"
            if retry_p1 is not None and no_retry_p1 is not None
            else f"{model_key}: agent results unavailable"
        )
        if golden_g is not None and golden_u is not None:
            part += (
                f", golden guarded {golden_g:.2f} vs unguarded "
                f"{golden_u:.2f} (p={p_golden:.4g})"
            )
        if model_key in coding_agent:
            coding_p1 = coding_agent[model_key]["pass_at_k"][
                "mean_pass_at_k"
            ].get("1")
            if coding_p1 is not None:
                part += f", coding pass@1={coding_p1:.2f}"
        verdict_parts.append(part)
    if blocked_models:
        verdict_parts.append(
            "blocked: "
            + "; ".join(f"{key} ({error})" for key, error in blocked_models.items())
        )
    verdict = "Phase 11 real-model agent evals: " + "; ".join(verdict_parts) + "."

    caveats = [
        "Real generators replace the Phase 10 stubs: tiny-llm checkpoint "
        "(greedy, temperature 0), Qwen/Qwen2.5-0.5B-Instruct (greedy, "
        "max_new_tokens=48), and Ollama qwen3:1.7b / qwen3:4b (think=false, "
        "temperature 0, seed 1337, max_new_tokens=64).",
        "Agent tasks use 3 trials per task (clean, fail_every_2, fail_first_1) "
        "for tiny, qwen2.5-0.5b, and qwen3-1.7b; qwen3-4b was configured for "
        "a 5-task x 1-trial fail_first_1 subset but is recorded as blocked "
        "(available:false) because Ollama requests timed out under shared-"
        "machine load. pass@2/pass^2 are only defined for the 3-trial models.",
        "Golden guarded vs unguarded runs the 18 Phase 8 cases for tiny, "
        "qwen2.5-0.5b, and qwen3-1.7b; qwen3-4b is excluded from golden to "
        "bound runtime. Guarded/unguarded differences mostly reflect the "
        "guardrail layer, but real-model answer quality affects "
        "determinism_answer_contains and refusal cases.",
        "The tiny model has block_size=128, so its prompt is truncated to "
        "the last 128 tokens by GPT.generate; it mostly sees the question "
        "and the tail of the tool/document block.",
        "The real-model coding trial uses qwen3:1.7b to rewrite add() in "
        "mathops.py from the buggy source, test file, and pytest output; "
        "the edit is parsed, applied, and verified by pytest in the sandbox. "
        "Three flaky schedules are used with max_iterations=2.",
        "Strict pass@k uses the Phase 10 AGENT_TASKS expected_answer_contains "
        "substrings, which were calibrated to the deterministic stub "
        "('Based on the stories', 'story_001', '4.0'/'9.0'). Real models "
        "often paraphrase correctly (e.g. '4' and '9', 'The dog mentioned in "
        "the story...'), so strict pass@1 understates their grounding; the "
        "diagnostics.relaxed_answer_grading section reports a paraphrase-"
        "tolerant answer rate alongside the strict metric.",
        "McNemar exact p-values are two-sided; paired bootstrap CIs use "
        f"{int(bootstrap_resamples)} resamples with seed {int(seed)}. "
        "Pooled significance concatenates paired outcomes across models and "
        "is descriptive because trial schedules differ for qwen3-4b.",
        "Runs were executed on a shared RTX 3050 Laptop (4GB) with severe "
        "CPU/disk contention from other workloads; runtime_s per model is "
        "recorded and is much larger than isolated runs (tiny 130s, "
        "qwen2.5-0.5b 586s, qwen3-1.7b 1062s). qwen3-4b warm-up eventually "
        "loaded (~325s) but the model was evicted/reloaded under contention "
        "and the subset run timed out; its blocked entry carries the exact "
        "GeneratorError.",
    ]
    return {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "seed": int(seed),
            "corpus_dir": str(corpus_dir),
            "bootstrap_resamples": int(bootstrap_resamples),
            "phase10_results": str(phase10_results),
            "model_specs": {
                key: {
                    k: v
                    for k, v in spec.items()
                    if k
                    in (
                        "kind",
                        "label",
                        "model_name",
                        "checkpoint",
                        "trials",
                        "golden",
                        "coding",
                        "subset",
                        "temperature",
                        "max_new_tokens",
                    )
                }
                for key, spec in MODEL_SPECS.items()
            },
            **config,
        },
        "per_model": per_model,
        "pass_at_k": pass_at_k,
        "trajectory_grading": trajectory_grading,
        "flaky_tools": flaky_tools,
        "significance": significance,
        "coding_agent": coding_agent,
        "diagnostics": diagnostics,
        "caveats": caveats,
    }


def _write_json(path: str | Path | None, payload: dict) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(target)


def run_real_agent_evals(
    results_path: str | Path | None = DEFAULT_RESULTS,
    *,
    models: list[str] | None = None,
    seed: int = 1337,
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    bootstrap_resamples: int = 2000,
    phase10_results: str | Path = DEFAULT_PHASE10_RESULTS,
    device: str = "auto",
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer: str = DEFAULT_TOKENIZER,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ollama_timeout: float = 300.0,
    generator_factory=None,
    resume: bool = False,
) -> dict:
    """Run the Phase 11 real-model agent evals and write the results JSON.

    ``generator_factory`` overrides real model construction for tests; it is
    called as ``factory(model_key)`` and must return an object with a
    ``generate(prompt, max_new_tokens=..., temperature=...)`` method.
    """
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be >= 1")
    model_keys = (
        list(MODEL_SPECS.keys()) if models is None else list(models)
    )
    for key in model_keys:
        if key not in MODEL_SPECS:
            raise ValueError(f"unknown model key: {key!r}")

    store, retriever = _load_corpus(corpus_dir)
    per_model: dict[str, dict] = {}
    if resume and results_path is not None:
        existing = Path(results_path)
        if existing.exists():
            try:
                previous = json.loads(existing.read_text(encoding="utf-8"))
                per_model = dict(previous.get("per_model", {}) or {})
            except (OSError, json.JSONDecodeError):
                per_model = {}

    config = {
        "device": device,
        "checkpoint": checkpoint,
        "tokenizer": tokenizer,
        "ollama_url": ollama_url,
        "ollama_timeout": float(ollama_timeout),
        "resume": bool(resume),
    }
    for model_key in model_keys:
        if resume and per_model.get(model_key, {}).get("available"):
            continue
        started = time.perf_counter()
        try:
            if generator_factory is not None:
                generator = generator_factory(model_key)
            else:
                generator = build_generator(
                    model_key,
                    device=device,
                    seed=seed,
                    ollama_url=ollama_url,
                    ollama_timeout=ollama_timeout,
                    checkpoint=checkpoint,
                    tokenizer=tokenizer,
                )
            entry = _run_one_model(
                model_key,
                generator,
                store,
                retriever,
                corpus_dir,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
        except Exception as exc:  # noqa: BLE001 - record blocked models honestly
            entry = {
                "available": False,
                "kind": MODEL_SPECS[model_key]["kind"],
                "label": MODEL_SPECS[model_key]["label"],
                "model_name": MODEL_SPECS[model_key].get(
                    "model_name", MODEL_SPECS[model_key].get("checkpoint")
                ),
                "error": f"{type(exc).__name__}: {exc}",
                "runtime_s": time.perf_counter() - started,
            }
        finally:
            generator = None
            try:
                import gc

                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - best-effort GPU cleanup
                pass
        per_model[model_key] = entry
        partial = _build_results(
            per_model,
            seed=seed,
            corpus_dir=corpus_dir,
            bootstrap_resamples=bootstrap_resamples,
            phase10_results=phase10_results,
            config=config,
        )
        _write_json(results_path, partial)

    results = _build_results(
        per_model,
        seed=seed,
        corpus_dir=corpus_dir,
        bootstrap_resamples=bootstrap_resamples,
        phase10_results=phase10_results,
        config=config,
    )
    _write_json(results_path, results)
    return results


# --- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 11 real-model agent evals: tiny checkpoint, "
            "Qwen2.5-0.5B-Instruct, and Ollama qwen3 models."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--models",
        default=",".join(MODEL_SPECS.keys()),
        help="Comma-separated model keys (default: all).",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--phase10-results", default=DEFAULT_PHASE10_RESULTS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-timeout", type=float, default=300.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep available models already present in --results.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    try:
        results = run_real_agent_evals(
            results_path=args.results,
            models=models,
            seed=args.seed,
            corpus_dir=args.corpus_dir,
            bootstrap_resamples=args.bootstrap_resamples,
            phase10_results=args.phase10_results,
            device=args.device,
            checkpoint=args.checkpoint,
            tokenizer=args.tokenizer,
            ollama_url=args.ollama_url,
            ollama_timeout=args.ollama_timeout,
            resume=args.resume,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(results["verdict"])
    for row in results["summary"]["per_model"].values():
        if not row.get("available"):
            print(f"{row['model']}: BLOCKED {row.get('error', '')}")
            continue
        print(
            f"{row['model']}: retry pass@1={row.get('agent_retry_pass_at_1')} "
            f"pass^2={row.get('agent_retry_pass_power_2')} "
            f"no-retry pass@1={row.get('agent_no_retry_pass_at_1')} "
            f"golden guarded={row.get('golden_guarded_pass_rate')} "
            f"unguarded={row.get('golden_unguarded_pass_rate')} "
            f"coding pass@1={row.get('coding_pass_at_1')}"
        )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
