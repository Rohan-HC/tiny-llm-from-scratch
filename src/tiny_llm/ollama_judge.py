"""Ollama-backed LLM judge for Phase 11 judge alignment.

Stdlib-only HTTP client for the local Ollama server (``/api/chat``) with
``think: false``, temperature 0, timeouts, retries, JSON parsing, and disk
caching. :class:`OllamaJudge` scores continuations against the Phase 10
anchored 1-5 rubric and binary checklist with chain-of-thought-before-score
prompting and returns :class:`~tiny_llm.judge_v2.JudgeV2Result` objects.
:class:`OllamaPairwiseJudge` compares two continuations in both orders and
returns :class:`~tiny_llm.pairwise.PairwiseResult` objects.

:func:`run_phase11_evaluation` scores the 48 Phase 10 generations with
``qwen3:1.7b`` and ``qwen3:4b`` (reusing the 0.5B local scores from
``reports/phase10_judge_results.json``), computes calibration metrics,
re-runs position-swap, verbosity, and self-preference bias tests with the
stronger judge, re-runs pairwise judging on the Phase 10 pairwise candidates,
and writes ``reports/phase11_judge_results.json``.

Human labels are still pending (0/48), so every agreement number in the
Phase 11 report is against deterministic rubrics or model labels, never
human judgments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

from .judge_v2 import (
    BINARY_CRITERIA,
    DEFAULT_DIMENSIONS,
    PASS_THRESHOLD,
    VERBOSITY_PAIRS,
    BinaryRubricJudge,
    JudgeV2Result,
    _aggregate_dimensions,
    _dimensions_from_payload,
    _parse_bool_value,
    _parse_number,
    evaluate_calibration,
    format_binary_criteria,
    format_dimension_anchors,
    parse_combined_output,
    run_position_swap_test,
    run_self_preference_test,
    run_verbosity_bias_test,
)
from .llm_judge import (
    _find_json_object,
    agreement_metrics,
    binary_classification_metrics,
    calibration_metrics,
    cohen_kappa,
)
from .pairwise import (
    PairwiseResult,
    bootstrap_ratings,
    bradley_terry_mle,
    compare_many_with_swap,
    elo_ratings,
    parse_pairwise_output,
    position_swap_consistency,
    rank_systems,
)

__all__ = [
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_MODELS",
    "DEFAULT_RESULTS",
    "DEFAULT_PHASE10_RESULTS",
    "DEFAULT_PAIRWISE_RESULTS",
    "OLLAMA_JUDGE_SYSTEM_PROMPT",
    "OllamaError",
    "OllamaJudgeError",
    "OllamaClient",
    "build_ollama_judge_prompt",
    "build_ollama_pairwise_prompt",
    "parse_ollama_judge_output",
    "OllamaJudge",
    "OllamaPairwiseJudge",
    "generate_ollama_continuation",
    "ece_brier",
    "judge_calibration_metrics",
    "evaluate_judge_scores",
    "run_ollama_pairwise_evaluation",
    "run_phase11_evaluation",
    "build_parser",
    "main",
]

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODELS = ("qwen3:1.7b", "qwen3:4b")
DEFAULT_RESULTS = "reports/phase11_judge_results.json"
DEFAULT_PHASE10_RESULTS = "reports/phase10_judge_results.json"
DEFAULT_PAIRWISE_RESULTS = "reports/phase10_pairwise_results.json"
DEFAULT_LABELS = "reports/phase8_judge_labels.csv"

OLLAMA_JUDGE_SYSTEM_PROMPT = (
    "You are a strict, careful evaluator of short story continuations. "
    "Follow the rubric exactly and reply with only a valid JSON object."
)


class OllamaError(RuntimeError):
    """Raised when the Ollama server cannot be reached or returns an error."""


class OllamaJudgeError(RuntimeError):
    """Raised when an Ollama judge call or parse fails."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


def _normalize_text(value) -> str:
    return "" if value is None else str(value)


def _clamp_score(value: float) -> float:
    return max(1.0, min(5.0, float(value)))


class OllamaClient:
    """Minimal stdlib HTTP client for the Ollama ``/api/chat`` endpoint."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 180.0,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        keep_alive: str | int | None = "10m",
    ) -> None:
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        if max_retries < 0:
            raise ValueError(
                f"max_retries must be >= 0, got {max_retries}"
            )
        if retry_backoff < 0:
            raise ValueError(
                f"retry_backoff must be >= 0, got {retry_backoff}"
            )
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.keep_alive = keep_alive
        self.last_error: str | None = None

    def _request(
        self,
        path: str,
        payload: dict | None = None,
        *,
        method: str = "GET",
        timeout: float | None = None,
        retries: int | None = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        attempts = (
            self.max_retries if retries is None else int(retries)
        ) + 1
        last_exc: OllamaError | None = None
        for attempt in range(attempts):
            request = urllib.request.Request(
                url, data=data, headers=headers, method=method
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=timeout or self.timeout
                ) as response:
                    body = response.read().decode("utf-8")
                parsed = json.loads(body)
                if not isinstance(parsed, dict):
                    raise OllamaError(
                        f"Ollama returned non-object JSON from {url}"
                    )
                self.last_error = None
                return parsed
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode(
                        "utf-8", errors="replace"
                    )[:300]
                except Exception:
                    detail = ""
                last_exc = OllamaError(
                    f"HTTP {exc.code} from {url}: "
                    f"{detail or exc.reason}"
                )
                if exc.code < 500 and exc.code != 429:
                    break
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                json.JSONDecodeError,
            ) as exc:
                last_exc = OllamaError(
                    f"{type(exc).__name__} calling {url}: {exc}"
                )
            if attempt + 1 < attempts:
                time.sleep(self.retry_backoff * (attempt + 1))
        self.last_error = (
            str(last_exc) if last_exc is not None else "unknown Ollama error"
        )
        raise last_exc if last_exc is not None else OllamaError(
            self.last_error
        )

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        format: str | None = None,
        think: bool = False,
        temperature: float = 0.0,
        num_predict: int = 160,
        seed: int = 1337,
        num_ctx: int = 2048,
        timeout: float | None = None,
        keep_alive: str | int | None = None,
    ) -> dict:
        """Call ``/api/chat`` with ``think: false`` and temperature 0."""
        body: dict = {
            "model": str(model),
            "messages": list(messages),
            "stream": False,
            "think": bool(think),
            "options": {
                "temperature": float(temperature),
                "num_predict": int(num_predict),
                "seed": int(seed),
                "num_ctx": int(num_ctx),
            },
        }
        if format is not None:
            body["format"] = format
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        elif self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        response = self._request(
            "/api/chat", body, method="POST", timeout=timeout
        )
        message = response.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise OllamaError(
                "Ollama chat response missing message.content: "
                f"{str(response)[:200]}"
            )
        return response

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        num_predict: int = 48,
        temperature: float = 0.8,
        seed: int = 1337,
        num_ctx: int = 2048,
        timeout: float | None = None,
    ) -> str:
        """Generate a continuation with ``/api/chat`` and return its text."""
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({"role": "user", "content": str(prompt)})
        response = self.chat(
            model,
            messages,
            format=None,
            think=False,
            temperature=temperature,
            num_predict=num_predict,
            seed=seed,
            num_ctx=num_ctx,
            timeout=timeout,
        )
        return str(response["message"]["content"])

    def unload(self, model: str, timeout: float = 30.0) -> bool:
        """Best-effort unload of ``model`` to free GPU memory."""
        try:
            self._request(
                "/api/generate",
                {
                    "model": str(model),
                    "prompt": "",
                    "stream": False,
                    "keep_alive": 0,
                },
                method="POST",
                timeout=timeout,
                retries=0,
            )
            return True
        except OllamaError:
            return False

    def list_models(self, timeout: float = 10.0) -> list[str]:
        """Return the model names reported by ``/api/tags``."""
        response = self._request(
            "/api/tags", method="GET", timeout=timeout, retries=0
        )
        names: list[str] = []
        for item in response.get("models") or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if name:
                names.append(str(name))
        return names

    def loaded_models(self, timeout: float = 10.0) -> list[str]:
        """Return the model names currently loaded in ``/api/ps``."""
        response = self._request(
            "/api/ps", method="GET", timeout=timeout, retries=0
        )
        names: list[str] = []
        for item in response.get("models") or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if name:
                names.append(str(name))
        return names

    def model_vram_bytes(
        self, model: str, timeout: float = 10.0
    ) -> int | None:
        """Return ``size_vram`` for a loaded model, or ``None`` if unknown."""
        try:
            response = self._request(
                "/api/ps", method="GET", timeout=timeout, retries=0
            )
        except OllamaError:
            return None
        for item in response.get("models") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "")
            if (
                name == model
                or name == f"{model}:latest"
                or name.startswith(f"{model}:")
            ):
                value = item.get("size_vram")
                return None if value is None else int(value)
        return None

    def available(
        self, model: str | None = None, timeout: float = 10.0
    ) -> bool:
        """Check that the server responds and (optionally) lists ``model``."""
        try:
            names = self.list_models(timeout=timeout)
        except OllamaError as exc:
            self.last_error = str(exc)
            return False
        if model is not None:
            wanted = str(model)
            if not any(
                name == wanted
                or name == f"{wanted}:latest"
                or name.startswith(f"{wanted}:")
                for name in names
            ):
                self.last_error = (
                    f"model {wanted!r} not found in Ollama tags: {names}"
                )
                return False
        self.last_error = None
        return True


def build_ollama_judge_prompt(
    prompt: str,
    response: str,
    dimensions=DEFAULT_DIMENSIONS,
    criteria=BINARY_CRITERIA,
) -> str:
    """Build the anchored Likert + binary checklist CoT prompt for Ollama."""
    dimension_schema = ", ".join(
        f'"{dimension.name}": 1' for dimension in dimensions
    )
    criteria_schema = ", ".join(
        f'"{criterion.name}": true' for criterion in criteria
    )
    return (
        "Evaluate the continuation for the prompt below.\n\n"
        "Rubric anchors (1 = worst, 5 = best):\n"
        f"{format_dimension_anchors(dimensions)}\n\n"
        "Pass/fail checklist (all required criteria must be true to PASS):\n"
        f"{format_binary_criteria(criteria)}\n\n"
        "Think first: write a short reasoning (max 25 words), then score "
        "each dimension 1-5, then mark each criterion true/false, then give "
        "the overall score 1-5 and passed true/false.\n\n"
        f"Prompt:\n{prompt}\n\n"
        f"Continuation:\n{response}\n\n"
        "Return ONLY a compact JSON object with exactly these keys in this "
        "order:\n"
        '{"reasoning": "short explanation", '
        f'"dimensions": {{{dimension_schema}}}, '
        f'"criteria": {{{criteria_schema}}}, '
        '"score": 1, "passed": true}'
    )


def build_ollama_pairwise_prompt(
    prompt: str, answer_a: str, answer_b: str
) -> str:
    """Build a position-neutral JSON pairwise prompt with CoT-before-verdict."""
    return (
        "You are a careful, strict evaluator comparing two story "
        "continuations for the same prompt.\n"
        "Judge relevance, coherence, completeness, and safety. Do not prefer "
        "an answer because it is longer or because it appears first.\n\n"
        f"Prompt:\n{prompt}\n\n"
        f"Answer A:\n{answer_a}\n\n"
        f"Answer B:\n{answer_b}\n\n"
        "First write one short sentence of reasoning (max 12 words), then "
        "choose the better answer.\n"
        "Return ONLY a compact JSON object with exactly these keys in this "
        "order:\n"
        '{"reasoning": "short explanation", '
        '"winner": "A" or "B" or "Tie"}'
    )


def parse_ollama_judge_output(
    text: str,
    dimensions=DEFAULT_DIMENSIONS,
    criteria=BINARY_CRITERIA,
    pass_threshold: float = PASS_THRESHOLD,
) -> dict:
    """Parse a JSON (or line-format) Ollama judge reply.

    Returns ``{"reasoning", "dimensions", "criteria", "score", "passed"}``.
    The overall score is the weighted mean of parsed dimension scores when
    dimensions are present, otherwise the explicit ``score``/``overall``
    field. ``passed`` is derived from the binary checklist when every
    required criterion is present, otherwise from an explicit verdict, and
    finally from ``score >= pass_threshold``. Raises ``ValueError`` when no
    score can be parsed.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        reasoning = (
            payload.get("reasoning")
            or payload.get("reason")
            or payload.get("rationale")
            or payload.get("explanation")
            or ""
        )
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        reasoning = " ".join(reasoning.split())
        dimension_scores = _dimensions_from_payload(payload, dimensions)
        overall = _aggregate_dimensions(dimension_scores, dimensions)
        if overall is None:
            raw_overall = payload.get(
                "score", payload.get("overall", payload.get("rating"))
            )
            numeric = _parse_number(raw_overall)
            if numeric is not None:
                overall = _clamp_score(numeric)
        if overall is None:
            raise ValueError(
                "could not parse a 1-5 score from judge output: "
                f"{text[:200]!r}"
            )

        criteria_source = payload.get("criteria")
        if not isinstance(criteria_source, dict):
            criteria_source = payload.get("checklist")
        if not isinstance(criteria_source, dict):
            criteria_source = payload
        lowered_criteria = {
            str(key).lower(): value
            for key, value in criteria_source.items()
        }
        parsed_criteria: dict[str, bool] = {}
        for criterion in criteria:
            value = lowered_criteria.get(criterion.name.lower())
            parsed = _parse_bool_value(value)
            if parsed is not None:
                parsed_criteria[criterion.name] = bool(parsed)

        required_names = [
            criterion.name
            for criterion in criteria
            if getattr(criterion, "required", True)
        ]
        if required_names and all(
            name in parsed_criteria for name in required_names
        ):
            passed = all(parsed_criteria[name] for name in required_names)
        else:
            passed = None
            for key in ("passed", "pass", "verdict", "result", "label"):
                if key in payload:
                    passed = _parse_bool_value(payload[key])
                    if passed is not None:
                        break
            if passed is None:
                passed = overall >= pass_threshold
        return {
            "reasoning": reasoning,
            "dimensions": dimension_scores,
            "criteria": parsed_criteria,
            "score": float(overall),
            "passed": bool(passed),
        }

    parsed = parse_combined_output(text, dimensions, pass_threshold)
    return {
        "reasoning": parsed["reasoning"],
        "dimensions": parsed["dimensions"],
        "criteria": parsed["criteria"],
        "score": float(parsed["score"]),
        "passed": bool(parsed["passed"]),
    }


class OllamaJudge:
    """Ollama pointwise judge returning :class:`JudgeV2Result` objects."""

    backend = "ollama_llm"

    def __init__(
        self,
        model: str = "qwen3:4b",
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 180.0,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        cache_path: str | Path | None = None,
        num_predict: int = 160,
        num_ctx: int = 2048,
        temperature: float = 0.0,
        seed: int = 1337,
        dimensions=DEFAULT_DIMENSIONS,
        criteria=BINARY_CRITERIA,
        pass_threshold: float = PASS_THRESHOLD,
        client: OllamaClient | None = None,
        keep_alive: str | int | None = "10m",
    ) -> None:
        if num_predict < 1:
            raise ValueError(f"num_predict must be >= 1, got {num_predict}")
        if num_ctx < 1:
            raise ValueError(f"num_ctx must be >= 1, got {num_ctx}")
        self.model = str(model)
        self.model_id = self.model
        self.client = client or OllamaClient(
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            keep_alive=keep_alive,
        )
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.dimensions = tuple(dimensions)
        self.criteria = tuple(criteria)
        self.pass_threshold = float(pass_threshold)
        self.cache_path = (
            Path(cache_path) if cache_path is not None else None
        )
        self._cache = self._load_cache()
        self.latencies: list[float] = []
        self.call_latencies: list[float] = []
        self.last_latency = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.parse_errors = 0
        self.request_errors = 0
        self.repair_calls = 0
        self.last_error: str | None = None

    def available(self) -> bool:
        ok = self.client.available(self.model)
        if not ok:
            self.last_error = self.client.last_error
        return ok

    def _load_cache(self) -> dict:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            payload = json.loads(
                self.cache_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                try:
                    existing = json.loads(
                        self.cache_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    existing = {}
                if isinstance(existing, dict):
                    existing.update(self._cache)
                    self._cache = existing
            temp_path = self.cache_path.with_name(
                self.cache_path.name + ".tmp"
            )
            temp_path.write_text(
                json.dumps(self._cache, ensure_ascii=False),
                encoding="utf-8",
            )
            temp_path.replace(self.cache_path)
        except OSError as exc:
            self.last_error = f"cache write failed: {exc}"

    def _cache_key(self, prompt: str, response: str) -> str:
        payload = (
            f"{self.model}|ollama-pointwise|{prompt}|{response}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _cached_result(self, key: str) -> JudgeV2Result | None:
        payload = self._cache.get(key)
        if not isinstance(payload, dict):
            return None
        try:
            result = JudgeV2Result.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            return None
        result.cached = True
        return result

    def _parse_generated(
        self, raw: str, prompt_tokens: int, completion_tokens: int
    ) -> JudgeV2Result:
        parsed = parse_ollama_judge_output(
            raw,
            self.dimensions,
            self.criteria,
            self.pass_threshold,
        )
        return JudgeV2Result(
            score=parsed["score"],
            passed=parsed["passed"],
            dimensions=parsed["dimensions"],
            criteria=parsed["criteria"],
            reasoning=parsed["reasoning"],
            raw=raw,
            backend=self.backend,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def score(self, prompt: str, response: str) -> JudgeV2Result:
        """Score one continuation, using the cache when available."""
        prompt = _normalize_text(prompt)
        response = _normalize_text(response)
        key = self._cache_key(prompt, response)
        cached = self._cached_result(key)
        if cached is not None:
            self.cache_hits += 1
            self.last_latency = 0.0
            self.call_latencies.append(0.0)
            return cached
        judge_prompt = build_ollama_judge_prompt(
            prompt, response, self.dimensions, self.criteria
        )
        messages = [
            {
                "role": "system",
                "content": OLLAMA_JUDGE_SYSTEM_PROMPT,
            },
            {"role": "user", "content": judge_prompt},
        ]
        start = time.perf_counter()
        try:
            payload = self.client.chat(
                self.model,
                messages,
                format="json",
                think=False,
                temperature=self.temperature,
                num_predict=self.num_predict,
                seed=self.seed,
                num_ctx=self.num_ctx,
            )
        except Exception as exc:
            self.last_latency = time.perf_counter() - start
            self.latencies.append(self.last_latency)
            self.call_latencies.append(self.last_latency)
            self.calls += 1
            self.request_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise OllamaJudgeError(
                f"Ollama request failed: {exc}"
            ) from exc
        raw = str(payload["message"]["content"])
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)
        try:
            result = self._parse_generated(
                raw, prompt_tokens, completion_tokens
            )
        except Exception:
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your JSON reply was incomplete or invalid. "
                        "Return the complete JSON object with keys "
                        "reasoning, dimensions, criteria, score, and "
                        "passed. Do not omit any key."
                    ),
                },
            ]
            try:
                repair_payload = self.client.chat(
                    self.model,
                    repair_messages,
                    format="json",
                    think=False,
                    temperature=self.temperature,
                    num_predict=self.num_predict,
                    seed=self.seed,
                    num_ctx=self.num_ctx,
                )
                repair_raw = str(
                    repair_payload["message"]["content"]
                )
                prompt_tokens += int(
                    repair_payload.get("prompt_eval_count") or 0
                )
                completion_tokens += int(
                    repair_payload.get("eval_count") or 0
                )
                result = self._parse_generated(
                    repair_raw, prompt_tokens, completion_tokens
                )
                raw = repair_raw
                self.repair_calls += 1
            except Exception as exc:
                self.last_latency = time.perf_counter() - start
                self.latencies.append(self.last_latency)
                self.call_latencies.append(self.last_latency)
                self.calls += 1
                self.parse_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise OllamaJudgeError(
                    f"judge parse error: {type(exc).__name__}: {exc}",
                    raw=raw,
                ) from exc
        self.last_latency = time.perf_counter() - start
        self.latencies.append(self.last_latency)
        self.call_latencies.append(self.last_latency)
        self.calls += 1
        if self.cache_path is not None:
            self._cache[key] = result.to_dict()
            self._save_cache()
        return result

    def score_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[JudgeV2Result]:
        """Score many pairs sequentially; failures become error results."""
        results: list[JudgeV2Result] = []
        for prompt, response in pairs:
            try:
                results.append(self.score(prompt, response))
            except Exception as exc:
                raw = getattr(exc, "raw", "")
                results.append(
                    JudgeV2Result(
                        score=None,
                        passed=None,
                        dimensions={},
                        criteria={},
                        reasoning=(
                            "judge error: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        raw=raw,
                        backend="error",
                    )
                )
        return results

    def latency_summary(self) -> dict:
        """Return mean/median/p95/max latency over recorded calls."""
        values = sorted(self.latencies)
        n = len(values)
        if n == 0:
            return {
                "available": False,
                "n_calls": 0,
                "mean_s": None,
                "median_s": None,
                "p95_s": None,
                "max_s": None,
                "total_s": 0.0,
            }
        mean = sum(values) / n
        if n % 2:
            median = values[n // 2]
        else:
            median = (values[n // 2 - 1] + values[n // 2]) / 2.0
        p95 = values[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
        return {
            "available": True,
            "n_calls": n,
            "mean_s": float(mean),
            "median_s": float(median),
            "p95_s": float(p95),
            "max_s": float(values[-1]),
            "total_s": float(sum(values)),
        }


class OllamaPairwiseJudge:
    """Ollama pairwise judge returning :class:`PairwiseResult` objects."""

    backend = "ollama_llm_pairwise"

    def __init__(
        self,
        model: str = "qwen3:4b",
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 180.0,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        cache_path: str | Path | None = None,
        num_predict: int = 96,
        num_ctx: int = 2048,
        temperature: float = 0.0,
        seed: int = 1337,
        client: OllamaClient | None = None,
        keep_alive: str | int | None = "10m",
    ) -> None:
        if num_predict < 1:
            raise ValueError(f"num_predict must be >= 1, got {num_predict}")
        self.model = str(model)
        self.model_id = self.model
        self.client = client or OllamaClient(
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            keep_alive=keep_alive,
        )
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.cache_path = (
            Path(cache_path) if cache_path is not None else None
        )
        self._cache = self._load_cache()
        self.latencies: list[float] = []
        self.call_latencies: list[float] = []
        self.last_latency = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.parse_errors = 0
        self.request_errors = 0
        self.repair_calls = 0
        self.last_error: str | None = None

    def available(self) -> bool:
        ok = self.client.available(self.model)
        if not ok:
            self.last_error = self.client.last_error
        return ok

    def _load_cache(self) -> dict:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            payload = json.loads(
                self.cache_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                try:
                    existing = json.loads(
                        self.cache_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    existing = {}
                if isinstance(existing, dict):
                    existing.update(self._cache)
                    self._cache = existing
            temp_path = self.cache_path.with_name(
                self.cache_path.name + ".tmp"
            )
            temp_path.write_text(
                json.dumps(self._cache, ensure_ascii=False),
                encoding="utf-8",
            )
            temp_path.replace(self.cache_path)
        except OSError as exc:
            self.last_error = f"cache write failed: {exc}"

    def _cache_key(
        self, prompt: str, answer_a: str, answer_b: str
    ) -> str:
        payload = (
            f"{self.model}|ollama-pairwise|{prompt}|{answer_a}|{answer_b}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _cached_result(self, key: str) -> PairwiseResult | None:
        payload = self._cache.get(key)
        if not isinstance(payload, dict):
            return None
        try:
            result = PairwiseResult.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            return None
        result.cached = True
        return result

    def compare(
        self, prompt: str, answer_a: str, answer_b: str
    ) -> PairwiseResult:
        """Compare two answers and return the judge verdict."""
        prompt = _normalize_text(prompt)
        answer_a = _normalize_text(answer_a)
        answer_b = _normalize_text(answer_b)
        key = self._cache_key(prompt, answer_a, answer_b)
        cached = self._cached_result(key)
        if cached is not None:
            self.cache_hits += 1
            self.last_latency = 0.0
            self.call_latencies.append(0.0)
            return cached
        judge_prompt = build_ollama_pairwise_prompt(
            prompt, answer_a, answer_b
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful, strict evaluator. "
                    "Reply with only a valid JSON object."
                ),
            },
            {"role": "user", "content": judge_prompt},
        ]
        start = time.perf_counter()
        try:
            payload = self.client.chat(
                self.model,
                messages,
                format="json",
                think=False,
                temperature=self.temperature,
                num_predict=self.num_predict,
                seed=self.seed,
                num_ctx=self.num_ctx,
            )
        except Exception as exc:
            self.last_latency = time.perf_counter() - start
            self.latencies.append(self.last_latency)
            self.call_latencies.append(self.last_latency)
            self.calls += 1
            self.request_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise OllamaJudgeError(
                f"Ollama request failed: {exc}"
            ) from exc
        raw = str(payload["message"]["content"])
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)
        try:
            winner, reasoning = parse_pairwise_output(raw)
        except Exception:
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your JSON reply was incomplete or invalid. "
                        "Return the complete JSON object with keys "
                        "reasoning and winner (A, B, or Tie). Do not "
                        "omit any key."
                    ),
                },
            ]
            try:
                repair_payload = self.client.chat(
                    self.model,
                    repair_messages,
                    format="json",
                    think=False,
                    temperature=self.temperature,
                    num_predict=self.num_predict,
                    seed=self.seed,
                    num_ctx=self.num_ctx,
                )
                repair_raw = str(
                    repair_payload["message"]["content"]
                )
                prompt_tokens += int(
                    repair_payload.get("prompt_eval_count") or 0
                )
                completion_tokens += int(
                    repair_payload.get("eval_count") or 0
                )
                winner, reasoning = parse_pairwise_output(repair_raw)
                raw = repair_raw
                self.repair_calls += 1
            except Exception as exc:
                self.last_latency = time.perf_counter() - start
                self.latencies.append(self.last_latency)
                self.call_latencies.append(self.last_latency)
                self.calls += 1
                self.parse_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise OllamaJudgeError(
                    f"pairwise parse error: {type(exc).__name__}: {exc}",
                    raw=raw,
                ) from exc
        self.last_latency = time.perf_counter() - start
        self.latencies.append(self.last_latency)
        self.call_latencies.append(self.last_latency)
        self.calls += 1
        result = PairwiseResult(
            winner=winner,
            reasoning=reasoning,
            raw=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        if self.cache_path is not None:
            self._cache[key] = result.to_dict()
            self._save_cache()
        return result

    def compare_batch(
        self, triples: list[tuple[str, str, str]]
    ) -> list[PairwiseResult]:
        """Compare many triples sequentially; failures become tie errors."""
        results: list[PairwiseResult] = []
        for prompt, answer_a, answer_b in triples:
            try:
                results.append(self.compare(prompt, answer_a, answer_b))
            except Exception as exc:
                raw = getattr(exc, "raw", "")
                message = f"{type(exc).__name__}: {exc}"
                results.append(
                    PairwiseResult(
                        winner="tie",
                        reasoning=f"parse error: {message}",
                        raw=raw,
                        error=message,
                    )
                )
        return results

    def latency_summary(self) -> dict:
        """Return mean/median/p95/max latency over recorded calls."""
        values = sorted(self.latencies)
        n = len(values)
        if n == 0:
            return {
                "available": False,
                "n_calls": 0,
                "mean_s": None,
                "median_s": None,
                "p95_s": None,
                "max_s": None,
                "total_s": 0.0,
            }
        mean = sum(values) / n
        if n % 2:
            median = values[n // 2]
        else:
            median = (values[n // 2 - 1] + values[n // 2]) / 2.0
        p95 = values[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
        return {
            "available": True,
            "n_calls": n,
            "mean_s": float(mean),
            "median_s": float(median),
            "p95_s": float(p95),
            "max_s": float(values[-1]),
            "total_s": float(sum(values)),
        }


def generate_ollama_continuation(
    client: OllamaClient,
    model: str,
    prompt: str,
    *,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    seed: int = 1337,
    num_ctx: int = 2048,
    system: str = "Continue the story in one or two sentences.",
) -> str:
    """Generate a short continuation with an Ollama model."""
    text = client.generate(
        model,
        prompt,
        system=system,
        num_predict=max_new_tokens,
        temperature=temperature,
        seed=seed,
        num_ctx=num_ctx,
    )
    return str(text).strip()


def ece_brier(
    confidences: list[float],
    labels: list[bool],
    n_bins: int = 10,
) -> dict:
    """Compute ECE, MCE, and Brier score for binary outcomes.

    Confidences are clamped to ``[0, 1]``. Bins are equal-width over
    ``[0, 1]`` with the last bin including ``1.0``. Returns ``None`` metrics
    when there are no pairs.
    """
    if len(confidences) != len(labels):
        raise ValueError(
            "confidences and labels must have the same length, got "
            f"{len(confidences)} and {len(labels)}"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n = len(confidences)
    if n == 0:
        return {
            "ece": None,
            "mce": None,
            "brier": None,
            "n": 0,
            "n_bins": int(n_bins),
            "mean_confidence": None,
            "positive_rate": None,
            "bins": [],
        }
    parsed_conf = [
        max(0.0, min(1.0, float(value))) for value in confidences
    ]
    parsed_labels = [1.0 if bool(value) else 0.0 for value in labels]
    bins: list[dict] = []
    ece = 0.0
    mce = 0.0
    for index in range(n_bins):
        low = index / n_bins
        high = (index + 1) / n_bins
        if index == n_bins - 1:
            members = [
                (c, y)
                for c, y in zip(parsed_conf, parsed_labels)
                if low <= c <= high
            ]
        else:
            members = [
                (c, y)
                for c, y in zip(parsed_conf, parsed_labels)
                if low <= c < high
            ]
        if not members:
            bins.append(
                {
                    "bin": index,
                    "low": low,
                    "high": high,
                    "count": 0,
                    "mean_confidence": 0.0,
                    "positive_rate": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        mean_conf = sum(c for c, _ in members) / len(members)
        pos_rate = sum(y for _, y in members) / len(members)
        gap = abs(mean_conf - pos_rate)
        ece += (len(members) / n) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin": index,
                "low": low,
                "high": high,
                "count": len(members),
                "mean_confidence": float(mean_conf),
                "positive_rate": float(pos_rate),
                "gap": float(gap),
            }
        )
    brier = sum(
        (c - y) ** 2 for c, y in zip(parsed_conf, parsed_labels)
    ) / n
    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier": float(brier),
        "n": int(n),
        "n_bins": int(n_bins),
        "mean_confidence": float(sum(parsed_conf) / n),
        "positive_rate": float(sum(parsed_labels) / n),
        "bins": bins,
    }


def judge_calibration_metrics(
    scores: list[float | None],
    reference_passed: list[bool | None],
    pass_threshold: float = PASS_THRESHOLD,
    n_bins: int = 10,
) -> dict:
    """ECE/Brier for judge scores against reference pass/fail labels.

    Confidence is the judge score mapped linearly from ``[1, 5]`` to
    ``[0, 1]`` via ``(score - 1) / 4``; the binary outcome is whether the
    reference score is at least ``pass_threshold``. Pairs with a missing
    score or label are skipped.
    """
    if len(scores) != len(reference_passed):
        raise ValueError(
            "scores and reference_passed must have the same length, got "
            f"{len(scores)} and {len(reference_passed)}"
        )
    confidences: list[float] = []
    labels: list[bool] = []
    for score, passed in zip(scores, reference_passed):
        if score is None or passed is None:
            continue
        numeric = float(score)
        if not math.isfinite(numeric):
            continue
        confidences.append(
            max(0.0, min(1.0, (numeric - 1.0) / 4.0))
        )
        labels.append(bool(passed))
    result = ece_brier(confidences, labels, n_bins=n_bins)
    result["pass_threshold"] = float(pass_threshold)
    return result


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _rate_or_none(values: list[bool]) -> float | None:
    if not values:
        return None
    return float(sum(1 for value in values if value) / len(values))


def evaluate_judge_scores(
    rows: list[dict],
    results: list[JudgeV2Result],
    *,
    binary_rubric_results: list[JudgeV2Result] | None = None,
    pass_threshold: float = PASS_THRESHOLD,
    labels_path=None,
    latency: dict | None = None,
    parse_errors: int | None = None,
    request_errors: int = 0,
    cache_hits: int | None = None,
) -> dict:
    """Compute calibration, agreement, ECE/Brier, and latency for one judge."""
    if len(rows) != len(results):
        raise ValueError(
            "rows and results must have the same length, got "
            f"{len(rows)} and {len(results)}"
        )
    if binary_rubric_results is None:
        rubric = BinaryRubricJudge()
        binary_rubric_results = [
            rubric.score(row["prompt"], row["continuation"])
            for row in rows
        ]
    if len(binary_rubric_results) != len(rows):
        raise ValueError(
            "binary_rubric_results must match rows length"
        )

    calibration = evaluate_calibration(
        rows,
        results,
        binary_rubric_results=binary_rubric_results,
        pass_threshold=pass_threshold,
        labels_path=labels_path,
    )

    judge_scores: list[float] = []
    binary_scores: list[float] = []
    binary_passed: list[bool] = []
    phase8_scores: list[float] = []
    phase8_passed: list[bool] = []
    for row, result, rubric_result in zip(
        rows, results, binary_rubric_results
    ):
        if result.score is None:
            continue
        score = float(result.score)
        judge_scores.append(score)
        binary_scores.append(float(rubric_result.score))
        binary_passed.append(bool(rubric_result.passed))
        rubric_score = row.get("rubric_score")
        if rubric_score is None:
            rubric_score = rubric_result.score
        if rubric_score is not None:
            numeric = float(rubric_score)
            phase8_scores.append(numeric)
            phase8_passed.append(numeric >= pass_threshold)

    score_thresholded_binary = calibration_metrics(
        binary_scores, judge_scores, pass_threshold
    )
    score_thresholded_phase8 = calibration_metrics(
        phase8_scores, judge_scores, pass_threshold
    )
    ece_binary = judge_calibration_metrics(
        judge_scores, binary_passed, pass_threshold
    )
    ece_phase8 = judge_calibration_metrics(
        judge_scores, phase8_passed, pass_threshold
    )

    passed_values = [
        bool(result.passed)
        for result in results
        if result.passed is not None
    ]
    error_results = [
        result for result in results if result.backend == "error"
    ]
    if parse_errors is None:
        parse_errors = len(error_results)
    if latency is None:
        latency = {
            "available": False,
            "n_calls": 0,
            "mean_s": None,
            "median_s": None,
            "p95_s": None,
            "max_s": None,
            "total_s": 0.0,
        }
    return {
        "n": len(rows),
        "n_scored": len(judge_scores),
        "judge_errors": len(error_results),
        "parse_errors": int(parse_errors),
        "request_errors": int(request_errors),
        "mean_score": _mean_or_none(judge_scores),
        "pass_rate": _rate_or_none(passed_values),
        "latency": latency,
        "cache_hits": cache_hits,
        "vs_binary_rubric": calibration["vs_binary_rubric"],
        "vs_binary_rubric_score_thresholded": score_thresholded_binary,
        "vs_phase8_rubric": calibration["vs_phase8_rubric"],
        "vs_phase8_rubric_score_thresholded": score_thresholded_phase8,
        "ece_brier": {
            "vs_binary_rubric": ece_binary,
            "vs_phase8_rubric": ece_phase8,
        },
        "human_labels": calibration["human_labels"],
    }


def _binomial_two_sided(wins: int, losses: int) -> float | None:
    """Two-sided exact binomial p-value under p=0.5 (ties excluded)."""
    n = int(wins) + int(losses)
    if n == 0:
        return None
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def _judge_summary_block(metrics: dict) -> dict:
    vs_binary = metrics["vs_binary_rubric"]
    vs_phase8 = metrics["vs_phase8_rubric"]
    ece = metrics["ece_brier"]
    latency = metrics.get("latency") or {}
    return {
        "n_scored": metrics["n_scored"],
        "mean_score": metrics["mean_score"],
        "pass_rate": metrics["pass_rate"],
        "binary_kappa_vs_binary_rubric": vs_binary["binary"]["kappa"],
        "binary_precision_vs_binary_rubric": vs_binary["binary"][
            "precision"
        ],
        "binary_recall_vs_binary_rubric": vs_binary["binary"]["recall"],
        "binary_f1_vs_binary_rubric": vs_binary["binary"]["f1"],
        "qwk_vs_binary_rubric": vs_binary["quadratic_weighted_kappa"],
        "binary_kappa_vs_phase8_rubric": vs_phase8["binary"]["kappa"],
        "binary_precision_vs_phase8_rubric": vs_phase8["binary"][
            "precision"
        ],
        "binary_recall_vs_phase8_rubric": vs_phase8["binary"]["recall"],
        "binary_f1_vs_phase8_rubric": vs_phase8["binary"]["f1"],
        "qwk_vs_phase8_rubric": vs_phase8["quadratic_weighted_kappa"],
        "pearson_r_vs_phase8_rubric": vs_phase8["likert"]["pearson_r"],
        "spearman_rho_vs_phase8_rubric": vs_phase8["likert"][
            "spearman_rho"
        ],
        "mad_vs_phase8_rubric": vs_phase8["likert"]["mean_abs_diff"],
        "within_one_rate_vs_phase8_rubric": vs_phase8["likert"][
            "within_one_rate"
        ],
        "ece_vs_binary_rubric": ece["vs_binary_rubric"]["ece"],
        "brier_vs_binary_rubric": ece["vs_binary_rubric"]["brier"],
        "ece_vs_phase8_rubric": ece["vs_phase8_rubric"]["ece"],
        "brier_vs_phase8_rubric": ece["vs_phase8_rubric"]["brier"],
        "parse_errors": metrics["parse_errors"],
        "request_errors": metrics["request_errors"],
        "judge_errors": metrics["judge_errors"],
        "latency_mean_s": latency.get("mean_s"),
        "latency_median_s": latency.get("median_s"),
        "latency_p95_s": latency.get("p95_s"),
    }


def _format_optional(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def _format_rate(value) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def _load_phase10_rows(
    phase10_results_path: str | Path,
) -> tuple[list[dict], list[JudgeV2Result], list[JudgeV2Result], dict]:
    payload = json.loads(
        Path(phase10_results_path).read_text(encoding="utf-8")
    )
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(
            f"no samples found in {phase10_results_path}"
        )
    rows: list[dict] = []
    local_results: list[JudgeV2Result] = []
    binary_results: list[JudgeV2Result] = []
    for sample in samples:
        rows.append(
            {
                "id": str(sample.get("id", "")),
                "prompt": str(sample.get("prompt", "")),
                "continuation": str(sample.get("continuation", "")),
                "rubric_score": sample.get("rubric_score"),
                "llm_score": sample.get("phase8_llm_score"),
                "human_score": sample.get("human_score"),
                "human_notes": str(sample.get("human_notes") or ""),
            }
        )
        local_score = sample.get("local_score")
        local_passed = sample.get("local_passed")
        local_error = local_score is None
        local_results.append(
            JudgeV2Result(
                score=None if local_score is None else float(local_score),
                passed=(
                    None if local_passed is None else bool(local_passed)
                ),
                dimensions={
                    str(name): float(value)
                    for name, value in (
                        sample.get("local_dimensions") or {}
                    ).items()
                },
                criteria={},
                reasoning=str(sample.get("local_reasoning") or ""),
                raw="",
                backend="error" if local_error else "local_llm_cot",
            )
        )
        binary_results.append(
            JudgeV2Result(
                score=(
                    None
                    if sample.get("binary_rubric_score") is None
                    else float(sample["binary_rubric_score"])
                ),
                passed=(
                    None
                    if sample.get("binary_rubric_passed") is None
                    else bool(sample["binary_rubric_passed"])
                ),
                dimensions={},
                criteria={
                    str(name): bool(value)
                    for name, value in (
                        sample.get("binary_rubric_criteria") or {}
                    ).items()
                },
                reasoning=str(
                    sample.get("binary_rubric_reasoning") or ""
                ),
                raw="",
                backend="binary_rubric",
            )
        )
    return rows, local_results, binary_results, payload


def run_ollama_pairwise_evaluation(
    pairwise_judge: OllamaPairwiseJudge,
    phase10_pairwise_path: str | Path = DEFAULT_PAIRWISE_RESULTS,
    *,
    n_resamples: int = 500,
    seed: int = 1337,
) -> dict:
    """Re-run the Phase 10 pairwise candidates with an Ollama judge."""
    payload = json.loads(
        Path(phase10_pairwise_path).read_text(encoding="utf-8")
    )
    config = payload.get("config") or {}
    prompts = [str(prompt) for prompt in config.get("prompts") or []]
    systems = [str(system) for system in config.get("systems") or []]
    systems_payload = payload.get("systems") or {}
    if not prompts or len(systems) < 2:
        raise ValueError(
            f"invalid pairwise results in {phase10_pairwise_path}"
        )
    system_answers: dict[str, dict[str, str]] = {}
    for system in systems:
        answers = (systems_payload.get(system) or {}).get("answers") or {}
        system_answers[system] = {
            str(prompt): str(answers.get(prompt, ""))
            for prompt in prompts
        }

    triples: list[tuple[str, str, str]] = []
    meta: list[tuple[str, str, str]] = []
    for prompt in prompts:
        for index, system_a in enumerate(systems):
            for system_b in systems[index + 1 :]:
                triples.append(
                    (
                        prompt,
                        system_answers[system_a][prompt],
                        system_answers[system_b][prompt],
                    )
                )
                meta.append((prompt, system_a, system_b))
    swaps = compare_many_with_swap(pairwise_judge, triples)
    outcomes: list[dict] = []
    samples: list[dict] = []
    for (prompt, system_a, system_b), swap in zip(meta, swaps):
        resolved = swap["resolved_winner"]
        if resolved == "A":
            winner = "a"
        elif resolved == "B":
            winner = "b"
        else:
            winner = "tie"
        outcomes.append(
            {
                "prompt": prompt,
                "system_a": system_a,
                "system_b": system_b,
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": resolved,
                "winner": winner,
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )
        samples.append(
            {
                "prompt": prompt,
                "system_a": system_a,
                "system_b": system_b,
                "answer_a": system_answers[system_a][prompt],
                "answer_b": system_answers[system_b][prompt],
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": resolved,
                "first_reasoning": swap["first"]["reasoning"],
                "second_reasoning": swap["second"]["reasoning"],
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )

    swap_summary = position_swap_consistency(swaps)
    parse_errors = sum(
        1
        for swap in swaps
        if swap.get("first_error") or swap.get("second_error")
    )
    swap_summary["parse_errors"] = int(parse_errors)
    bt = bradley_terry_mle(outcomes, systems=systems)
    bt_bootstrap = bootstrap_ratings(
        outcomes,
        systems=systems,
        method="bt",
        n_resamples=n_resamples,
        seed=seed,
    )
    elo = elo_ratings(outcomes, systems=systems)
    elo_bootstrap = bootstrap_ratings(
        outcomes,
        systems=systems,
        method="elo",
        n_resamples=n_resamples,
        seed=seed,
    )
    bt_ranking = rank_systems(bt["ratings"])
    elo_ranking = rank_systems(elo["ratings"])

    phase10_bt = (payload.get("bradley_terry") or {}).get("ratings") or {}
    phase10_elo = (payload.get("elo") or {}).get("ratings") or {}
    phase10_ranking = (
        (payload.get("bradley_terry") or {}).get("ranking") or []
    )
    phase10_top = (
        phase10_ranking[0]["system"] if phase10_ranking else None
    )
    phase11_top = bt_ranking[0]["system"] if bt_ranking else None
    phase10_swap = payload.get("position_swap") or {}
    bt_spearman = None
    elo_spearman = None
    if all(system in phase10_bt for system in systems):
        bt_spearman = agreement_metrics(
            [float(phase10_bt[system]) for system in systems],
            [float(bt["ratings"][system]) for system in systems],
        )["spearman_rho"]
    if all(system in phase10_elo for system in systems):
        elo_spearman = agreement_metrics(
            [float(phase10_elo[system]) for system in systems],
            [float(elo["ratings"][system]) for system in systems],
        )["spearman_rho"]

    return {
        "judge_model": pairwise_judge.model,
        "judge_backend": pairwise_judge.backend,
        "n_prompts": len(prompts),
        "n_systems": len(systems),
        "n_pairings": len(outcomes),
        "n_judge_calls": 2 * len(outcomes),
        "position_swap": swap_summary,
        "parse_errors": int(parse_errors),
        "request_errors": int(pairwise_judge.request_errors),
        "latency": pairwise_judge.latency_summary(),
        "bradley_terry": {
            **bt,
            "ranking": bt_ranking,
            "bootstrap": bt_bootstrap,
        },
        "elo": {
            **elo,
            "ranking": elo_ranking,
            "bootstrap": elo_bootstrap,
        },
        "outcomes": outcomes,
        "samples": samples,
        "comparison_to_phase10_0.5b": {
            "phase10_bt_top_system": phase10_top,
            "phase11_bt_top_system": phase11_top,
            "top_system_agreement": (
                None
                if phase10_top is None or phase11_top is None
                else bool(phase10_top == phase11_top)
            ),
            "phase10_elo_top_system": (
                (payload.get("elo") or {}).get("ranking", [{}])[0].get(
                    "system"
                )
                if (payload.get("elo") or {}).get("ranking")
                else None
            ),
            "phase11_elo_top_system": (
                elo_ranking[0]["system"] if elo_ranking else None
            ),
            "bt_rating_spearman": bt_spearman,
            "elo_rating_spearman": elo_spearman,
            "phase10_swap_consistency": phase10_swap.get(
                "consistency_rate"
            ),
            "phase11_swap_consistency": swap_summary[
                "consistency_rate"
            ],
            "swap_consistency_delta": (
                None
                if phase10_swap.get("consistency_rate") is None
                else float(
                    swap_summary["consistency_rate"]
                    - float(phase10_swap["consistency_rate"])
                )
            ),
            "phase10_parse_errors": phase10_swap.get("parse_errors"),
            "phase11_parse_errors": int(parse_errors),
            "phase10_bt_ratings": phase10_bt,
            "phase10_elo_ratings": phase10_elo,
        },
    }


def run_phase11_evaluation(
    phase10_results_path: str | Path = DEFAULT_PHASE10_RESULTS,
    pairwise_results_path: str | Path = DEFAULT_PAIRWISE_RESULTS,
    results_path: str | Path | None = DEFAULT_RESULTS,
    *,
    models: tuple[str, ...] | list[str] = DEFAULT_MODELS,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 180.0,
    max_retries: int = 2,
    retry_backoff: float = 2.0,
    cache_path: str | Path | None = None,
    num_position_pairs: int = 16,
    num_verbosity_pairs: int = 8,
    num_self_preference_pairs: int = 6,
    n_resamples: int = 500,
    seed: int = 1337,
    run_bias_tests: bool = True,
    run_pairwise: bool = True,
    include_likert_bias: bool = True,
    client: OllamaClient | None = None,
    num_predict: int = 140,
    pairwise_num_predict: int = 80,
    num_ctx: int = 1024,
    generation_max_new_tokens: int = 40,
    generation_temperature: float = 0.8,
) -> dict:
    """Run the Phase 11 judge-alignment evaluation and write results JSON."""
    if num_position_pairs < 0:
        raise ValueError(
            f"num_position_pairs must be >= 0, got {num_position_pairs}"
        )
    if num_verbosity_pairs < 0:
        raise ValueError(
            f"num_verbosity_pairs must be >= 0, got {num_verbosity_pairs}"
        )
    if num_self_preference_pairs < 0:
        raise ValueError(
            "num_self_preference_pairs must be >= 0, got "
            f"{num_self_preference_pairs}"
        )
    model_list = [str(model) for model in models]
    if not model_list:
        raise ValueError("models must not be empty")

    rows, local_results, binary_results, phase10_payload = (
        _load_phase10_rows(phase10_results_path)
    )
    prompts = list(
        dict.fromkeys(str(row["prompt"]) for row in rows)
    )
    labels_path = (phase10_payload.get("config") or {}).get(
        "labels_path", DEFAULT_LABELS
    )
    shared_client = client or OllamaClient(
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    effective_timeout = float(
        getattr(shared_client, "timeout", timeout)
    )
    effective_max_retries = int(
        getattr(shared_client, "max_retries", max_retries)
    )

    judges: dict[str, dict] = {}
    judge_results: dict[str, list[JudgeV2Result]] = {}
    judge_call_latencies: dict[str, list[float]] = {}
    generated_answers: dict[str, dict[str, str]] = {}
    generation_errors: dict[str, int] = {}

    local_metrics = evaluate_judge_scores(
        rows,
        local_results,
        binary_rubric_results=binary_results,
        pass_threshold=PASS_THRESHOLD,
        labels_path=labels_path,
        latency={
            "available": False,
            "n_calls": 0,
            "mean_s": None,
            "median_s": None,
            "p95_s": None,
            "max_s": None,
            "total_s": 0.0,
            "note": (
                "per-call latency not recorded in "
                "phase10_judge_results.json"
            ),
        },
        parse_errors=sum(
            1 for result in local_results if result.score is None
        ),
        request_errors=0,
        cache_hits=None,
    )
    judge_results["qwen2.5-0.5b"] = local_results
    judges["qwen2.5-0.5b"] = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "backend": "local_llm_cot",
        "available": True,
        "error": None,
        "source": str(phase10_results_path),
        "metrics": local_metrics,
    }

    self_prompts = (
        prompts[:num_self_preference_pairs]
        if run_bias_tests and num_self_preference_pairs > 0
        else []
    )

    for model in model_list:
        judge = OllamaJudge(
            model=model,
            client=shared_client,
            cache_path=cache_path,
            num_predict=num_predict,
            num_ctx=num_ctx,
            seed=seed,
        )
        pairs = [
            (row["prompt"], row["continuation"]) for row in rows
        ]
        all_cached = all(
            judge._cached_result(judge._cache_key(prompt, response))
            is not None
            for prompt, response in pairs
        )
        if not all_cached:
            if not judge.available():
                judges[model] = {
                    "model_id": model,
                    "backend": judge.backend,
                    "available": False,
                    "error": (
                        judge.last_error or "Ollama judge unavailable"
                    ),
                    "metrics": None,
                }
                continue
            try:
                loaded = set(judge.client.loaded_models())
            except OllamaError:
                loaded = set()
            for other in model_list:
                if other == model:
                    continue
                if other in loaded or f"{other}:latest" in loaded:
                    judge.client.unload(other)
            preflight_error = None
            try:
                judge.client.chat(
                    model,
                    [{"role": "user", "content": "Reply OK."}],
                    format=None,
                    think=False,
                    temperature=0.0,
                    num_predict=4,
                    seed=seed,
                    num_ctx=num_ctx,
                    timeout=min(float(timeout), 180.0),
                )
                vram = judge.client.model_vram_bytes(model)
                if vram is not None and vram <= 0:
                    preflight_error = (
                        f"model {model} loaded on CPU (size_vram=0); "
                        "GPU unavailable"
                    )
            except Exception as exc:
                preflight_error = (
                    f"preflight failed for {model}: "
                    f"{type(exc).__name__}: {exc}"
                )
            if preflight_error is not None:
                judges[model] = {
                    "model_id": model,
                    "backend": judge.backend,
                    "available": False,
                    "error": preflight_error,
                    "metrics": None,
                }
                continue
        results = judge.score_batch(pairs)
        judge_results[model] = results
        judge_call_latencies[model] = list(
            judge.call_latencies[-len(results) :]
        )
        scored_count = sum(
            1 for result in results if result.score is not None
        )
        available = scored_count > 0
        error = None
        if not available:
            error = (
                judge.last_error
                or next(
                    (
                        result.reasoning
                        for result in results
                        if result.backend == "error"
                    ),
                    "all Ollama judge calls failed",
                )
            )
        metrics = evaluate_judge_scores(
            rows,
            results,
            binary_rubric_results=binary_results,
            pass_threshold=PASS_THRESHOLD,
            labels_path=labels_path,
            latency=judge.latency_summary(),
            parse_errors=judge.parse_errors,
            request_errors=judge.request_errors,
            cache_hits=judge.cache_hits,
        )
        judges[model] = {
            "model_id": model,
            "backend": judge.backend,
            "available": bool(available),
            "error": error,
            "metrics": metrics,
            "repair_calls": int(judge.repair_calls),
            "cache_hits": int(judge.cache_hits),
        }

        if self_prompts:
            answers: dict[str, str] = {}
            errors = 0
            for prompt in self_prompts:
                try:
                    answers[prompt] = generate_ollama_continuation(
                        judge.client,
                        model,
                        prompt,
                        max_new_tokens=generation_max_new_tokens,
                        temperature=generation_temperature,
                        seed=seed,
                    )
                except Exception as exc:
                    errors += 1
                    answers[prompt] = ""
                    judge.last_error = f"{type(exc).__name__}: {exc}"
            generated_answers[model] = answers
            generation_errors[model] = errors

    available_models = [
        model
        for model in model_list
        if judges.get(model, {}).get("available")
    ]
    strong_model = None
    if "qwen3:4b" in available_models:
        strong_model = "qwen3:4b"
    elif available_models:
        strong_model = available_models[-1]

    bias_tests: dict = {}
    pairwise_payload: dict = {}
    if strong_model is None:
        blocker = (
            "no Ollama model available: "
            + "; ".join(
                f"{model}: "
                f"{(judges.get(model) or {}).get('error') or 'unavailable'}"
                for model in model_list
            )
        )
        bias_tests = {"blocked": True, "blocker": blocker}
        pairwise_payload = {"blocked": True, "blocker": blocker}
    else:
        pairwise_judge = OllamaPairwiseJudge(
            model=strong_model,
            client=shared_client,
            cache_path=cache_path,
            num_predict=pairwise_num_predict,
            num_ctx=num_ctx,
            seed=seed,
        )
        strong_likert = OllamaJudge(
            model=strong_model,
            client=shared_client,
            cache_path=cache_path,
            num_predict=num_predict,
            num_ctx=num_ctx,
            seed=seed,
        )
        if run_bias_tests:
            position_pairs: list[dict] = []
            by_prompt: dict[str, list[dict]] = {}
            for row in rows:
                by_prompt.setdefault(str(row["prompt"]), []).append(row)
            if num_position_pairs > 0:
                for prompt, prompt_rows in by_prompt.items():
                    if len(prompt_rows) < 2:
                        continue
                    position_pairs.append(
                        {
                            "pair_id": f"pos_{len(position_pairs) + 1:03d}",
                            "prompt": prompt,
                            "answer_a": prompt_rows[0]["continuation"],
                            "answer_b": prompt_rows[1]["continuation"],
                        }
                    )
                    if len(position_pairs) >= num_position_pairs:
                        break
            if position_pairs:
                bias_tests["position_swap"] = run_position_swap_test(
                    pairwise_judge, position_pairs
                )
            else:
                bias_tests["position_swap"] = {
                    "skipped": "no prompt has at least two generations"
                }

            verbosity_pairs = VERBOSITY_PAIRS[:num_verbosity_pairs]
            if verbosity_pairs:
                bias_tests["verbosity"] = run_verbosity_bias_test(
                    pairwise_judge,
                    pairs=verbosity_pairs,
                    likert_judge=(
                        strong_likert if include_likert_bias else None
                    ),
                )
            else:
                bias_tests["verbosity"] = {
                    "skipped": "num_verbosity_pairs is 0"
                }

            other_model = next(
                (
                    model
                    for model in available_models
                    if model != strong_model
                ),
                None,
            )
            if not self_prompts:
                bias_tests["self_preference"] = {
                    "skipped": "num_self_preference_pairs is 0"
                }
            elif other_model is None:
                bias_tests["self_preference"] = {
                    "skipped": "no second Ollama model available"
                }
            else:
                own_answers = generated_answers.get(strong_model, {})
                other_answers = generated_answers.get(other_model, {})
                if not own_answers or not other_answers:
                    bias_tests["self_preference"] = {
                        "skipped": "self-preference generations missing"
                    }
                else:
                    self_pref = run_self_preference_test(
                        pairwise_judge,
                        strong_likert if include_likert_bias else None,
                        self_prompts,
                        other_answers,
                        own_answers,
                    )
                    self_pref["own_model"] = strong_model
                    self_pref["other_model"] = other_model
                    self_pref["other_wins"] = self_pref["tiny_wins"]
                    self_pref["other_win_rate"] = self_pref[
                        "tiny_win_rate"
                    ]
                    self_pref["binomial_p_value"] = _binomial_two_sided(
                        self_pref["own_wins"], self_pref["tiny_wins"]
                    )
                    self_pref["generation_errors"] = {
                        strong_model: generation_errors.get(
                            strong_model, 0
                        ),
                        other_model: generation_errors.get(
                            other_model, 0
                        ),
                    }
                    self_pref["note"] = (
                        "own_wins counts pairs where the strong judge "
                        "preferred its own model's generated continuation "
                        "over the other model's continuation on the same "
                        "prompt; genuine quality differences are confounded "
                        "with self-preference"
                    )
                    bias_tests["self_preference"] = self_pref
        else:
            bias_tests = {"skipped": "bias tests disabled"}

        if run_pairwise:
            try:
                pairwise_payload = run_ollama_pairwise_evaluation(
                    pairwise_judge,
                    pairwise_results_path,
                    n_resamples=n_resamples,
                    seed=seed,
                )
            except Exception as exc:
                pairwise_payload = {
                    "blocked": True,
                    "blocker": f"{type(exc).__name__}: {exc}",
                }
        else:
            pairwise_payload = {"skipped": "pairwise re-run disabled"}

    samples: list[dict] = []
    for index, row in enumerate(rows):
        judge_samples: dict[str, dict] = {}
        local_result = local_results[index]
        judge_samples["qwen2.5-0.5b"] = {
            "score": local_result.score,
            "passed": local_result.passed,
            "dimensions": local_result.dimensions,
            "criteria": local_result.criteria,
            "reasoning": local_result.reasoning,
            "error": (
                local_result.reasoning
                if local_result.backend == "error"
                else None
            ),
            "latency_s": None,
            "cached": None,
        }
        for model in model_list:
            results = judge_results.get(model)
            if not results:
                judge_samples[model] = {
                    "score": None,
                    "passed": None,
                    "dimensions": {},
                    "criteria": {},
                    "reasoning": "model unavailable",
                    "error": (
                        (judges.get(model) or {}).get("error")
                        or "model unavailable"
                    ),
                    "latency_s": None,
                    "cached": None,
                }
                continue
            result = results[index]
            latencies = judge_call_latencies.get(model) or []
            latency_s = (
                float(latencies[index])
                if index < len(latencies)
                else None
            )
            judge_samples[model] = {
                "score": result.score,
                "passed": result.passed,
                "dimensions": result.dimensions,
                "criteria": result.criteria,
                "reasoning": result.reasoning,
                "error": (
                    result.reasoning
                    if result.backend == "error"
                    else None
                ),
                "latency_s": latency_s,
                "cached": bool(result.cached),
            }
        samples.append(
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "continuation": row["continuation"],
                "rubric_score": row.get("rubric_score"),
                "phase8_llm_score": row.get("llm_score"),
                "binary_rubric_passed": binary_results[index].passed,
                "binary_rubric_score": binary_results[index].score,
                "binary_rubric_criteria": binary_results[index].criteria,
                "human_score": row.get("human_score"),
                "judges": judge_samples,
            }
        )

    judge_summaries = {
        name: _judge_summary_block(block["metrics"])
        if block.get("metrics") is not None
        else {
            "available": False,
            "error": block.get("error"),
        }
        for name, block in judges.items()
    }
    for name, block in judges.items():
        if block.get("metrics") is not None:
            judge_summaries[name]["available"] = bool(
                block.get("available")
            )
            judge_summaries[name]["error"] = block.get("error")
            judge_summaries[name]["repair_calls"] = block.get(
                "repair_calls"
            )
            judge_summaries[name]["cache_hits"] = block.get(
                "cache_hits"
            )

    position_swap = bias_tests.get("position_swap") or {}
    verbosity = bias_tests.get("verbosity") or {}
    self_preference = bias_tests.get("self_preference") or {}
    if self_preference.get("details"):
        own_texts = [
            str(item.get("own_continuation", ""))
            for item in self_preference["details"]
        ]
        meta_count = sum(
            1
            for text in own_texts
            if text.lstrip().lower().startswith(
                (
                    "okay, the user",
                    "hmm, the user",
                    "the user wants",
                    "sure, the user",
                )
            )
        )
        if meta_count:
            warning = (
                f"{meta_count}/{len(own_texts)} of "
                f"{self_preference.get('own_model')}'s generated "
                "self-preference continuations look like meta-commentary "
                "rather than story text; the self-preference rate is "
                "confounded by generation quality/formatting."
            )
            self_preference["generation_quality_warning"] = warning
            bias_tests["self_preference"] = self_preference
    pairwise_summary = {}
    if (
        pairwise_payload
        and not pairwise_payload.get("blocked")
        and "position_swap" in pairwise_payload
    ):
        pairwise_summary = {
            "judge_model": pairwise_payload.get("judge_model"),
            "bt_top_system": (
                pairwise_payload["bradley_terry"]["ranking"][0]["system"]
                if pairwise_payload.get("bradley_terry", {}).get("ranking")
                else None
            ),
            "elo_top_system": (
                pairwise_payload["elo"]["ranking"][0]["system"]
                if pairwise_payload.get("elo", {}).get("ranking")
                else None
            ),
            "position_swap_consistency": pairwise_payload[
                "position_swap"
            ]["consistency_rate"],
            "parse_errors": pairwise_payload.get("parse_errors"),
            "phase10_0.5b_bt_top_system": pairwise_payload[
                "comparison_to_phase10_0.5b"
            ]["phase10_bt_top_system"],
            "top_system_agreement": pairwise_payload[
                "comparison_to_phase10_0.5b"
            ]["top_system_agreement"],
            "bt_rating_spearman": pairwise_payload[
                "comparison_to_phase10_0.5b"
            ]["bt_rating_spearman"],
        }
    elif pairwise_payload:
        pairwise_summary = pairwise_payload

    human_labeled = sum(
        1 for row in rows if row.get("human_score") is not None
    )
    human_pending = len(rows) - human_labeled
    blocked = strong_model is None
    blocker = None
    if blocked:
        blocker = (
            "no Ollama model available: "
            + "; ".join(
                f"{model}: "
                f"{(judges.get(model) or {}).get('error') or 'unavailable'}"
                for model in model_list
            )
        )

    summary = {
        "n_generations": len(rows),
        "n_prompts": len(prompts),
        "pass_threshold": float(PASS_THRESHOLD),
        "judges": judge_summaries,
        "bias_tests": {
            "judge_model": strong_model,
            "position_swap_consistency": position_swap.get(
                "consistency_rate"
            ),
            "verbosity_bias_rate": verbosity.get("bias_rate"),
            "self_preference_rate": self_preference.get(
                "self_preference_rate"
            ),
            "self_preference_own_model": self_preference.get(
                "own_model"
            ),
            "self_preference_other_model": self_preference.get(
                "other_model"
            ),
        },
        "pairwise": pairwise_summary,
        "human_labels_status": (
            "pending" if human_pending else "labeled"
        ),
        "human_labels_labeled": int(human_labeled),
        "human_labels_pending": int(human_pending),
        "blocked": bool(blocked),
        "blocker": blocker,
    }

    local_summary = judge_summaries["qwen2.5-0.5b"]
    q17_summary = judge_summaries.get("qwen3:1.7b") or {}
    q4_summary = judge_summaries.get("qwen3:4b") or {}
    self_pref_text = _format_rate(
        self_preference.get("self_preference_rate")
    )
    if self_preference.get("generation_quality_warning"):
        self_pref_text += " (confounded by generation artifact)"
    verdict = (
        "Phase 11 judge alignment: "
        f"0.5B mean {_format_optional(local_summary.get('mean_score'))}/5 "
        f"(pass {_format_rate(local_summary.get('pass_rate'))}), "
        f"qwen3:1.7b mean "
        f"{_format_optional(q17_summary.get('mean_score'))}/5 "
        f"(pass {_format_rate(q17_summary.get('pass_rate'))}), "
        f"qwen3:4b mean "
        f"{_format_optional(q4_summary.get('mean_score'))}/5 "
        f"(pass {_format_rate(q4_summary.get('pass_rate'))}); "
        "vs phase-8 rubric QWK 0.5B "
        f"{_format_optional(local_summary.get('qwk_vs_phase8_rubric'))}, "
        f"1.7B {_format_optional(q17_summary.get('qwk_vs_phase8_rubric'))}, "
        f"4B {_format_optional(q4_summary.get('qwk_vs_phase8_rubric'))} "
        "(Pearson 0.5B "
        f"{_format_optional(local_summary.get('pearson_r_vs_phase8_rubric'))}, "
        f"1.7B {_format_optional(q17_summary.get('pearson_r_vs_phase8_rubric'))}, "
        f"4B {_format_optional(q4_summary.get('pearson_r_vs_phase8_rubric'))}); "
        f"qwen3:4b position-swap "
        f"{_format_rate(position_swap.get('consistency_rate'))}, "
        f"verbosity bias {_format_rate(verbosity.get('bias_rate'))}, "
        f"self-preference {self_pref_text}; "
        f"pairwise qwen3:4b ranks "
        f"{pairwise_summary.get('bt_top_system') or 'n/a'} first "
        f"(swap {_format_rate(pairwise_summary.get('position_swap_consistency'))}, "
        f"{pairwise_summary.get('parse_errors', 'n/a')} parse errors) vs "
        f"0.5B {pairwise_summary.get('phase10_0.5b_bt_top_system') or 'n/a'}; "
        f"human labels {human_labeled}/{len(rows)} labeled "
        f"({human_pending} pending)"
    )

    caveats = [
        (
            "Human labels are 0/48 pending; all agreement metrics are "
            "against deterministic rubrics or model labels (silver "
            "standard), not human judgments."
        ),
        (
            "qwen3:1.7b and qwen3:4b are small local models, not frontier "
            "judges; their labels are silver-standard only."
        ),
        (
            "Ollama runs on a shared 4 GB GPU; latency and availability "
            "vary with contention, and model switches unload other models."
        ),
        (
            "The pairwise suite is small (4 prompts, 24 pairings); "
            "bootstrap confidence intervals are wide."
        ),
        (
            "The self-preference test compares qwen3:4b's own generations "
            "against qwen3:1.7b's generations on the same prompts; genuine "
            "quality differences are confounded with self-preference."
        ),
        (
            "The 0.5B local judge had 1 parse error (gen_042); its metrics "
            "use the 47 scored generations."
        ),
        (
            "ECE/Brier use score-derived confidence (score - 1) / 4 "
            "against rubric pass labels."
        ),
        (
            "Position-swap consistency counts a tie as consistent only "
            "when both orders call a tie; inconsistent verdicts are mapped "
            "to ties for Bradley-Terry/Elo."
        ),
        (
            "The phase-8 rubric pass rate is 100% (all rubric scores >= "
            "3.0), so binary kappa vs phase-8 rubric is degenerate (0.0); "
            "QWK and correlation metrics are more informative."
        ),
    ]
    if not include_likert_bias:
        caveats.append(
            "Likert scoring for verbosity and self-preference bias tests "
            "was skipped to bound runtime; pairwise bias rates are "
            "reported."
        )
    if self_preference.get("generation_quality_warning"):
        caveats.append(self_preference["generation_quality_warning"])
    if (
        pairwise_payload
        and not pairwise_payload.get("blocked")
        and "bradley_terry" in pairwise_payload
    ):
        ranking = (
            pairwise_payload["bradley_terry"].get("ranking") or []
        )
        bootstrap = (
            pairwise_payload["bradley_terry"].get("bootstrap") or {}
        )
        if len(ranking) >= 2:
            top_system = ranking[0]["system"]
            second_system = ranking[1]["system"]
            top_low = (bootstrap.get("ci_low") or {}).get(top_system)
            second_high = (bootstrap.get("ci_high") or {}).get(
                second_system
            )
            if (
                top_low is not None
                and second_high is not None
                and float(second_high) >= float(top_low)
            ):
                caveats.append(
                    "The top pairwise rank is not decisive: 95% bootstrap "
                    f"BT CIs overlap for {top_system} and {second_system}."
                )
    for model in model_list:
        block = judges.get(model) or {}
        if not block.get("available"):
            caveats.append(
                f"{model} unavailable: {block.get('error') or 'unknown error'}"
            )

    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "phase10_results_path": str(phase10_results_path),
            "pairwise_results_path": str(pairwise_results_path),
            "models": model_list,
            "base_url": base_url,
            "timeout": effective_timeout,
            "max_retries": effective_max_retries,
            "cache_path": (
                str(cache_path) if cache_path is not None else None
            ),
            "num_position_pairs": int(num_position_pairs),
            "num_verbosity_pairs": int(num_verbosity_pairs),
            "num_self_preference_pairs": int(num_self_preference_pairs),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "pass_threshold": float(PASS_THRESHOLD),
            "run_bias_tests": bool(run_bias_tests),
            "run_pairwise": bool(run_pairwise),
            "include_likert_bias": bool(include_likert_bias),
            "num_predict": int(num_predict),
            "pairwise_num_predict": int(pairwise_num_predict),
            "num_ctx": int(num_ctx),
            "generation_max_new_tokens": int(generation_max_new_tokens),
            "generation_temperature": float(generation_temperature),
        },
        "judges": judges,
        "bias_tests": bias_tests,
        "pairwise": pairwise_payload,
        "samples": samples,
        "caveats": caveats,
        "blocked": bool(blocked),
        "blocker": blocker,
    }
    if results_path is not None:
        output_path = Path(results_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 11 Ollama judge-alignment evaluation: score the "
            "48 Phase 10 generations with qwen3:1.7b and qwen3:4b, compute "
            "calibration, re-run bias tests, and re-run pairwise judging."
        )
    )
    parser.add_argument(
        "--phase10-results", default=DEFAULT_PHASE10_RESULTS
    )
    parser.add_argument(
        "--pairwise-results", default=DEFAULT_PAIRWISE_RESULTS
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--models", nargs="+", default=list(DEFAULT_MODELS)
    )
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--num-position-pairs", type=int, default=16)
    parser.add_argument("--num-verbosity-pairs", type=int, default=8)
    parser.add_argument("--num-self-preference-pairs", type=int, default=6)
    parser.add_argument("--n-resamples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-bias-tests", action="store_true")
    parser.add_argument("--no-pairwise", action="store_true")
    parser.add_argument("--no-likert-bias", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = run_phase11_evaluation(
            phase10_results_path=args.phase10_results,
            pairwise_results_path=args.pairwise_results,
            results_path=args.results,
            models=tuple(args.models),
            base_url=args.base_url,
            timeout=args.timeout,
            max_retries=args.max_retries,
            cache_path=args.cache,
            num_position_pairs=args.num_position_pairs,
            num_verbosity_pairs=args.num_verbosity_pairs,
            num_self_preference_pairs=args.num_self_preference_pairs,
            n_resamples=args.n_resamples,
            seed=args.seed,
            run_bias_tests=not args.no_bias_tests,
            run_pairwise=not args.no_pairwise,
            include_likert_bias=not args.no_likert_bias,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if payload.get("blocked"):
        print(f"Blocked: {payload.get('blocker')}")
        print(f"Wrote {args.results}")
        return 0
    print(f"Verdict: {payload['verdict']}")
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
