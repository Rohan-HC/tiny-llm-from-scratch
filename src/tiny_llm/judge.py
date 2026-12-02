"""LLM-judge scorers for story continuations with a deterministic fallback.

Three backends share one interface
(``score(prompt, response) -> JudgeResult``):

- ``RubricJudge``: pure-Python, deterministic heuristics over four dimensions.
- ``AnthropicJudge``: Anthropic Messages API (``POST /v1/messages``).
- ``OpenAICompatibleJudge``: OpenAI-compatible chat completions API
  (``POST /chat/completions``).

``make_judge`` resolves a backend name (including ``"auto"`` from environment
variables) and ``judge_available`` reports configuration without any network
calls. HTTP judges retry transient failures (HTTP 429/5xx, timeouts, and
connection errors) with a small linear backoff and optionally cache verdicts
in a JSON file keyed by ``sha256(f"{model}|{prompt}|{response}")``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "JudgeResult",
    "RubricJudge",
    "JudgeError",
    "AnthropicJudge",
    "OpenAICompatibleJudge",
    "make_judge",
    "judge_available",
    "judge_responses",
]

DIMENSIONS = ("coherence", "grammar", "creativity", "completeness")

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_WEIRD_CHAR_RE = re.compile(r"[^A-Za-z0-9\s.,!?;:'\"()\-–—…“”‘’]")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
_VOWEL_RE = re.compile(r"[aeiouy]")
_MISSING_SPACE_RE = re.compile(r"[.,!?;:][A-Za-z]")
_PUNCTUATION_RE = re.compile(r"[.,!?;:]")

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "another",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "could",
        "does",
        "done",
        "each",
        "even",
        "ever",
        "every",
        "from",
        "have",
        "here",
        "hers",
        "herself",
        "himself",
        "into",
        "itself",
        "just",
        "like",
        "many",
        "more",
        "most",
        "much",
        "must",
        "once",
        "only",
        "onto",
        "other",
        "over",
        "same",
        "shall",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "upon",
        "very",
        "want",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
        "your",
    }
)

_DANGLING_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "from",
        "her",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "they",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
    }
)

_SYSTEM_PROMPT = (
    "You are a strict evaluator of short story continuations. "
    "Respond with a single JSON object and nothing else."
)


@dataclass
class JudgeResult:
    """One judge verdict for a prompt/response pair."""

    score: float
    dimensions: dict[str, float]
    rationale: str
    backend: str
    cached: bool = False

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with all verdict fields."""
        return {
            "score": self.score,
            "dimensions": dict(self.dimensions),
            "rationale": self.rationale,
            "backend": self.backend,
            "cached": self.cached,
        }


class JudgeError(RuntimeError):
    """Raised when a judge backend fails or returns an invalid verdict."""


def _clamp(value: float, low: float = 1.0, high: float = 5.0) -> float:
    return max(low, min(high, value))


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _WORD_RE.findall(text.lower())
        if len(word) >= 4 and word not in _STOPWORDS
    }


def _sentence_lengths(text: str) -> list[int]:
    lengths: list[int] = []
    for chunk in re.split(r"[.!?]+", text):
        words = _WORD_RE.findall(chunk)
        if words:
            lengths.append(len(words))
    return lengths


def _ends_with_sentence_punctuation(text: str) -> bool:
    stripped = text.rstrip()
    while stripped and stripped[-1] in "\"'”’)]":
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in ".!?"


def _last_word(text: str) -> str:
    words = _WORD_RE.findall(text)
    return words[-1].lower() if words else ""


def _most_repeated_ngram(
    lower_words: list[str], n: int
) -> tuple[str, int]:
    if len(lower_words) < n:
        return "", 0
    counts: dict[tuple[str, ...], int] = {}
    for index in range(len(lower_words) - n + 1):
        gram = tuple(lower_words[index : index + n])
        counts[gram] = counts.get(gram, 0) + 1
    best: tuple[str, ...] = ()
    best_count = 0
    for gram, count in counts.items():
        if count > best_count:
            best = gram
            best_count = count
    return " ".join(best), best_count


def _repeated_phrase(lower_words: list[str]) -> tuple[str, int]:
    trigram, tri_count = _most_repeated_ngram(lower_words, 3)
    bigram, bi_count = _most_repeated_ngram(lower_words, 2)
    if tri_count >= 3 and tri_count >= bi_count:
        return trigram, tri_count
    if bi_count >= 3:
        return bigram, bi_count
    return "", 0


def _coherence_score(
    prompt_keywords: set[str],
    response_keywords: set[str],
    response: str,
    word_count: int,
    sentence_lengths: list[int],
    min_words: int,
) -> tuple[float, set[str]]:
    shared = prompt_keywords & response_keywords
    if prompt_keywords:
        overlap_points = min(2.0, float(len(shared)))
    else:
        overlap_points = 1.0
    if not sentence_lengths:
        structure_points = 0.0
    else:
        average_length = sum(sentence_lengths) / len(sentence_lengths)
        ends_punct = _ends_with_sentence_punctuation(response)
        if ends_punct and 2 <= average_length <= 40:
            structure_points = 1.0
        elif ends_punct:
            structure_points = 0.5
        else:
            structure_points = 0.0
    length_points = min(1.0, word_count / max(1, min_words))
    score = 1.0 + overlap_points + structure_points + length_points
    return _clamp(score), shared


def _grammar_score(
    response: str, words: list[str], lower_words: list[str]
) -> float:
    if not words:
        return 1.0
    stripped = response.strip()
    score = 5.0
    if stripped[0].isalpha() and stripped[0].islower():
        score -= 0.5
    weird_chars = _WEIRD_CHAR_RE.findall(stripped)
    score -= min(2.0, 0.5 * len(weird_chars))
    long_words = [word for word in words if len(word) > 20]
    score -= min(1.5, 0.5 * len(long_words))
    odd_words = [
        word
        for word in lower_words
        if len(word) >= 4 and not _VOWEL_RE.search(word)
    ]
    score -= min(1.0, 0.5 * len(odd_words))
    repeated_chars = [
        word for word in lower_words if _REPEATED_CHAR_RE.search(word)
    ]
    score -= min(1.0, 0.5 * len(repeated_chars))
    missing_spaces = _MISSING_SPACE_RE.findall(stripped)
    score -= min(0.5, 0.25 * len(missing_spaces))
    if len(words) >= 10 and not _PUNCTUATION_RE.search(stripped):
        score -= 1.0
    return _clamp(score)


def _creativity_score(
    lower_words: list[str], repeated_count: int
) -> float:
    if not lower_words:
        return 1.0
    distinct_ratio = len(set(lower_words)) / len(lower_words)
    score = 1.0 + 4.0 * max(0.0, min(1.0, (distinct_ratio - 0.3) / 0.5))
    if repeated_count >= 3:
        score -= min(2.0, 0.5 * (repeated_count - 2))
    if len(lower_words) < 4:
        score = min(score, 2.0)
    return _clamp(score)


def _completeness_score(
    response: str, word_count: int, min_words: int
) -> float:
    if word_count == 0:
        return 1.0
    ends_punct = _ends_with_sentence_punctuation(response)
    last_word = _last_word(response)
    score = 1.0
    if ends_punct:
        score += 1.5
    score += 1.5 * min(1.0, word_count / max(1, min_words))
    if ends_punct and last_word not in _DANGLING_WORDS:
        score += 1.0
    elif ends_punct:
        score += 0.5
    return _clamp(score)


def _build_rationale(
    prompt_keywords: set[str],
    shared: set[str],
    word_count: int,
    min_words: int,
    response: str,
    sentence_lengths: list[int],
    distinct_ratio: float,
    repeated_phrase: str,
    repeated_count: int,
    weird_chars: list[str],
    odd_words: list[str],
    long_words: list[str],
    starts_lowercase: bool,
) -> str:
    ends_punct = _ends_with_sentence_punctuation(response)
    last_word = _last_word(response)
    issues: list[str] = []
    strengths: list[str] = []
    if repeated_count >= 3 and repeated_phrase:
        issues.append(f"repeats '{repeated_phrase}' {repeated_count} times")
    if not ends_punct:
        issues.append("ends mid-sentence")
    elif last_word in _DANGLING_WORDS:
        issues.append(f"ends on dangling word '{last_word}'")
    if word_count < min_words:
        issues.append(f"short response ({word_count} words)")
    if prompt_keywords and not shared:
        issues.append("no keyword overlap with prompt")
    if weird_chars:
        issues.append("contains unusual characters")
    if odd_words:
        issues.append(f"odd word '{odd_words[0]}'")
    if long_words:
        issues.append("contains overly long word")
    if starts_lowercase:
        issues.append("starts lowercase")
    if distinct_ratio < 0.5 and word_count >= 4:
        issues.append("low vocabulary diversity")
    if not sentence_lengths:
        issues.append("no sentence structure")
    if issues:
        return "; ".join(issues[:3])
    if prompt_keywords and shared:
        strengths.append("relevant to the prompt")
    if ends_punct and last_word not in _DANGLING_WORDS:
        strengths.append("complete ending")
    if distinct_ratio >= 0.6:
        strengths.append("varied vocabulary")
    if sentence_lengths:
        average_length = sum(sentence_lengths) / len(sentence_lengths)
        if 2 <= average_length <= 40:
            strengths.append("well-formed sentences")
    if not strengths:
        strengths.append("acceptable continuation")
    return "; ".join(strengths[:3])


class RubricJudge:
    """Deterministic heuristic judge for short story continuations.

    Scores four dimensions from 1 to 5 using pure-Python text heuristics:

    - ``coherence``: prompt keyword overlap (content words of length >= 4,
      lowercased, excluding common stopwords), sentence structure, and length.
    - ``grammar``: capitalization, punctuation, unusual characters, and word
      sanity (overly long, vowelless, or repeated-character words).
    - ``creativity``: distinct-word ratio with a penalty for repeated
      2/3-grams.
    - ``completeness``: sentence-ending punctuation, minimum word count, and
      dangling final words.

    The overall score is the mean of the four dimensions rounded to two
    decimals and clamped to [1, 5]. Empty or whitespace-only responses score
    1.0 on every dimension with rationale ``"empty response"``.
    """

    backend = "rubric"

    def __init__(self, min_words: int = 8) -> None:
        self.min_words = max(1, int(min_words))

    def score(self, prompt: str, response: str) -> JudgeResult:
        """Return a deterministic rubric verdict for the given text pair."""
        prompt = prompt or ""
        response = response or ""
        if not response.strip():
            return JudgeResult(
                score=1.0,
                dimensions={name: 1.0 for name in DIMENSIONS},
                rationale="empty response",
                backend=self.backend,
            )

        words = _WORD_RE.findall(response)
        lower_words = [word.lower() for word in words]
        word_count = len(words)
        prompt_keywords = _content_words(prompt)
        response_keywords = set(lower_words)
        sentence_lengths = _sentence_lengths(response)
        repeated_phrase, repeated_count = _repeated_phrase(lower_words)
        distinct_ratio = (
            len(set(lower_words)) / word_count if word_count else 0.0
        )
        stripped = response.strip()
        weird_chars = _WEIRD_CHAR_RE.findall(stripped)
        long_words = [word for word in words if len(word) > 20]
        odd_words = [
            word
            for word in lower_words
            if len(word) >= 4 and not _VOWEL_RE.search(word)
        ]
        starts_lowercase = bool(stripped) and stripped[0].isalpha() and (
            stripped[0].islower()
        )

        coherence, shared = _coherence_score(
            prompt_keywords,
            response_keywords,
            response,
            word_count,
            sentence_lengths,
            self.min_words,
        )
        grammar = _grammar_score(response, words, lower_words)
        creativity = _creativity_score(lower_words, repeated_count)
        completeness = _completeness_score(
            response, word_count, self.min_words
        )
        dimensions = {
            "coherence": round(coherence, 2),
            "grammar": round(grammar, 2),
            "creativity": round(creativity, 2),
            "completeness": round(completeness, 2),
        }
        overall = round(sum(dimensions.values()) / len(dimensions), 2)
        overall = _clamp(overall)
        rationale = _build_rationale(
            prompt_keywords,
            shared,
            word_count,
            self.min_words,
            response,
            sentence_lengths,
            distinct_ratio,
            repeated_phrase,
            repeated_count,
            weird_chars,
            odd_words,
            long_words,
            starts_lowercase,
        )
        return JudgeResult(
            score=overall,
            dimensions=dimensions,
            rationale=rationale,
            backend=self.backend,
        )


def _build_rubric_prompt(prompt: str, response: str) -> str:
    return (
        "Evaluate the response as a continuation of the prompt.\n"
        "Score each dimension from 1 (poor) to 5 (excellent):\n"
        "- coherence: follows logically from the prompt and stays on topic\n"
        "- grammar: correct capitalization, punctuation, and word usage\n"
        "- creativity: varied vocabulary and ideas, without excessive "
        "repetition\n"
        "- completeness: a complete ending, not truncated\n\n"
        "Return ONLY a JSON object with this exact shape:\n"
        '{"score": <overall 1-5>, "dimensions": {"coherence": <1-5>, '
        '"grammar": <1-5>, "creativity": <1-5>, "completeness": <1-5>}, '
        '"rationale": "<one short sentence>"}\n\n'
        f"Prompt:\n{prompt}\n\nResponse:\n{response}\n"
    )


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        else:
            stripped = stripped[3:]
        stripped = stripped.rstrip()
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    return stripped.strip()


def _extract_json_object(text: str) -> dict:
    """Return the first balanced JSON object found in ``text``.

    Code fences are stripped first and surrounding prose is ignored. Raises
    ``JudgeError`` when no valid JSON object can be extracted.
    """
    cleaned = _strip_code_fences(text)
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = cleaned.find("{", start + 1)
    raise JudgeError(
        f"could not extract a JSON object from judge output: {text[:200]!r}"
    )


def _parse_verdict(
    payload: dict, backend: str, cached: bool = False
) -> JudgeResult:
    if not isinstance(payload, dict):
        raise JudgeError("judge verdict must be a JSON object")
    if "score" not in payload:
        raise JudgeError("judge verdict missing 'score'")
    try:
        score = float(payload["score"])
    except (TypeError, ValueError) as exc:
        raise JudgeError(
            f"judge verdict has non-numeric score: {payload['score']!r}"
        ) from exc
    if not math.isfinite(score) or not (1.0 <= score <= 5.0):
        raise JudgeError(f"judge score out of range [1, 5]: {score}")
    raw_dimensions = payload.get("dimensions", {})
    if raw_dimensions is None:
        raw_dimensions = {}
    if not isinstance(raw_dimensions, dict):
        raise JudgeError("judge verdict 'dimensions' must be a JSON object")
    dimensions: dict[str, float] = {}
    for name, value in raw_dimensions.items():
        try:
            dimension = float(value)
        except (TypeError, ValueError) as exc:
            raise JudgeError(
                f"judge dimension {name!r} is not numeric: {value!r}"
            ) from exc
        if not math.isfinite(dimension) or not (1.0 <= dimension <= 5.0):
            raise JudgeError(
                f"judge dimension {name!r} out of range [1, 5]: {dimension}"
            )
        dimensions[str(name)] = dimension
    rationale = payload.get("rationale", "")
    if rationale is None:
        rationale = ""
    if not isinstance(rationale, str):
        rationale = str(rationale)
    return JudgeResult(
        score=score,
        dimensions=dimensions,
        rationale=rationale,
        backend=backend,
        cached=cached,
    )


def _cache_key(model: str, prompt: str, response: str) -> str:
    payload = f"{model}|{prompt}|{response}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cache(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise JudgeError(f"could not read judge cache {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise JudgeError(f"judge cache {path} must contain a JSON object")
    return data


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class _RetryableError(Exception):
    """Internal marker for transient judge backend failures."""


def _post_json(
    url: str, headers: dict[str, str], payload: dict, timeout: float
) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        message = f"HTTP {exc.code}: {body}".strip()
        if exc.code == 429 or 500 <= exc.code < 600:
            raise _RetryableError(message) from exc
        raise JudgeError(message) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _RetryableError(f"request failed: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise JudgeError(
            f"judge backend returned invalid JSON: {raw[:200]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise JudgeError("judge backend response must be a JSON object")
    return parsed


def _anthropic_text(data: dict) -> str:
    content = data.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise JudgeError("Anthropic response missing 'content'")
    parts: list[str] = []
    for block in content:
        if (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            parts.append(block["text"])
    if not parts:
        raise JudgeError("Anthropic response contained no text content")
    return "\n".join(parts)


def _openai_text(data: dict) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise JudgeError("OpenAI-compatible response missing 'choices'")
    first = choices[0]
    if not isinstance(first, dict):
        raise JudgeError("OpenAI-compatible response choice must be an object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise JudgeError("OpenAI-compatible response missing 'message'")
    content = message.get("content")
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        ]
        content = "".join(parts)
    if not isinstance(content, str):
        raise JudgeError("OpenAI-compatible response missing text content")
    return content


class _LLMJudge:
    """Shared caching, retry, and verdict parsing for HTTP LLM judges."""

    backend = "llm"

    def __init__(
        self,
        model: str,
        base_url: str,
        timeout: float,
        max_retries: int,
        cache_path: str | Path | None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.cache_path = (
            Path(cache_path) if cache_path is not None else None
        )
        self._cache = _load_cache(self.cache_path)

    def _cached_result(self, key: str) -> JudgeResult | None:
        payload = self._cache.get(key)
        if payload is None:
            return None
        return _parse_verdict(payload, self.backend, cached=True)

    def _store_result(self, key: str, result: JudgeResult) -> None:
        if self.cache_path is None:
            return
        self._cache[key] = result.to_dict()
        _save_cache(self.cache_path, self._cache)

    def _request(
        self, url: str, headers: dict[str, str], payload: dict
    ) -> dict:
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                return _post_json(url, headers, payload, self.timeout)
            except _RetryableError as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise JudgeError(
            f"{self.backend} judge request failed after "
            f"{self.max_retries + 1} attempts: {last_error}"
        )


class AnthropicJudge(_LLMJudge):
    """LLM judge backed by the Anthropic Messages API."""

    backend = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-3-5-haiku-latest",
        base_url: str = "https://api.anthropic.com",
        timeout: float = 30.0,
        max_retries: int = 2,
        cache_path: str | Path | None = None,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "AnthropicJudge requires an API key "
                "(api_key or ANTHROPIC_API_KEY)"
            )
        self.api_key = key
        super().__init__(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            cache_path=cache_path,
        )

    def score(self, prompt: str, response: str) -> JudgeResult:
        """Score a continuation with the Anthropic Messages API."""
        key = _cache_key(self.model, prompt, response)
        cached = self._cached_result(key)
        if cached is not None:
            return cached
        payload = {
            "model": self.model,
            "max_tokens": 300,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": _build_rubric_prompt(prompt, response),
                }
            ],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = self._request(
            f"{self.base_url}/v1/messages", headers, payload
        )
        verdict = _extract_json_object(_anthropic_text(data))
        result = _parse_verdict(verdict, self.backend)
        self._store_result(key, result)
        return result


class OpenAICompatibleJudge(_LLMJudge):
    """LLM judge backed by an OpenAI-compatible chat completions API."""

    backend = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 2,
        cache_path: str | Path | None = None,
    ) -> None:
        key = (
            api_key
            or os.environ.get("LLM_JUDGE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not key:
            raise ValueError(
                "OpenAICompatibleJudge requires an API key "
                "(api_key, LLM_JUDGE_API_KEY, or OPENAI_API_KEY)"
            )
        self.api_key = key
        super().__init__(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            cache_path=cache_path,
        )

    def score(self, prompt: str, response: str) -> JudgeResult:
        """Score a continuation with an OpenAI-compatible chat API."""
        key = _cache_key(self.model, prompt, response)
        cached = self._cached_result(key)
        if cached is not None:
            return cached
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_rubric_prompt(prompt, response),
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data = self._request(
            f"{self.base_url}/chat/completions", headers, payload
        )
        verdict = _extract_json_object(_openai_text(data))
        result = _parse_verdict(verdict, self.backend)
        self._store_result(key, result)
        return result


def _resolve_backend(backend: str) -> str:
    if backend not in {"rubric", "anthropic", "openai", "auto"}:
        raise ValueError(f"unknown judge backend: {backend!r}")
    if backend != "auto":
        return backend
    env_backend = os.environ.get("LLM_JUDGE_BACKEND", "").strip().lower()
    if env_backend in {"rubric", "anthropic", "openai"}:
        return env_backend
    if os.environ.get("LLM_JUDGE_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "rubric"


def make_judge(
    backend: str = "rubric", **kwargs
) -> RubricJudge | AnthropicJudge | OpenAICompatibleJudge:
    """Create a judge for ``backend`` (``rubric``, ``anthropic``, ``openai``,
    or ``auto``).

    ``"auto"`` resolves from environment variables: ``LLM_JUDGE_BACKEND``
    (``rubric``, ``anthropic``, or ``openai``) wins; otherwise
    ``LLM_JUDGE_API_KEY`` selects ``OpenAICompatibleJudge`` using
    ``LLM_JUDGE_BASE_URL`` and ``LLM_JUDGE_MODEL`` when set; otherwise
    ``ANTHROPIC_API_KEY`` selects ``AnthropicJudge``; otherwise the
    deterministic ``RubricJudge`` is used. Extra keyword arguments are
    forwarded to the selected constructor.
    """
    if backend not in {"rubric", "anthropic", "openai", "auto"}:
        raise ValueError(f"unknown judge backend: {backend!r}")
    resolved = _resolve_backend(backend)
    if resolved == "rubric":
        return RubricJudge(**kwargs)
    if resolved == "anthropic":
        return AnthropicJudge(**kwargs)
    if backend == "auto":
        kwargs.setdefault(
            "base_url",
            os.environ.get("LLM_JUDGE_BASE_URL")
            or "https://api.openai.com/v1",
        )
        kwargs.setdefault(
            "model", os.environ.get("LLM_JUDGE_MODEL") or "gpt-4o-mini"
        )
    return OpenAICompatibleJudge(**kwargs)


def judge_available(backend: str = "auto") -> dict:
    """Report the resolved judge backend and whether it is configured.

    Checks environment variables only and never performs network calls.
    Returns ``{"backend": str, "llm_configured": bool, "reason": str}``.
    """
    if backend not in {"rubric", "anthropic", "openai", "auto"}:
        raise ValueError(f"unknown judge backend: {backend!r}")
    resolved = _resolve_backend(backend)
    if resolved == "rubric":
        return {
            "backend": "rubric",
            "llm_configured": False,
            "reason": "deterministic rubric judge (no API key required)",
        }
    if resolved == "anthropic":
        if os.environ.get("ANTHROPIC_API_KEY"):
            return {
                "backend": "anthropic",
                "llm_configured": True,
                "reason": "ANTHROPIC_API_KEY is set",
            }
        return {
            "backend": "anthropic",
            "llm_configured": False,
            "reason": "ANTHROPIC_API_KEY is not set",
        }
    if os.environ.get("LLM_JUDGE_API_KEY"):
        return {
            "backend": "openai",
            "llm_configured": True,
            "reason": "LLM_JUDGE_API_KEY is set",
        }
    if os.environ.get("OPENAI_API_KEY"):
        return {
            "backend": "openai",
            "llm_configured": True,
            "reason": "OPENAI_API_KEY is set",
        }
    return {
        "backend": "openai",
        "llm_configured": False,
        "reason": "LLM_JUDGE_API_KEY and OPENAI_API_KEY are not set",
    }


def judge_responses(
    judge: RubricJudge | AnthropicJudge | OpenAICompatibleJudge,
    items: list[dict],
    prompt_key: str = "prompt",
    response_key: str = "continuation",
) -> list[dict]:
    """Score each item and attach the verdict under a ``"judge"`` key.

    Returns a new list of shallow-copied dicts in the same order as ``items``;
    the input dicts are not modified.
    """
    results: list[dict] = []
    for item in items:
        result = judge.score(item[prompt_key], item[response_key])
        enriched = dict(item)
        enriched["judge"] = result.to_dict()
        results.append(enriched)
    return results
