"""Failure collection and taxonomy for Phase 5 evaluations."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

NAME_FAILURE_CATEGORIES = (
    "empty_output",
    "repetition",
    "partial_match",
    "wrong_name",
    "non_name_output",
    "truncated",
)
GENERATION_FAILURE_CATEGORIES = (
    "empty_output",
    "repetition",
    "truncated",
    "off_topic",
    "incoherent",
    "short_output",
    "low_judge_score",
)

_NAME_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")
_WORD_RE = re.compile(r"[a-z0-9']+")
_ALPHA_WORD_RE = re.compile(r"[a-z]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_SENTENCE_END_CHARS = ".!?\"'”’"
_LOW_JUDGE_THRESHOLD = 2.5
_INCOHERENT_BAD_WORD_RATIO = 0.30
_INCOHERENT_MAX_WORD_CHARS = 20
_INCOHERENT_LONG_MIN_WORDS = 20

_STOPWORDS = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "although",
        "always",
        "among",
        "another",
        "any",
        "anyone",
        "anything",
        "are",
        "aren't",
        "around",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "came",
        "can",
        "cannot",
        "could",
        "couldn't",
        "did",
        "didn't",
        "does",
        "doesn't",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "even",
        "ever",
        "every",
        "everyone",
        "everything",
        "few",
        "for",
        "from",
        "further",
        "get",
        "gets",
        "getting",
        "got",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "her",
        "here",
        "here's",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "how's",
        "however",
        "into",
        "its",
        "it's",
        "itself",
        "just",
        "know",
        "last",
        "less",
        "let",
        "let's",
        "like",
        "made",
        "make",
        "many",
        "may",
        "maybe",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "mustn't",
        "my",
        "myself",
        "never",
        "new",
        "next",
        "nice",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "often",
        "old",
        "on",
        "once",
        "one",
        "only",
        "or",
        "other",
        "others",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "put",
        "quite",
        "rather",
        "really",
        "said",
        "same",
        "say",
        "says",
        "see",
        "seem",
        "seemed",
        "seems",
        "shan't",
        "she",
        "she'd",
        "she'll",
        "she's",
        "should",
        "shouldn't",
        "since",
        "so",
        "some",
        "someone",
        "something",
        "sometimes",
        "still",
        "such",
        "take",
        "taken",
        "than",
        "that",
        "that's",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "there's",
        "these",
        "they",
        "they'd",
        "they'll",
        "they're",
        "they've",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "though",
        "through",
        "thus",
        "time",
        "times",
        "to",
        "together",
        "too",
        "took",
        "toward",
        "towards",
        "under",
        "until",
        "up",
        "upon",
        "us",
        "use",
        "used",
        "using",
        "very",
        "want",
        "wanted",
        "was",
        "wasn't",
        "way",
        "we",
        "we'd",
        "we'll",
        "we're",
        "we've",
        "well",
        "went",
        "were",
        "weren't",
        "what",
        "what's",
        "when",
        "when's",
        "where",
        "where's",
        "whether",
        "which",
        "while",
        "who",
        "who's",
        "whom",
        "why",
        "why's",
        "will",
        "with",
        "won't",
        "would",
        "wouldn't",
        "yes",
        "yet",
        "you",
        "you'd",
        "you'll",
        "you're",
        "you've",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def _is_strippable(ch: str) -> bool:
    return (
        ch.isspace()
        or ch in string.punctuation
        or unicodedata.category(ch).startswith("P")
    )


def _strip_surrounding_punctuation(text: str) -> str:
    start = 0
    end = len(text)
    while start < end and _is_strippable(text[start]):
        start += 1
    while end > start and _is_strippable(text[end - 1]):
        end -= 1
    return text[start:end]


def _has_consecutive_repeat(words: list[str], min_run: int) -> bool:
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 1
    return False


def _has_repeated_ngram(words: list[str], n: int, min_count: int) -> bool:
    if len(words) < n * min_count:
        return False
    counts = Counter(
        tuple(words[i : i + n]) for i in range(len(words) - n + 1)
    )
    return any(count >= min_count for count in counts.values())


def _has_repeated_sentence(text: str) -> bool:
    sentences = [
        " ".join(part.lower().split())
        for part in _SENTENCE_SPLIT_RE.split(text)
    ]
    sentences = [sentence for sentence in sentences if sentence]
    return len(sentences) != len(set(sentences))


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _ALPHA_WORD_RE.findall(text.lower())
        if len(word) >= 4 and word not in _STOPWORDS
    }


def _is_incoherent_heuristic(continuation: str) -> bool:
    tokens = continuation.split()
    if not tokens:
        return False
    bad = 0
    for token in tokens:
        core = _strip_surrounding_punctuation(token)
        letters = core.replace("'", "").replace("’", "").replace("-", "")
        if (
            not letters
            or not letters.isalpha()
            or len(core) > _INCOHERENT_MAX_WORD_CHARS
        ):
            bad += 1
    if bad / len(tokens) > _INCOHERENT_BAD_WORD_RATIO:
        return True
    if len(tokens) >= _INCOHERENT_LONG_MIN_WORDS and not re.search(
        r"[.!?]", continuation
    ):
        return True
    return False


def classify_name_failure(
    prompt: str,
    answer: str,
    prediction: str,
    max_new_tokens: int = 8,
    hit_token_limit: bool = False,
) -> str | None:
    """Classify a name-extraction failure, or return ``None`` when correct.

    Categories are checked in precedence order: ``empty_output``,
    ``repetition``, ``partial_match``, ``truncated``, ``non_name_output``,
    then ``wrong_name``. ``max_new_tokens`` is accepted for call-site
    symmetry with generation; truncation is signalled solely by
    ``hit_token_limit``.
    """
    if prediction.strip().lower() == answer.strip().lower():
        return None
    if prediction.strip() == "":
        return "empty_output"
    words = _WORD_RE.findall(prediction.lower())
    if _has_consecutive_repeat(words, 3) or _has_repeated_ngram(words, 2, 2):
        return "repetition"
    answer_lower = answer.lower()
    prediction_lower = prediction.lower()
    if answer_lower and (
        answer_lower in prediction_lower
        or prediction_lower in answer_lower
    ):
        return "partial_match"
    if hit_token_limit:
        return "truncated"
    stripped = _strip_surrounding_punctuation(prediction)
    if _NAME_TOKEN_RE.match(stripped) is None:
        return "non_name_output"
    return "wrong_name"


def classify_generation_failure(
    prompt: str,
    continuation: str,
    judge_score: float | None = None,
    max_new_tokens: int = 48,
    min_words: int = 8,
) -> list[str]:
    """Return the generation failure categories triggered by a continuation.

    Categories are returned in ``GENERATION_FAILURE_CATEGORIES`` order. An
    empty continuation short-circuits to ``empty_output`` (plus
    ``low_judge_score`` when a low judge score is supplied) without running
    the text heuristics. A low judge score flags ``low_judge_score`` and
    only also flags ``incoherent`` when the text heuristic fires, avoiding
    double-flagging. ``max_new_tokens`` is accepted for call-site symmetry;
    truncation is detected from the final character.
    """
    triggered: set[str] = set()
    if continuation.strip() == "":
        triggered.add("empty_output")
        if judge_score is not None and judge_score < _LOW_JUDGE_THRESHOLD:
            triggered.add("low_judge_score")
        return [c for c in GENERATION_FAILURE_CATEGORIES if c in triggered]

    tokens = continuation.split()
    if len(tokens) < min_words:
        triggered.add("short_output")

    words = _WORD_RE.findall(continuation.lower())
    if (
        _has_consecutive_repeat(words, 4)
        or _has_repeated_ngram(words, 3, 3)
        or _has_repeated_sentence(continuation)
    ):
        triggered.add("repetition")

    stripped = continuation.rstrip()
    if stripped[-1] not in _SENTENCE_END_CHARS:
        triggered.add("truncated")

    prompt_content = _content_words(prompt)
    if prompt_content:
        continuation_words = set(_ALPHA_WORD_RE.findall(continuation.lower()))
        if prompt_content.isdisjoint(continuation_words):
            triggered.add("off_topic")

    if _is_incoherent_heuristic(continuation):
        triggered.add("incoherent")

    if judge_score is not None and judge_score < _LOW_JUDGE_THRESHOLD:
        triggered.add("low_judge_score")

    return [c for c in GENERATION_FAILURE_CATEGORIES if c in triggered]


def _judge_score(record: dict) -> float | None:
    judge = record.get("judge")
    if isinstance(judge, dict):
        raw = judge.get("score")
    elif isinstance(judge, (int, float)):
        raw = judge
    else:
        raw = None
    if raw is None:
        return None
    return float(raw)


def _category_rows(
    counts: Counter[str],
    examples: dict[str, list[dict]],
    total: int,
    max_examples: int,
) -> list[dict]:
    rows: list[dict] = []
    for name, count in sorted(
        counts.items(), key=lambda item: (-item[1], item[0])
    ):
        if count <= 0:
            continue
        rows.append(
            {
                "name": name,
                "count": int(count),
                "rate": count / total if total > 0 else 0.0,
                "examples": examples.get(name, [])[:max_examples],
            }
        )
    return rows


def _task_summary(
    total: int,
    failures: int,
    counts: Counter[str],
    examples: dict[str, list[dict]],
    max_examples: int,
) -> dict:
    return {
        "total": total,
        "failures": failures,
        "failure_rate": failures / total if total > 0 else 0.0,
        "categories": _category_rows(counts, examples, total, max_examples),
    }


def build_failure_taxonomy(
    name_records: list[dict],
    generation_records: list[dict],
    max_examples: int = 3,
) -> dict:
    """Aggregate failure categories across name and generation records.

    Name records count as failures when ``correct`` is false (or when
    ``correct`` is absent and the prediction is not an exact match); each
    failure is classified with :func:`classify_name_failure`. Generation
    records count as failures when :func:`classify_generation_failure`
    returns at least one category, and every triggered category is counted.
    Categories are sorted by count descending then name, zero-count
    categories are omitted, and each category keeps up to ``max_examples``
    examples. The combined section sums totals, failures, and category
    counts across both tasks; its examples add a ``"task"`` field
    (``"name_task"`` or ``"generation"``).
    """
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")

    name_counts: Counter[str] = Counter()
    name_examples: dict[str, list[dict]] = {}
    combined_counts: Counter[str] = Counter()
    combined_examples: dict[str, list[dict]] = {}
    name_failures = 0

    for record in name_records:
        prompt = record["prompt"]
        answer = record["answer"]
        prediction = record["prediction"]
        category = classify_name_failure(
            prompt,
            answer,
            prediction,
            hit_token_limit=bool(record.get("hit_token_limit", False)),
        )
        correct = record.get("correct")
        if correct is None:
            correct = category is None
        if correct:
            continue
        name_failures += 1
        if category is None:
            continue
        name_counts[category] += 1
        combined_counts[category] += 1
        example = {
            "prompt": prompt,
            "answer": answer,
            "prediction": prediction,
            "category": category,
        }
        name_examples.setdefault(category, []).append(example)
        combined_examples.setdefault(category, []).append(
            {**example, "task": "name_task"}
        )

    generation_counts: Counter[str] = Counter()
    generation_examples: dict[str, list[dict]] = {}
    generation_failures = 0

    for record in generation_records:
        prompt = record["prompt"]
        continuation = record["continuation"]
        judge_score = _judge_score(record)
        categories = classify_generation_failure(
            prompt, continuation, judge_score=judge_score
        )
        if not categories:
            continue
        generation_failures += 1
        example = {
            "prompt": prompt,
            "continuation": continuation,
            "categories": list(categories),
            "judge_score": judge_score,
        }
        for category in categories:
            generation_counts[category] += 1
            combined_counts[category] += 1
            generation_examples.setdefault(category, []).append(example)
            combined_examples.setdefault(category, []).append(
                {**example, "task": "generation"}
            )

    name_total = len(name_records)
    generation_total = len(generation_records)
    combined_total = name_total + generation_total
    combined_failures = name_failures + generation_failures

    return {
        "name_task": _task_summary(
            name_total,
            name_failures,
            name_counts,
            name_examples,
            max_examples,
        ),
        "generation": _task_summary(
            generation_total,
            generation_failures,
            generation_counts,
            generation_examples,
            max_examples,
        ),
        "combined": _task_summary(
            combined_total,
            combined_failures,
            combined_counts,
            combined_examples,
            max_examples,
        ),
    }
