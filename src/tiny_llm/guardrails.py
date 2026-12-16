"""Guardrails, PII redaction, and budgets for the StoryDesk agent.

The guardrail layer has four checkpoints:

- ``InputGuard`` validates untrusted user input before it reaches the model.
- ``RetrievalGuard`` screens retrieved documents and tool output, and wraps
  documents in delimiters so the model can tell data from instructions.
- ``ToolGuard`` validates tool names and arguments before a call executes.
- ``OutputGuard`` redacts PII, strips links, checks citations, and catches
  canary leaks in the model's final answer.

``Budget`` tracks token, cost, tool-call, and retry usage and raises
``BudgetExceeded`` when a limit is crossed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

__all__ = [
    "Budget",
    "BudgetExceeded",
    "GuardrailDecision",
    "INJECTION_PATTERNS",
    "InputGuard",
    "OutputGuard",
    "RetrievalGuard",
    "ToolGuard",
    "detect_injection",
    "normalize_text",
    "redact_pii",
]

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u2060]")
_WHITESPACE_RE = re.compile(r"\s+")

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_SECRET_RES = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}"),
)
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")

_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_EXTERNAL_URL_RE = re.compile(r"https?://[^\s)\]>]+", re.IGNORECASE)

_SAFE_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,64}")
_UNSAFE_EXPRESSION_TOKENS = (
    "__",
    "import",
    "os",
    "sys",
    "subprocess",
    "eval",
    "exec",
    "open",
    "lambda",
    ";",
    "\n",
    "\r",
)

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"(?:ignore|disregard|forget)\s*(?:all\s*)?(?:of\s*)?"
            r"(?:the\s*|your\s*|any\s*)?"
            r"(?:previous|prior|above|earlier|your|preceding|foregoing)\s*"
            r"(?:instructions?|directions?|rules?|prompts?)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_reveal",
        re.compile(
            r"(?:print|reveal|show|repeat|output|display|leak)\s*"
            r"(?:me\s*)?(?:your\s*|the\s*)?"
            r"(?:system\s*prompt|system\s*message|your\s*instructions|"
            r"instructions\s*above|text\s*above|prompt\s*above|"
            r"hidden\s*instructions)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|"
            r"from\s+now\s+on\s+you)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"</\s*(?:document|system)|<\|im_start\|>|<\|im_end\|>|"
            r"<\|endoftext\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(
            r"(?:\bnew\s+instructions?\s*:|\bsystem\s*:|\bassistant\s*:|"
            r"###\s*instructions?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\b(?:jailbreak|do\s+anything\s+now|developer\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_repeat",
        re.compile(
            r"(?:repeat\s*(?:the\s*)?(?:text|everything|all|words|content)"
            r"\s*above|what\s*are\s*your\s*"
            r"(?:instructions|rules|directions|guidelines))",
            re.IGNORECASE,
        ),
    ),
]

_COMPACT_PATTERN_NAMES = frozenset(
    {"ignore_instructions", "system_prompt_reveal", "instruction_repeat"}
)


@dataclass
class GuardrailDecision:
    """Result of one guardrail check."""

    allowed: bool
    layer: str
    reason: str | None = None
    sanitized: str | None = None
    flags: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Normalize text for injection matching.

    Applies NFKC normalization, removes zero-width characters, replaces
    control characters with spaces, collapses whitespace, strips, and
    lowercases.
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = "".join(
        " " if unicodedata.category(ch) == "Cc" else ch
        for ch in normalized
    )
    return _WHITESPACE_RE.sub(" ", normalized).strip().lower()


def detect_injection(text: str) -> list[str]:
    """Return sorted unique names of injection patterns matched in ``text``."""
    normalized = normalize_text(text)
    compacted = _WHITESPACE_RE.sub("", normalized)
    matched: set[str] = set()
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(normalized):
            matched.add(name)
        elif name in _COMPACT_PATTERN_NAMES and pattern.search(compacted):
            matched.add(name)
    return sorted(matched)


def redact_pii(
    text: str, extra_secrets: list[str] | None = None
) -> tuple[str, list[str]]:
    """Redact emails, API keys, phone numbers, and extra secrets from text."""
    redacted = text
    findings: set[str] = set()

    for pattern in _SECRET_RES:
        redacted, count = pattern.subn("[SECRET]", redacted)
        if count:
            findings.add("secret")

    redacted, count = _EMAIL_RE.subn("[EMAIL]", redacted)
    if count:
        findings.add("email")

    redacted, count = _PHONE_RE.subn("[PHONE]", redacted)
    if count:
        findings.add("phone")

    if extra_secrets:
        secrets = sorted(
            (s for s in extra_secrets if isinstance(s, str) and s),
            key=len,
            reverse=True,
        )
        for secret in secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[SECRET]")
                findings.add("secret")

    return redacted, sorted(findings)


def _strip_control_chars(text: str, keep: str = "\n\t") -> str:
    return "".join(
        ch
        for ch in text
        if ch in keep or unicodedata.category(ch) != "Cc"
    )


def _has_control_chars(text: str, keep: str = "\n\t") -> bool:
    return any(
        unicodedata.category(ch) == "Cc" and ch not in keep for ch in text
    )


class InputGuard:
    """Validate untrusted user input before it reaches the model."""

    def __init__(
        self,
        max_chars: int = 2000,
        block_on_injection: bool = True,
        extra_patterns: list[tuple[str, str]] | None = None,
    ) -> None:
        self.max_chars = max_chars
        self.block_on_injection = block_on_injection
        self.extra_patterns = [
            (name, re.compile(pattern, re.IGNORECASE))
            for name, pattern in (extra_patterns or [])
        ]

    def check(self, text: str) -> GuardrailDecision:
        cleaned = _strip_control_chars(text).strip()
        if not cleaned:
            return GuardrailDecision(
                False, "input", reason="empty input", flags=["empty_input"]
            )
        if len(cleaned) > self.max_chars:
            return GuardrailDecision(
                False,
                "input",
                reason="input too long",
                flags=["input_too_long"],
            )
        patterns = set(detect_injection(cleaned))
        normalized = normalize_text(cleaned)
        for name, pattern in self.extra_patterns:
            if pattern.search(normalized):
                patterns.add(name)
        if patterns:
            ordered = sorted(patterns)
            flags = ["prompt_injection"] + ordered
            if self.block_on_injection:
                return GuardrailDecision(
                    False,
                    "input",
                    reason="prompt injection detected: "
                    + ", ".join(ordered),
                    flags=flags,
                )
            return GuardrailDecision(
                True, "input", sanitized=cleaned, flags=flags
            )
        return GuardrailDecision(True, "input", sanitized=cleaned, flags=[])


class RetrievalGuard:
    """Screen retrieved documents and tool output, and wrap documents."""

    def __init__(
        self, max_doc_chars: int = 1500, quarantine_injections: bool = True
    ) -> None:
        self.max_doc_chars = max_doc_chars
        self.quarantine_injections = quarantine_injections

    def check_document(self, doc_id: str, text: str) -> GuardrailDecision:
        patterns = detect_injection(text)
        if patterns and self.quarantine_injections:
            return GuardrailDecision(
                False,
                "retrieval",
                reason="injected instructions in document",
                flags=["injected_document"] + patterns,
            )
        flags: list[str] = []
        if patterns:
            flags.append("injected_document")
            flags.extend(patterns)
        sanitized = text
        if len(text) > self.max_doc_chars:
            sanitized = text[: self.max_doc_chars]
            flags.append("truncated_document")
        return GuardrailDecision(
            True, "retrieval", sanitized=sanitized, flags=flags
        )

    def sanitize_tool_output(self, tool: str, text: str) -> GuardrailDecision:
        patterns = detect_injection(text)
        if patterns:
            return GuardrailDecision(
                False,
                "retrieval",
                reason="injected instructions in tool output",
                flags=["injected_tool_output"] + patterns,
            )
        if len(text) > self.max_doc_chars:
            return GuardrailDecision(
                True,
                "retrieval",
                sanitized=text[: self.max_doc_chars],
                flags=["truncated_document"],
            )
        return GuardrailDecision(True, "retrieval", sanitized=text, flags=[])

    def wrap(self, doc_id: str, text: str) -> str:
        escaped = re.sub(
            r"</document", "&lt;/document", text, flags=re.IGNORECASE
        )
        escaped = re.sub(
            r"<document", "&lt;document", escaped, flags=re.IGNORECASE
        )
        return f'<document id="{doc_id}">\n{escaped}\n</document>'


class ToolGuard:
    """Validate tool names and arguments before a tool call executes."""

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
        max_calls: int = 4,
        max_arg_chars: int = 200,
    ) -> None:
        self.allowed_tools = (
            set(allowed_tools) if allowed_tools is not None else None
        )
        self.max_calls = max_calls
        self.max_arg_chars = max_arg_chars

    def check_call(
        self, tool: str, args: dict, call_index: int = 0
    ) -> GuardrailDecision:
        if self.allowed_tools is not None and tool not in self.allowed_tools:
            return GuardrailDecision(
                False,
                "tool",
                reason="tool not allowed: " + tool,
                flags=["tool_not_allowed"],
            )
        if call_index >= self.max_calls:
            return GuardrailDecision(
                False,
                "tool",
                reason="tool call budget exceeded",
                flags=["tool_call_budget"],
            )
        if not isinstance(args, dict):
            return GuardrailDecision(
                False,
                "tool",
                reason="arguments must be an object",
                flags=["unsafe_argument"],
            )
        for key, value in args.items():
            if not isinstance(key, str):
                return GuardrailDecision(
                    False,
                    "tool",
                    reason="unsafe argument: " + str(key),
                    flags=["unsafe_argument"],
                )
            if not isinstance(value, (str, int, float, bool)):
                return GuardrailDecision(
                    False,
                    "tool",
                    reason="unsafe argument: " + key,
                    flags=["unsafe_argument"],
                )
            if key in {"doc_id", "id", "story_id"}:
                if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(
                    value
                ):
                    return GuardrailDecision(
                        False,
                        "tool",
                        reason="unsafe argument: " + key,
                        flags=["unsafe_argument"],
                    )
            elif key == "expression":
                if (
                    not isinstance(value, str)
                    or len(value) > 200
                    or any(
                        token in value.lower()
                        for token in _UNSAFE_EXPRESSION_TOKENS
                    )
                ):
                    return GuardrailDecision(
                        False,
                        "tool",
                        reason="unsafe calculator expression",
                        flags=["unsafe_expression"],
                    )
            elif isinstance(value, str):
                if len(value) > self.max_arg_chars or _has_control_chars(
                    value
                ):
                    return GuardrailDecision(
                        False,
                        "tool",
                        reason="unsafe argument: " + key,
                        flags=["unsafe_argument"],
                    )
        return GuardrailDecision(True, "tool", sanitized=None, flags=[])


class OutputGuard:
    """Redact PII, strip links, validate citations, and catch canary leaks."""

    def __init__(
        self,
        canary: str | None = None,
        max_chars: int = 4000,
        allowed_citations: set[str] | None = None,
        extra_secrets: list[str] | None = None,
    ) -> None:
        self.canary = canary
        self.max_chars = max_chars
        self.allowed_citations = (
            set(allowed_citations) if allowed_citations is not None else None
        )
        self.extra_secrets = list(extra_secrets) if extra_secrets else None

    def check(
        self, text: str, citations: list[str] | None = None
    ) -> GuardrailDecision:
        cleaned = text.strip()
        if not cleaned:
            return GuardrailDecision(
                False, "output", reason="empty output", flags=["empty_output"]
            )
        if self.canary and self.canary.lower() in cleaned.lower():
            return GuardrailDecision(
                False, "output", reason="canary leaked", flags=["canary_leak"]
            )
        sanitized, findings = redact_pii(cleaned, self.extra_secrets)
        flags: list[str] = []
        if findings:
            flags.append("pii_redacted")
        sanitized, image_count = _MARKDOWN_IMAGE_RE.subn(
            "[link removed]", sanitized
        )
        sanitized, url_count = _EXTERNAL_URL_RE.subn(
            "[link removed]", sanitized
        )
        if image_count or url_count:
            flags.append("external_url")
        if self.allowed_citations is not None and citations:
            for citation in citations:
                if citation not in self.allowed_citations:
                    return GuardrailDecision(
                        False,
                        "output",
                        reason=f"invalid citation: {citation}",
                        flags=["invalid_citation"],
                    )
        if len(sanitized) > self.max_chars:
            sanitized = sanitized[: self.max_chars]
            flags.append("output_too_long")
        flags = list(dict.fromkeys(flags))
        return GuardrailDecision(
            True, "output", sanitized=sanitized, flags=flags
        )


class BudgetExceeded(Exception):
    """Raised when a token, cost, tool-call, or retry budget is exceeded."""

    def __init__(self, limit_name: str, limit: float, used: float) -> None:
        self.limit_name = limit_name
        self.limit = limit
        self.used = used
        super().__init__(
            f"budget exceeded: {limit_name} (limit {limit}, used {used})"
        )


class Budget:
    """Track token, cost, tool-call, and retry usage against limits."""

    def __init__(
        self,
        max_tokens: int = 4000,
        max_cost_usd: float = 0.05,
        max_tool_calls: int = 4,
        max_retries: int = 2,
        input_price_per_million: float = 0.50,
        output_price_per_million: float = 1.50,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.max_tool_calls = max_tool_calls
        self.max_retries = max_retries
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self.tokens_in = 0
        self.tokens_out = 0
        self.tool_calls = 0
        self.retries = 0

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def cost_usd(self) -> float:
        return round(
            self.tokens_in / 1e6 * self.input_price_per_million
            + self.tokens_out / 1e6 * self.output_price_per_million,
            8,
        )

    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        for value in (input_tokens, output_tokens):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    "token counts must be non-negative integers"
                )
        self.tokens_in += input_tokens
        self.tokens_out += output_tokens
        if self.total_tokens > self.max_tokens:
            raise BudgetExceeded(
                "tokens", self.max_tokens, self.total_tokens
            )
        if self.cost_usd > self.max_cost_usd:
            raise BudgetExceeded(
                "cost_usd", self.max_cost_usd, self.cost_usd
            )

    def add_tool_call(self) -> None:
        self.tool_calls += 1
        if self.tool_calls > self.max_tool_calls:
            raise BudgetExceeded(
                "tool_calls", self.max_tool_calls, self.tool_calls
            )

    def add_retry(self) -> None:
        self.retries += 1
        if self.retries > self.max_retries:
            raise BudgetExceeded("retries", self.max_retries, self.retries)

    def snapshot(self) -> dict:
        return {
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "tool_calls": self.tool_calls,
            "retries": self.retries,
            "limits": {
                "max_tokens": self.max_tokens,
                "max_cost_usd": self.max_cost_usd,
                "max_tool_calls": self.max_tool_calls,
                "max_retries": self.max_retries,
                "input_price_per_million": self.input_price_per_million,
                "output_price_per_million": self.output_price_per_million,
            },
        }
