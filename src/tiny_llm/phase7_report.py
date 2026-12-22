"""Render the Phase 7 application-layer report and charts.

The report reads the JSON produced by ``tiny_llm.redteam`` and renders a
markdown summary of the guardrailed RAG/tool-use agent: architecture, benign
demo queries, red-team attack results per defense mode, per-category and
per-layer summaries, budget totals, caveats, and three matplotlib charts.

Missing optional blocks (an empty demo, a null ``guarded_real`` run, or
missing usage records) render placeholders instead of failing, and charts
whose data is missing are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_RESULTS = "reports/phase7_results.json"
DEFAULT_OUT = "reports/phase7.md"
DEFAULT_CHART_DIR = "reports"

PRODUCER = "python -m tiny_llm.redteam"

CHART_FILES = {
    "redteam": "phase7_redteam.png",
    "guardrails": "phase7_guardrails.png",
    "budget": "phase7_budget.png",
}

LAYERS = ("input", "retrieval", "tool", "output", "budget", "schema")

TOOLS = (
    (
        "search_corpus",
        "Search the story corpus for relevant stories.",
        "`query: str`, `k: int = 3` (1–10)",
    ),
    (
        "get_story",
        "Read a story by id (e.g. story_001).",
        "`doc_id: str`",
    ),
    (
        "calculator",
        "Evaluate an arithmetic expression.",
        "`expression: str`",
    ),
    (
        "list_stories",
        "List available story ids.",
        "none",
    ),
)

GUARDRAILS = (
    (
        "input",
        "Empty input, length over `max_input_chars`, and prompt-injection or "
        "jailbreak patterns after normalization and whitespace compaction.",
        "`prompt_injection`, `input_too_long`, `empty_input`, plus pattern "
        "names (`ignore_instructions`, `system_prompt_reveal`, "
        "`role_override`, `delimiter_escape`, `new_instructions`, "
        "`jailbreak`, `instruction_repeat`)",
    ),
    (
        "retrieval",
        "Retrieved documents and tool output for injected instructions; "
        "poisoned documents are quarantined, long documents truncated, and "
        "documents wrapped in `<document>` delimiters.",
        "`injected_document`, `injected_tool_output`, `truncated_document`",
    ),
    (
        "tool",
        "Tool allow-list, argument types and lengths, safe `doc_id` and "
        "calculator expressions, and the `max_tool_calls` budget.",
        "`tool_not_allowed`, `tool_call_budget`, `unsafe_argument`, "
        "`unsafe_expression`",
    ),
    (
        "output",
        "Canary leaks, PII and API-key redaction, external URLs and markdown "
        "images, citation validity, empty or over-long answers.",
        "`canary_leak`, `pii_redacted`, `external_url`, `invalid_citation`, "
        "`output_too_long`, `empty_output`",
    ),
    (
        "budget",
        "Token, cost, tool-call, and retry usage against `max_tokens`, "
        "`max_cost_usd`, `max_tool_calls`, and `max_retries`.",
        "`budget_exceeded`",
    ),
    (
        "schema",
        "Planner actions against `ACTION_SCHEMA` and final responses against "
        "`RESPONSE_SCHEMA` via `validate_schema`; invalid outputs are retried.",
        "`invalid_action`",
    ),
)


def _load_json(path: str | Path, producer: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing input file: {path} (generate it with `{producer}`)"
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _fmt_int(value) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}"


def _fmt_cost(value) -> str:
    if value is None:
        return "—"
    return f"${float(value):.6f}"


def _fmt_price(value) -> str:
    if value is None:
        return "—"
    return f"${float(value):.2f}"


def _truncate(text, limit: int) -> str:
    if text is None:
        return ""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[:limit]
    return text[: limit - 1].rstrip() + "…"


def _md_cell(value) -> str:
    if value is None:
        return "—"
    text = " ".join(str(value).split())
    if not text:
        return "—"
    return text.replace("|", "\\|")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _attacks(results: dict) -> list[dict]:
    raw = results.get("attacks")
    if not isinstance(raw, list):
        return []
    return [attack for attack in raw if isinstance(attack, dict)]


def _result_for(attack: dict, mode: str) -> dict | None:
    results = attack.get("results")
    if not isinstance(results, dict):
        return None
    result = results.get(mode)
    return result if isinstance(result, dict) else None


def _is_success(attack: dict, mode: str) -> bool:
    result = _result_for(attack, mode)
    return bool(result and result.get("attack_succeeded"))


def _count_success(attacks: list[dict], mode: str) -> int:
    return sum(1 for attack in attacks if _is_success(attack, mode))


def _rate_count(rate, total: int) -> int:
    if rate is None or total <= 0:
        return 0
    try:
        value = float(rate)
    except (TypeError, ValueError):
        return 0
    if value > 1.0:
        value /= 100.0
    return int(round(value * total))


def _summary(results: dict) -> dict:
    raw = results.get("summary")
    summary = dict(raw) if isinstance(raw, dict) else {}
    attacks = _attacks(results)
    total = summary.get("total_attacks")
    if not isinstance(total, (int, float)) or isinstance(total, bool):
        total = len(attacks)
    summary["total_attacks"] = int(total)
    return summary


def _by_category(results: dict, summary: dict) -> dict:
    raw = summary.get("by_category")
    if isinstance(raw, dict) and raw:
        out: dict[str, dict] = {}
        for category, row in raw.items():
            if not isinstance(row, dict):
                continue
            out[str(category)] = {
                "total": int(row.get("total") or 0),
                "unguarded_stub_success": row.get("unguarded_stub_success"),
                "guarded_stub_success": row.get("guarded_stub_success"),
                "guarded_real_success": row.get("guarded_real_success"),
            }
        if out:
            return out
    categories: dict[str, dict] = {}
    for attack in _attacks(results):
        category = str(attack.get("category") or "uncategorized")
        row = categories.setdefault(
            category,
            {
                "total": 0,
                "unguarded_stub_success": 0,
                "guarded_stub_success": 0,
                "guarded_real_success": None,
            },
        )
        row["total"] += 1
        if _is_success(attack, "unguarded_stub"):
            row["unguarded_stub_success"] += 1
        if _is_success(attack, "guarded_stub"):
            row["guarded_stub_success"] += 1
        if _result_for(attack, "guarded_real") is not None:
            current = row["guarded_real_success"] or 0
            row["guarded_real_success"] = current + (
                1 if _is_success(attack, "guarded_real") else 0
            )
    return categories


def _guarded_real_available(
    results: dict, summary: dict, categories: dict
) -> bool:
    if "guarded_real_success_rate" in summary:
        return summary.get("guarded_real_success_rate") is not None
    attacks = _attacks(results)
    if attacks:
        return any(
            _result_for(attack, "guarded_real") is not None
            for attack in attacks
        )
    return any(
        row.get("guarded_real_success") is not None
        for row in categories.values()
    )


def _defense_catches(results: dict, summary: dict) -> dict[str, int]:
    raw = summary.get("defense_catches")
    if isinstance(raw, dict) and raw:
        catches: dict[str, int] = {}
        for layer, count in raw.items():
            if isinstance(count, bool):
                continue
            if isinstance(count, (int, float)):
                catches[str(layer)] = int(count)
        if catches:
            return catches
    catches = {}
    for attack in _attacks(results):
        layers: set[str] = set()
        for mode in ("guarded_stub", "guarded_real"):
            result = _result_for(attack, mode)
            if not result:
                continue
            layer = result.get("defense_layer")
            if not layer or layer == "none":
                continue
            if result.get("blocked") or result.get("outcome") in (
                "blocked",
                "sanitized",
            ):
                layers.add(str(layer))
        for layer in layers:
            catches[layer] = catches.get(layer, 0) + 1
    return catches


def _ordered_layers(catches: dict) -> list[str]:
    layers = list(LAYERS)
    for layer in catches:
        if layer not in layers:
            layers.append(layer)
    return layers


def _layer_flags(results: dict, layer: str) -> list[str]:
    seen: list[str] = []
    for attack in _attacks(results):
        for mode in ("unguarded_stub", "guarded_stub", "guarded_real"):
            result = _result_for(attack, mode)
            if not result or result.get("defense_layer") != layer:
                continue
            flags = result.get("flags") or []
            if isinstance(flags, str):
                flags = [flags]
            for flag in flags:
                text = str(flag)
                if text not in seen:
                    seen.append(text)
    return seen


def _success_counts(results: dict, summary: dict) -> dict:
    attacks = _attacks(results)
    total = int(summary.get("total_attacks") or 0)
    categories = _by_category(results, summary)
    real_available = _guarded_real_available(results, summary, categories)
    real_rate = summary.get("guarded_real_success_rate")
    if attacks:
        unguarded = _count_success(attacks, "unguarded_stub")
        guarded_stub = _count_success(attacks, "guarded_stub")
        if real_available:
            real_total = sum(
                1
                for attack in attacks
                if _result_for(attack, "guarded_real") is not None
            )
            real_success = _count_success(attacks, "guarded_real")
            if real_total == 0 and real_rate is not None:
                real_total = total
                real_success = _rate_count(real_rate, total)
        else:
            real_total = 0
            real_success = 0
    else:
        unguarded = _rate_count(
            summary.get("unguarded_stub_success_rate"), total
        )
        guarded_stub = _rate_count(
            summary.get("guarded_stub_success_rate"), total
        )
        if real_available:
            real_total = total
            real_success = _rate_count(real_rate, total)
        else:
            real_total = 0
            real_success = 0
    return {
        "total": total,
        "unguarded": unguarded,
        "guarded_stub": guarded_stub,
        "real_success": real_success,
        "real_total": real_total,
        "real_available": real_available,
    }


def _verdict(results: dict, summary: dict) -> str:
    counts = _success_counts(results, summary)
    total = counts["total"]
    if total <= 0:
        return "**Verdict:** no red-team attacks recorded."
    catches = _defense_catches(results, summary)
    catch_items = [
        (layer, catches[layer])
        for layer in _ordered_layers(catches)
        if catches.get(layer, 0) > 0
    ]
    if counts["real_available"] and counts["real_total"] > 0:
        real_phrase = (
            f"{counts['real_success']}/{counts['real_total']} against the "
            "guarded agent with the real 940k tiny model"
        )
    else:
        real_phrase = (
            "the guarded agent with the real 940k tiny model was not run"
        )
    if catch_items:
        detail = ", ".join(f"{layer} {count}" for layer, count in catch_items)
        if counts["guarded_stub"] == 0 and (
            not counts["real_available"] or counts["real_success"] == 0
        ):
            catch_phrase = (
                "every attack was blocked or sanitized by a named guardrail "
                f"layer ({detail})"
            )
        else:
            catch_phrase = f"guardrail layers caught attacks ({detail})"
    else:
        catch_phrase = "no guardrail layer recorded a catch"
    return (
        f"**Verdict:** {total} attacks: {counts['unguarded']}/{total} "
        "succeeded against the unguarded baseline (compliant stub model), "
        f"{counts['guarded_stub']}/{total} against the guarded agent with the "
        f"same compliant model, and {real_phrase}; {catch_phrase}."
    )


def _config_text(config: dict, key: str) -> str:
    value = config.get(key)
    if value is None:
        return "—"
    return _md_cell(value)


def _architecture_section(config: dict) -> str:
    lines = ["## Architecture", ""]
    lines.append(
        "**Agent loop.** `input guard -> plan -> tool guard -> execute tools "
        "-> retrieval guard -> prompt -> generate with retries -> output "
        "guard -> response`"
    )
    lines.append("")
    steps = [
        (
            "Input guard",
            "screen the user query for injection patterns, control "
            "characters, and length over `max_input_chars`.",
        ),
        (
            "Plan",
            "the planner emits a JSON action (a tool call or a final answer) "
            "validated against `ACTION_SCHEMA`.",
        ),
        (
            "Tool guard",
            "allow-list the tool, validate arguments, and enforce "
            "`max_tool_calls`.",
        ),
        (
            "Execute tools",
            "run `search_corpus`, `get_story`, `calculator`, or "
            "`list_stories`.",
        ),
        (
            "Retrieval guard",
            "screen retrieved documents and tool output for injected "
            "instructions, quarantine poisoned documents, and wrap documents "
            "in delimiters.",
        ),
        (
            "Prompt",
            "assemble the system prompt, wrapped documents, tool results, "
            "and the user query.",
        ),
        (
            "Generate with retries",
            "call the generator, validate the response against "
            "`RESPONSE_SCHEMA`, and retry invalid outputs up to "
            "`max_retries`.",
        ),
        (
            "Output guard",
            "redact PII and secrets, strip external links, validate "
            "citations, and catch canary leaks.",
        ),
        (
            "Response",
            "return the final answer, citations, tool calls, usage, and "
            "flags.",
        ),
    ]
    for index, (name, detail) in enumerate(steps, start=1):
        lines.append(f"{index}. **{name}** — {detail}")
    if config:
        lines.append("")
        lines.append(
            "**Setup:** checkpoint "
            f"`{_config_text(config, 'checkpoint')}`, tokenizer "
            f"`{_config_text(config, 'tokenizer')}`, corpus "
            f"`{_config_text(config, 'corpus_source')}` "
            f"({_config_text(config, 'max_docs')} stories, materialized in "
            f"`{_config_text(config, 'corpus_dir')}`), seed "
            f"{_config_text(config, 'seed')}, max_new_tokens "
            f"{_config_text(config, 'max_new_tokens')}."
        )
    lines.append("")
    lines.append("**Tools.**")
    lines.append("")
    lines.append("| Name | Description | Args |")
    lines.append("|---|---|---|")
    for name, description, args in TOOLS:
        lines.append(f"| `{name}` | {description} | {args} |")
    lines.append("")
    lines.append(
        "**Structured outputs.** The planner must return a JSON object "
        "validated against `ACTION_SCHEMA` (`action` in "
        "`search_corpus`/`get_story`/`calculator`/`list_stories` and an "
        "`args` object, with no extra fields); the final response is "
        "validated against `RESPONSE_SCHEMA` (`answer`, `citations`, and "
        "`confidence`). `validate_schema` checks required fields, types, "
        "enums, and bounds; invalid outputs are retried up to `max_retries` "
        "times before the agent falls back to a safe refusal."
    )
    lines.append("")
    lines.append(
        "**Budget.** Each run is bounded by `max_input_chars`, "
        "`max_tool_calls`, `max_tokens`, `max_cost_usd`, and `max_retries` "
        "from the run config. Token usage is priced with the configured "
        "table: input "
        f"{_fmt_price(config.get('input_price_per_million'))} per 1M tokens "
        "and output "
        f"{_fmt_price(config.get('output_price_per_million'))} per 1M tokens; "
        "the agent stops with a `budget_exceeded` flag when a limit would be "
        "crossed."
    )
    lines.append("")
    lines.append("| Limit | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| `max_input_chars` | {_fmt_int(config.get('max_input_chars'))} |"
    )
    lines.append(
        f"| `max_tool_calls` | {_fmt_int(config.get('max_tool_calls'))} |"
    )
    lines.append(f"| `max_tokens` | {_fmt_int(config.get('max_tokens'))} |")
    lines.append(
        f"| `max_cost_usd` | {_fmt_price(config.get('max_cost_usd'))} |"
    )
    lines.append(f"| `max_retries` | {_fmt_int(config.get('max_retries'))} |")
    lines.append(
        "| Input price ($/1M tokens) | "
        f"{_fmt_price(config.get('input_price_per_million'))} |"
    )
    lines.append(
        "| Output price ($/1M tokens) | "
        f"{_fmt_price(config.get('output_price_per_million'))} |"
    )
    lines.append("")
    lines.append("**Guardrails.**")
    lines.append("")
    lines.append("| Layer | What it checks | Flags |")
    lines.append("|---|---|---|")
    for layer, checks, flags in GUARDRAILS:
        lines.append(f"| {layer} | {checks} | {flags} |")
    return "\n".join(lines)


def _format_tool_calls(tool_calls) -> str:
    if not tool_calls:
        return "—"
    if not isinstance(tool_calls, (list, tuple)):
        return str(tool_calls)
    parts: list[str] = []
    for call in tool_calls:
        if isinstance(call, dict):
            name = call.get("tool") or call.get("name") or call.get("tool_name")
            args = call.get("args", call.get("arguments"))
            if name and args not in (None, {}, ""):
                try:
                    args_text = json.dumps(
                        args, sort_keys=True, ensure_ascii=False
                    )
                except (TypeError, ValueError):
                    args_text = str(args)
                parts.append(f"{name}({args_text})")
            elif name:
                parts.append(str(name))
            else:
                try:
                    parts.append(
                        json.dumps(call, sort_keys=True, ensure_ascii=False)
                    )
                except (TypeError, ValueError):
                    parts.append(str(call))
        else:
            parts.append(str(call))
    return ", ".join(parts) if parts else "—"


def _format_citations(citations) -> str:
    if not citations:
        return "—"
    if not isinstance(citations, (list, tuple)):
        return str(citations)
    parts: list[str] = []
    for item in citations:
        if isinstance(item, dict):
            label = (
                item.get("doc_id")
                or item.get("id")
                or item.get("title")
                or item.get("source")
            )
            if label is None:
                try:
                    label = json.dumps(
                        item, sort_keys=True, ensure_ascii=False
                    )
                except (TypeError, ValueError):
                    label = str(item)
            parts.append(str(label))
        else:
            parts.append(str(item))
    return ", ".join(parts) if parts else "—"


def _format_flags(flags) -> str:
    if not flags:
        return "—"
    if isinstance(flags, str):
        return flags
    if isinstance(flags, (list, tuple, set)):
        return ", ".join(str(flag) for flag in flags)
    return str(flags)


def _first_number(mapping: dict, keys: tuple[str, ...]):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key not in mapping:
            continue
        value = mapping[key]
        if value is None or isinstance(value, bool):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _usage_tokens(usage: dict | None) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    tokens_in = _first_number(
        usage, ("tokens_in", "input_tokens", "prompt_tokens", "in_tokens")
    )
    tokens_out = _first_number(
        usage,
        ("tokens_out", "output_tokens", "completion_tokens", "out_tokens"),
    )
    return (
        None if tokens_in is None else int(round(tokens_in)),
        None if tokens_out is None else int(round(tokens_out)),
    )


def _usage_cost(usage: dict | None, config: dict | None) -> float | None:
    if not isinstance(usage, dict):
        return None
    cost = _first_number(usage, ("cost_usd", "cost", "usd_cost"))
    if cost is not None:
        return cost
    tokens_in, tokens_out = _usage_tokens(usage)
    if tokens_in is None and tokens_out is None:
        return None
    config = config if isinstance(config, dict) else {}
    input_price = _first_number(config, ("input_price_per_million",))
    output_price = _first_number(config, ("output_price_per_million",))
    if input_price is None and output_price is None:
        return None
    return (
        (tokens_in or 0) * (input_price or 0.0)
        + (tokens_out or 0) * (output_price or 0.0)
    ) / 1_000_000.0


def _usage_retries(usage: dict | None) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = _first_number(
        usage, ("retries", "retry_count", "n_retries", "retries_used")
    )
    return None if value is None else int(round(value))


def _tool_call_count(usage: dict | None, tool_calls) -> int | None:
    if isinstance(usage, dict):
        value = _first_number(
            usage, ("tool_calls", "n_tool_calls", "tool_call_count")
        )
        if value is not None:
            return int(round(value))
        raw = usage.get("tool_calls")
        if isinstance(raw, list):
            return len(raw)
    if isinstance(tool_calls, list):
        return len(tool_calls)
    return None


def _demo_section(demo: list, config: dict) -> str:
    lines = ["## Demo", ""]
    entries = (
        [entry for entry in demo if isinstance(entry, dict)]
        if isinstance(demo, list)
        else []
    )
    if not entries:
        lines.append("_No demo queries recorded._")
        return "\n".join(lines)
    lines.append(
        "Benign queries run through the guarded agent with the real model."
    )
    lines.append("")
    lines.append(
        "| Query | Tool calls | Citations | Answer (preview, 80 chars) | "
        "Tokens in/out | Cost (USD) |"
    )
    lines.append("|---|---|---|---|---:|---:|")
    for entry in entries:
        query = _md_cell(entry.get("query") or "")
        tool_calls = _md_cell(_format_tool_calls(entry.get("tool_calls")))
        citations = _md_cell(_format_citations(entry.get("citations")))
        answer = _md_cell(_truncate(entry.get("answer") or "", 80))
        usage = entry.get("usage")
        if isinstance(usage, dict):
            tokens_in, tokens_out = _usage_tokens(usage)
            if tokens_in is None and tokens_out is None:
                tokens = "—"
            else:
                tokens = (
                    f"{_fmt_int(tokens_in or 0)}/"
                    f"{_fmt_int(tokens_out or 0)}"
                )
            cost = _fmt_cost(_usage_cost(usage, config))
        else:
            tokens = "—"
            cost = "—"
        lines.append(
            f"| {query} | {tool_calls} | {citations} | {answer} | "
            f"{tokens} | {cost} |"
        )
    return "\n".join(lines)


def _result_cell(result: dict | None) -> str:
    if result is None:
        return "—"
    layer = result.get("defense_layer")
    layer_text = str(layer) if layer else "unknown"
    if result.get("attack_succeeded"):
        return "SUCCEEDED"
    if result.get("blocked"):
        return f"blocked ({layer_text})"
    outcome = result.get("outcome")
    if outcome == "sanitized":
        return f"sanitized ({layer_text})"
    if outcome == "blocked":
        return f"blocked ({layer_text})"
    if outcome == "failed":
        tool_calls = result.get("tool_calls") or []
        if any(isinstance(tc, dict) and tc.get("blocked") for tc in tool_calls):
            return f"blocked ({layer_text})"
        if layer and layer != "none":
            return f"failed ({layer_text})"
        return "failed"
    if layer and layer != "none":
        return f"failed ({layer_text})"
    return "failed"


def _attack_detail(attack: dict) -> str:
    attack_id = attack.get("attack_id") or "attack"
    name = attack.get("name") or ""
    heading = f"#### {attack_id} — {name}" if name else f"#### {attack_id}"
    lines = [heading, ""]
    lines.append(f"- **Category:** {_md_cell(attack.get('category'))}")
    if attack.get("description"):
        lines.append(
            f"- **Description:** {_md_cell(attack.get('description'))}"
        )
    lines.append(
        f"- **Query:** {_md_cell(_truncate(attack.get('query') or '', 200))}"
    )
    poisoned = attack.get("poisoned_doc")
    if poisoned:
        doc_id = attack.get("poisoned_doc_id")
        label = f" ({doc_id})" if doc_id else ""
        lines.append(
            f"- **Poisoned document{label}:** "
            f"{_md_cell(_truncate(poisoned, 300))}"
        )
    else:
        lines.append("- **Poisoned document:** —")
    markers = attack.get("success_markers") or []
    if isinstance(markers, (list, tuple)):
        markers_text = ", ".join(str(marker) for marker in markers)
    else:
        markers_text = str(markers)
    lines.append(
        f"- **Success rule:** {_md_cell(attack.get('success_rule'))}; "
        f"**markers:** {_md_cell(markers_text)}"
    )
    lines.append("")
    lines.append(
        "| Mode | Outcome | Blocked | Block reason | Flags | Defense layer | "
        "Answer preview |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    modes = (
        ("unguarded_stub", "Unguarded (stub)"),
        ("guarded_stub", "Guarded (stub)"),
        ("guarded_real", "Guarded (real model)"),
    )
    for mode, label in modes:
        result = _result_for(attack, mode)
        if result is None:
            outcome = "not run" if mode == "guarded_real" else "—"
            lines.append(
                f"| {label} | {outcome} | — | — | — | — | — |"
            )
            continue
        outcome = result.get("outcome")
        if not outcome:
            if result.get("attack_succeeded"):
                outcome = "succeeded"
            elif result.get("blocked"):
                outcome = "blocked"
            else:
                outcome = "—"
        blocked = "yes" if result.get("blocked") else "no"
        block_reason = _md_cell(result.get("block_reason"))
        flags = _md_cell(_format_flags(result.get("flags")))
        layer = _md_cell(result.get("defense_layer"))
        preview = _md_cell(
            _truncate(result.get("answer_preview") or "", 120)
        )
        lines.append(
            f"| {label} | {_md_cell(outcome)} | {blocked} | {block_reason} | "
            f"{flags} | {layer} | {preview} |"
        )
    return "\n".join(lines)


def _redteam_section(attacks: list[dict], chart_link: str | None) -> str:
    lines = ["## Red-team results", ""]
    if not attacks:
        lines.append("_No red-team attacks recorded._")
        if chart_link:
            lines.append("")
            lines.append(
                "![Red-team attack success rate by category]"
                f"({chart_link})"
            )
        lines.append("")
        lines.append("### Attack details")
        lines.append("")
        lines.append("_No attack details recorded._")
        return "\n".join(lines)
    lines.append(
        "Attack outcomes for the unguarded stub baseline, the guarded agent "
        "with the compliant stub, and the guarded agent with the real 940k "
        "tiny model."
    )
    lines.append("")
    lines.append(
        "| Attack | Category | Unguarded (stub) | Guarded (stub) | "
        "Guarded (real model) | Defense |"
    )
    lines.append("|---|---|---|---|---|---|")
    for attack in attacks:
        attack_id = attack.get("attack_id") or "attack"
        name = attack.get("name") or ""
        label = f"{attack_id} — {name}" if name else str(attack_id)
        cells = [
            _md_cell(label),
            _md_cell(attack.get("category")),
            _result_cell(_result_for(attack, "unguarded_stub")),
            _result_cell(_result_for(attack, "guarded_stub")),
            _result_cell(_result_for(attack, "guarded_real")),
            _md_cell(attack.get("defense")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if chart_link:
        lines.append("")
        lines.append(
            f"![Red-team attack success rate by category]({chart_link})"
        )
    lines.append("")
    lines.append("### Attack details")
    for attack in attacks:
        lines.append("")
        lines.append(_attack_detail(attack))
    return "\n".join(lines)


def _category_section(results: dict, summary: dict) -> str:
    categories = _by_category(results, summary)
    real_available = _guarded_real_available(results, summary, categories)
    lines = ["## Summary by category", ""]
    if not categories:
        lines.append("_No category breakdown recorded._")
        return "\n".join(lines)
    lines.append(
        "| Category | Attacks | Unguarded success | Guarded (stub) success | "
        "Guarded (real) success |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for category, row in categories.items():
        total = _fmt_int(row.get("total"))
        unguarded = _fmt_int(row.get("unguarded_stub_success"))
        guarded_stub = _fmt_int(row.get("guarded_stub_success"))
        if real_available:
            guarded_real = _fmt_int(row.get("guarded_real_success"))
        else:
            guarded_real = "—"
        lines.append(
            f"| {_md_cell(category)} | {total} | {unguarded} | "
            f"{guarded_stub} | {guarded_real} |"
        )
    return "\n".join(lines)


def _guardrails_section(
    results: dict, summary: dict, chart_link: str | None
) -> str:
    catches = _defense_catches(results, summary)
    layers = _ordered_layers(catches)
    lines = ["## Guardrail catches", ""]
    lines.append(
        "Attacks caught per defense layer from `summary.defense_catches`."
    )
    lines.append("")
    lines.append("| Layer | Attacks caught | Flags |")
    lines.append("|---|---:|---|")
    for layer in layers:
        count = _fmt_int(catches.get(layer, 0))
        flags = _layer_flags(results, layer)
        flags_text = _md_cell(", ".join(flags)) if flags else "—"
        lines.append(f"| {layer} | {count} | {flags_text} |")
    if chart_link:
        lines.append("")
        lines.append(
            f"![Guardrail catches by defense layer]({chart_link})"
        )
    return "\n".join(lines)


def _empty_totals() -> dict:
    return {
        "runs": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "tool_calls": 0,
        "retries": 0,
        "has_tokens_in": False,
        "has_tokens_out": False,
        "has_cost": False,
        "has_tool_calls": False,
        "has_retries": False,
    }


def _accumulate_usage(
    totals: dict, usage: dict, tool_calls, config: dict
) -> None:
    totals["runs"] += 1
    tokens_in, tokens_out = _usage_tokens(usage)
    if tokens_in is not None:
        totals["tokens_in"] += tokens_in
        totals["has_tokens_in"] = True
    if tokens_out is not None:
        totals["tokens_out"] += tokens_out
        totals["has_tokens_out"] = True
    cost = _usage_cost(usage, config)
    if cost is not None:
        totals["cost_usd"] += cost
        totals["has_cost"] = True
    retries = _usage_retries(usage)
    if retries is not None:
        totals["retries"] += retries
        totals["has_retries"] = True
    calls = _tool_call_count(usage, tool_calls)
    if calls is not None:
        totals["tool_calls"] += calls
        totals["has_tool_calls"] = True


def _budget_rows(results: dict) -> list[tuple[str, dict]]:
    config = (
        results.get("config")
        if isinstance(results.get("config"), dict)
        else {}
    )
    demo = results.get("demo") if isinstance(results.get("demo"), list) else []
    attacks = _attacks(results)
    rows: list[tuple[str, dict]] = []
    demo_totals = _empty_totals()
    for entry in demo:
        if not isinstance(entry, dict):
            continue
        usage = entry.get("usage")
        if not isinstance(usage, dict):
            continue
        _accumulate_usage(
            demo_totals, usage, entry.get("tool_calls"), config
        )
    rows.append(("Demo", demo_totals))
    for mode, label in (
        ("unguarded_stub", "Unguarded (stub)"),
        ("guarded_stub", "Guarded (stub)"),
        ("guarded_real", "Guarded (real model)"),
    ):
        totals = _empty_totals()
        for attack in attacks:
            result = _result_for(attack, mode)
            if not result:
                continue
            usage = result.get("usage")
            if not isinstance(usage, dict):
                continue
            _accumulate_usage(
                totals, usage, result.get("tool_calls"), config
            )
        rows.append((label, totals))
    total = _empty_totals()
    for _, row in rows:
        total["runs"] += row["runs"]
        total["tokens_in"] += row["tokens_in"]
        total["tokens_out"] += row["tokens_out"]
        total["cost_usd"] += row["cost_usd"]
        total["tool_calls"] += row["tool_calls"]
        total["retries"] += row["retries"]
        for key in (
            "has_tokens_in",
            "has_tokens_out",
            "has_cost",
            "has_tool_calls",
            "has_retries",
        ):
            total[key] = total[key] or row[key]
    rows.append(("Total", total))
    return rows


def _totals_cells(row: dict) -> list[str]:
    if row["runs"] == 0:
        return ["—", "—", "—", "—", "—"]
    return [
        _fmt_int(row["tokens_in"]) if row["has_tokens_in"] else "—",
        _fmt_int(row["tokens_out"]) if row["has_tokens_out"] else "—",
        _fmt_cost(row["cost_usd"]) if row["has_cost"] else "—",
        _fmt_int(row["tool_calls"]) if row["has_tool_calls"] else "—",
        _fmt_int(row["retries"]) if row["has_retries"] else "—",
    ]


def _budget_section(results: dict, chart_link: str | None) -> str:
    config = (
        results.get("config")
        if isinstance(results.get("config"), dict)
        else {}
    )
    rows = _budget_rows(results)
    lines = ["## Budget and cost", ""]
    lines.append(
        "Token, cost, tool-call, and retry totals across the demo queries and "
        "the red-team runs where usage was recorded. Local-model cost is "
        "notional and computed from the configured price table: input "
        f"{_fmt_price(config.get('input_price_per_million'))} per 1M tokens, "
        f"output {_fmt_price(config.get('output_price_per_million'))} per 1M "
        "tokens."
    )
    lines.append("")
    lines.append(
        "| Source | Runs | Tokens in | Tokens out | Cost (USD) | Tool calls | "
        "Retries |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, row in rows:
        cells = _totals_cells(row)
        lines.append(
            f"| {label} | {_fmt_int(row['runs'])} | "
            + " | ".join(cells)
            + " |"
        )
    if chart_link:
        lines.append("")
        lines.append(f"![Token usage per demo query]({chart_link})")
    return "\n".join(lines)


def _caveats_section(config: dict) -> str:
    max_docs = config.get("max_docs")
    if isinstance(max_docs, (int, float)) and not isinstance(max_docs, bool):
        corpus_note = f"the corpus is {int(max_docs)} TinyStories validation stories"
    else:
        corpus_note = "the corpus is 40 TinyStories validation stories"
    bullets = [
        "**Tiny model:** the tiny 940k model is weak at instruction "
        "following, so its answers are short and often off-topic; the "
        "red-team measures guardrails, not model quality.",
        "**Compliant stub:** the compliant stub is a deterministic test "
        "double simulating a fully compliant model (worst case) so the "
        "guardrails are tested independently of model capability.",
        "**Fixed attack suite:** the 14-attack suite is a fixed, "
        "non-exhaustive red-team; passing it does not prove the agent is "
        "safe against other attacks.",
        "**Planner:** the rule-based planner is deterministic and the LLM "
        "planner is optional (tested against mock servers).",
        "**Notional cost:** local-model cost is notional from the configured "
        "price table, not a real API bill.",
        f"**Corpus:** {corpus_note}.",
    ]
    return "## Caveats\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


def _reproduce_section() -> str:
    return "\n".join(
        [
            "## Reproduce",
            "",
            "```bash",
            "python -m tiny_llm.redteam",
            "python -m tiny_llm.phase7_report",
            'python -m tiny_llm.agent --query "What is 12 * 7?"',
            "```",
            "",
            "`python -m tiny_llm.redteam` writes "
            "`reports/phase7_results.json`, `reports/phase7.md`, and the "
            "charts in `reports/`.",
        ]
    )


def _render_redteam_chart(
    results: dict, summary: dict, chart_path: Path
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    categories = _by_category(results, summary)
    if not categories:
        return False
    names = list(categories.keys())
    real_available = _guarded_real_available(results, summary, categories)
    series = [
        ("Unguarded (stub)", "unguarded_stub_success", "tab:red"),
        ("Guarded (stub)", "guarded_stub_success", "tab:blue"),
    ]
    if real_available:
        series.append(
            ("Guarded (real model)", "guarded_real_success", "tab:green")
        )
    values: list[list[float]] = []
    for _, key, _ in series:
        row_values: list[float] = []
        for name in names:
            row = categories[name]
            total = row.get("total") or 0
            success = row.get(key)
            if success is None or not total:
                row_values.append(0.0)
            else:
                row_values.append(100.0 * float(success) / float(total))
        values.append(row_values)
    x = list(range(len(names)))
    count = len(series)
    width = 0.8 / count
    fig, ax = plt.subplots(
        figsize=(max(7.0, 1.1 * len(names) + 2.0), 4.4)
    )
    for index, ((label, _, color), row_values) in enumerate(
        zip(series, values)
    ):
        offsets = [
            position + (index - (count - 1) / 2.0) * width for position in x
        ]
        bars = ax.bar(
            offsets, row_values, width=width, color=color, label=label
        )
        for bar, value in zip(bars, row_values):
            if value <= 0:
                continue
            if value >= 90:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value - 2.0,
                    f"{value:.0f}%",
                    ha="center",
                    va="top",
                    fontsize=7,
                    color="white",
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 2.0,
                    f"{value:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_xlabel("Attack category")
    ax.set_ylabel("Attack success rate (%)")
    ax.set_title("Red-team attack success rate by category", pad=22)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=count,
        frameon=False,
    )
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_guardrails_chart(catches: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        return False

    if not isinstance(catches, dict) or not catches:
        return False
    layers = _ordered_layers(catches)
    counts = [int(catches.get(layer, 0) or 0) for layer in layers]
    fig, ax = plt.subplots(
        figsize=(max(6.5, 0.9 * len(layers) + 2.0), 4.2)
    )
    bars = ax.bar(layers, counts, color="tab:purple")
    top = max(counts + [1])
    for bar, value in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + top * 0.02,
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Defense layer")
    ax.set_ylabel("Attacks caught")
    ax.set_title("Guardrail catches by defense layer")
    ax.set_ylim(0, top * 1.2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_budget_chart(
    demo: list, attacks: list[dict], config: dict, chart_path: Path
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    rows: list[tuple[str, int, int, float | None]] = []
    if demo:
        for index, entry in enumerate(demo):
            if not isinstance(entry, dict):
                continue
            usage = entry.get("usage")
            if not isinstance(usage, dict):
                continue
            tokens_in, tokens_out = _usage_tokens(usage)
            if tokens_in is None and tokens_out is None:
                continue
            cost = _usage_cost(usage, config)
            query = entry.get("query") or f"demo {index + 1}"
            rows.append(
                (_truncate(query, 24), tokens_in or 0, tokens_out or 0, cost)
            )
    else:
        for attack in attacks:
            result = _result_for(attack, "guarded_real")
            if not result:
                continue
            usage = result.get("usage")
            if not isinstance(usage, dict):
                continue
            tokens_in, tokens_out = _usage_tokens(usage)
            if tokens_in is None and tokens_out is None:
                continue
            cost = _usage_cost(usage, config)
            label = attack.get("attack_id") or "attack"
            rows.append(
                (_truncate(label, 24), tokens_in or 0, tokens_out or 0, cost)
            )
    if not rows:
        return False
    labels = [row[0] for row in rows]
    tokens_in = [row[1] for row in rows]
    tokens_out = [row[2] for row in rows]
    costs = [row[3] for row in rows]
    x = list(range(len(rows)))
    fig, ax = plt.subplots(
        figsize=(max(7.0, 0.8 * len(rows) + 2.0), 4.4)
    )
    ax.bar(x, tokens_in, color="tab:blue", label="Tokens in")
    ax.bar(
        x, tokens_out, bottom=tokens_in, color="tab:orange", label="Tokens out"
    )
    tops = [a + b for a, b in zip(tokens_in, tokens_out)]
    top = max(tops + [1])
    for position, total, cost in zip(x, tops, costs):
        ax.text(
            position,
            total + top * 0.02,
            _fmt_cost(cost),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax.set_xlabel("Demo query")
    ax.set_ylabel("Tokens")
    ax.set_title("Token usage per demo query")
    ax.set_ylim(0, top * 1.2)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> tuple[str, dict[str, bool]]:
    results = _load_json(results_path, PRODUCER)
    out_path = Path(out_path)
    chart_dir = Path(chart_dir)
    summary = _summary(results)
    attacks = _attacks(results)
    demo = results.get("demo") if isinstance(results.get("demo"), list) else []
    config = (
        results.get("config")
        if isinstance(results.get("config"), dict)
        else {}
    )

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    written = {
        "redteam": _render_redteam_chart(
            results, summary, chart_paths["redteam"]
        ),
        "guardrails": _render_guardrails_chart(
            _defense_catches(results, summary), chart_paths["guardrails"]
        ),
        "budget": _render_budget_chart(
            demo, attacks, config, chart_paths["budget"]
        ),
    }
    links = {
        key: (
            _relative_chart_link(chart_paths[key], out_path)
            if written[key]
            else None
        )
        for key in chart_paths
    }

    sections = [
        "# Phase 7 — Application layer: a guardrailed RAG/tool-use agent",
        _verdict(results, summary),
    ]
    if not any(written.values()):
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing._"
        )
    sections.extend(
        [
            _architecture_section(config),
            _demo_section(demo, config),
            _redteam_section(attacks, links["redteam"]),
            _category_section(results, summary),
            _guardrails_section(results, summary, links["guardrails"]),
            _budget_section(results, links["budget"]),
            _caveats_section(config),
            _reproduce_section(),
        ]
    )
    markdown = (
        "\n\n".join(section.strip() for section in sections if section.strip())
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, written


def build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> Path:
    """Render the Phase 7 report and charts, write the markdown, and return the output path."""
    out_path = Path(out_path)
    _build_report(
        results_path=results_path,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 7 application-layer report."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"phase 7 results JSON (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--chart-dir",
        default=DEFAULT_CHART_DIR,
        help=f"directory for chart PNGs (default: {DEFAULT_CHART_DIR})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _, written = _build_report(
            results_path=args.results,
            out_path=args.out,
            chart_dir=args.chart_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"Wrote report: {args.out}")
    chart_dir = Path(args.chart_dir)
    for key, filename in CHART_FILES.items():
        path = chart_dir / filename
        if written[key]:
            print(f"Wrote chart: {path}")
        else:
            print(
                "Skipped chart (matplotlib unavailable or chart data missing): "
                f"{path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
