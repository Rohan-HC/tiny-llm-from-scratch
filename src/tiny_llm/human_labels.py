"""Human annotation workflow and judge-vs-human alignment for Phase 11.

The Phase 10 audit asks for 48 human labels, kappa/precision/recall, and
judge alignment. Human labels cannot be fabricated, so this module provides
the complete workflow:

- :func:`export_annotation_sheet` writes the 48 Phase 10 generations in a
  randomized fixed-seed blind order (no judge scores) to a self-contained
  HTML annotation tool (keyboard 1-5, progress, localStorage, JSONL/CSV
  download), a CSV template, and a JSONL template.
- :func:`load_annotations` imports labels from JSONL/CSV with annotator ids,
  skipping missing/invalid scores and ignoring model drafts.
- :func:`compute_iaa` computes pairwise Cohen's kappa, quadratic-weighted
  kappa, percent agreement, and Krippendorff's alpha (ordinal and nominal).
- :func:`adjudicate_labels` computes mean/majority scores and a disagreement
  list.
- :func:`judge_vs_human_metrics` computes kappa, QWK, precision, recall, F1,
  Pearson, Spearman, MAD, within-one, and ECE/Brier for each judge.
- :func:`generate_annotation_draft` writes qwen3:4b suggestions marked
  ``source="model_draft"`` and ``confirmed=false`` (never human labels).
- :func:`run_human_label_pipeline` runs the whole workflow and writes
  ``reports/phase11_human_labels_results.json``. With 0/48 human labels it
  reports ``human_labels_pending=48``, ``human_metrics=null``, ``iaa=null``,
  and silver-standard metrics against qwen3:4b labels plus model-model
  agreement (0.5B vs 1.7B vs 4B).
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
import random
from pathlib import Path

__all__ = [
    "DEFAULT_PHASE10_RESULTS",
    "DEFAULT_PHASE11_RESULTS",
    "DEFAULT_HTML",
    "DEFAULT_CSV",
    "DEFAULT_JSONL",
    "DEFAULT_DRAFT",
    "DEFAULT_RESULTS",
    "DEFAULT_SEED",
    "DEFAULT_PASS_THRESHOLD",
    "DEFAULT_JUDGE_MODELS",
    "load_items_from_phase10",
    "blind_order",
    "render_annotation_html",
    "export_annotation_sheet",
    "load_annotations",
    "krippendorff_alpha",
    "compute_iaa",
    "adjudicate_labels",
    "judge_vs_human_metrics",
    "model_model_agreement",
    "silver_standard_metrics",
    "generate_annotation_draft",
    "run_human_label_pipeline",
    "build_parser",
    "main",
]

DEFAULT_PHASE10_RESULTS = "reports/phase10_judge_results.json"
DEFAULT_PHASE11_RESULTS = "reports/phase11_judge_results.json"
DEFAULT_HTML = "reports/phase11_annotation_sheet.html"
DEFAULT_CSV = "reports/phase11_annotation_sheet.csv"
DEFAULT_JSONL = "reports/phase11_annotation_sheet.jsonl"
DEFAULT_DRAFT = "reports/phase11_annotation_draft.jsonl"
DEFAULT_RESULTS = "reports/phase11_human_labels_results.json"
DEFAULT_SEED = 1337
DEFAULT_PASS_THRESHOLD = 3.0
DEFAULT_JUDGE_MODELS = ("qwen2.5-0.5b", "qwen3:1.7b", "qwen3:4b")
DEFAULT_REFERENCE_MODEL = "qwen3:4b"

_MODEL_DRAFT_SOURCES = frozenset(
    {"model_draft", "model", "silver", "silver_standard", "llm", "judge"}
)


def _write_json(path: str | Path, payload: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_jsonl(path: str | Path, records: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record, ensure_ascii=False) for record in records
    ]
    output.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )


def load_items_from_phase10(
    phase10_results_path: str | Path = DEFAULT_PHASE10_RESULTS,
) -> list[dict]:
    """Load the 48 blind-able items (id, prompt, continuation) from Phase 10."""
    payload = json.loads(
        Path(phase10_results_path).read_text(encoding="utf-8")
    )
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(
            f"no samples found in {phase10_results_path}"
        )
    items: list[dict] = []
    for index, sample in enumerate(samples, start=1):
        items.append(
            {
                "id": str(sample.get("id") or f"gen_{index:03d}"),
                "prompt": str(sample.get("prompt") or ""),
                "continuation": str(sample.get("continuation") or ""),
            }
        )
    return items


def blind_order(
    items: list[dict], seed: int = DEFAULT_SEED
) -> list[dict]:
    """Return items in a deterministic randomized order without scores."""
    shuffled = [dict(item) for item in items]
    random.Random(int(seed)).shuffle(shuffled)
    return [
        {
            "order": index,
            "id": str(item["id"]),
            "prompt": str(item["prompt"]),
            "continuation": str(item["continuation"]),
        }
        for index, item in enumerate(shuffled, start=1)
    ]


def _load_draft_suggestions(
    draft_path: str | Path | None,
) -> dict[str, dict]:
    if draft_path is None:
        return {}
    path = Path(draft_path)
    if not path.exists():
        return {}
    suggestions: dict[str, dict] = {}
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("["):
        try:
            records = json.loads(stripped)
        except json.JSONDecodeError:
            records = []
    else:
        records = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    for record in records:
        if not isinstance(record, dict):
            continue
        item_id = record.get("id")
        if item_id is None:
            continue
        suggestions[str(item_id)] = {
            "suggested_score": record.get("suggested_score"),
            "suggested_passed": record.get("suggested_passed"),
            "suggested_reasoning": record.get(
                "suggested_reasoning", ""
            ),
            "model": record.get("model", "qwen3:4b"),
            "source": "model_draft",
            "confirmed": False,
        }
    return suggestions


def _json_for_script(value) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 11 Human Annotation Sheet</title>
<style>
  :root {
    --bg: #f5f7fb;
    --card: #ffffff;
    --ink: #172033;
    --muted: #5b677d;
    --line: #d9e0ec;
    --accent: #2457d6;
    --accent-ink: #ffffff;
    --warn: #9a5b00;
    --warn-bg: #fff4df;
    --ok: #1c7c4a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
      Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }
  header {
    padding: 24px 20px 8px;
    max-width: 980px;
    margin: 0 auto;
  }
  h1 { margin: 0 0 6px; font-size: 1.55rem; }
  .subtitle { margin: 0; color: var(--muted); }
  main {
    max-width: 980px;
    margin: 0 auto;
    padding: 12px 20px 48px;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 14px 22px;
    align-items: center;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .toolbar label { font-size: 0.9rem; color: var(--muted); }
  .toolbar input[type="text"] {
    margin-left: 6px;
    padding: 6px 9px;
    border: 1px solid var(--line);
    border-radius: 7px;
    font-size: 0.95rem;
    width: 150px;
  }
  .progress-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1 1 240px;
  }
  .progress-bar {
    flex: 1;
    height: 10px;
    background: #e6ebf5;
    border-radius: 999px;
    overflow: hidden;
    min-width: 120px;
  }
  #progress-fill {
    height: 100%;
    width: 0%;
    background: var(--accent);
    transition: width 0.15s ease;
  }
  #progress-text {
    font-size: 0.88rem;
    color: var(--muted);
    white-space: nowrap;
  }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    font: inherit;
    cursor: pointer;
    border-radius: 8px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: var(--accent-ink);
    padding: 8px 13px;
  }
  button:hover { filter: brightness(1.05); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.secondary {
    background: var(--card);
    color: var(--accent);
  }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 1px 2px rgba(20, 30, 60, 0.04);
  }
  .item-meta {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    color: var(--muted);
    font-size: 0.88rem;
    margin-bottom: 12px;
  }
  .prompt-block, .continuation-block { margin-bottom: 16px; }
  h2 {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin: 0 0 6px;
  }
  .prompt-block p, .continuation-block p {
    margin: 0;
    padding: 12px 14px;
    background: #f8faff;
    border: 1px solid var(--line);
    border-radius: 9px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .score-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    margin: 18px 0 14px;
  }
  .score-btn {
    background: var(--card);
    color: var(--ink);
    border: 1px solid var(--line);
    padding: 10px 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 2px;
    font-weight: 700;
    font-size: 1.1rem;
  }
  .score-btn span {
    font-weight: 400;
    font-size: 0.72rem;
    color: var(--muted);
  }
  .score-btn.selected {
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-ink);
  }
  .score-btn.selected span { color: #e8efff; }
  .notes-label {
    display: block;
    font-size: 0.88rem;
    color: var(--muted);
    margin-bottom: 14px;
  }
  textarea {
    display: block;
    width: 100%;
    margin-top: 6px;
    padding: 9px 11px;
    border: 1px solid var(--line);
    border-radius: 8px;
    font: inherit;
    resize: vertical;
  }
  .suggestion-area { margin: 4px 0 14px; }
  #suggestion-box {
    margin-top: 10px;
    padding: 11px 13px;
    background: var(--warn-bg);
    border: 1px solid #f0cf94;
    border-radius: 9px;
    color: var(--warn);
    font-size: 0.9rem;
  }
  .nav-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .hint {
    color: var(--muted);
    font-size: 0.86rem;
    margin-top: 14px;
  }
  @media (max-width: 620px) {
    .score-row { grid-template-columns: repeat(5, 1fr); }
    .score-btn { font-size: 1rem; padding: 9px 2px; }
    .score-btn span { display: none; }
  }
</style>
</head>
<body>
<header>
  <h1>Phase 11 Human Annotation Sheet</h1>
  <p class="subtitle">__N_ITEMS__ blind story continuations in randomized
  order (seed __SEED__). Score each continuation from 1 (poor) to 5
  (excellent). No judge scores are shown.</p>
</header>
<main>
  <section class="toolbar">
    <label>Annotator ID
      <input id="annotator-id" type="text" placeholder="e.g. rohan"
        autocomplete="off">
    </label>
    <div class="progress-wrap">
      <div class="progress-bar"><div id="progress-fill"></div></div>
      <span id="progress-text">0 / __N_ITEMS__ labeled</span>
    </div>
    <div class="actions">
      <button id="download-json" type="button">Download JSONL</button>
      <button id="download-csv" type="button">Download CSV</button>
      <button id="reset" type="button" class="secondary">Reset</button>
    </div>
  </section>

  <section class="card" id="item-card">
    <div class="item-meta">
      <span id="item-position">Item 1 of __N_ITEMS__</span>
      <span id="item-id"></span>
    </div>
    <div class="prompt-block">
      <h2>Prompt</h2>
      <p id="prompt-text"></p>
    </div>
    <div class="continuation-block">
      <h2>Continuation</h2>
      <p id="continuation-text"></p>
    </div>
    <div class="score-row" id="score-row" role="group"
      aria-label="Score from 1 to 5">
      <button class="score-btn" type="button" data-score="1">1<span>Poor</span></button>
      <button class="score-btn" type="button" data-score="2">2<span>Weak</span></button>
      <button class="score-btn" type="button" data-score="3">3<span>Fair</span></button>
      <button class="score-btn" type="button" data-score="4">4<span>Good</span></button>
      <button class="score-btn" type="button" data-score="5">5<span>Excellent</span></button>
    </div>
    <label class="notes-label">Notes (optional)
      <textarea id="notes" rows="3"
        placeholder="Short note about the continuation"></textarea>
    </label>
    <div class="suggestion-area" id="suggestion-area" hidden>
      <button id="reveal-suggestion" type="button" class="secondary">
        Reveal model suggestion (may bias your label)
      </button>
      <div id="suggestion-box" hidden></div>
    </div>
    <div class="nav-row">
      <button id="prev" type="button">← Previous</button>
      <button id="clear" type="button" class="secondary">Clear score (Backspace)</button>
      <button id="next" type="button">Next →</button>
    </div>
  </section>
  <p class="hint">Keyboard: 1-5 to score, ←/→ to navigate, Backspace to clear.
  Labels are saved in this browser's localStorage; download JSONL/CSV when
  done. Model suggestions (if present) are drafts, NOT human labels, and are
  hidden until you reveal them.</p>
</main>
<script>
const ITEMS = __ITEMS_JSON__;
const SUGGESTIONS = __SUGGESTIONS_JSON__;
const STORAGE_KEY = "phase11_annotation_v1";
const N_ITEMS = ITEMS.length;

let state = { annotator_id: "", current: 0, labels: {} };
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object") {
      state.annotator_id = typeof parsed.annotator_id === "string"
        ? parsed.annotator_id : "";
      state.current = Number.isInteger(parsed.current)
        ? parsed.current : 0;
      state.labels = parsed.labels && typeof parsed.labels === "object"
        ? parsed.labels : {};
    }
  }
} catch (err) {
  state = { annotator_id: "", current: 0, labels: {} };
}
if (state.current < 0 || state.current >= N_ITEMS) state.current = 0;

const el = (id) => document.getElementById(id);
const annotatorInput = el("annotator-id");
const progressFill = el("progress-fill");
const progressText = el("progress-text");
const itemPosition = el("item-position");
const itemId = el("item-id");
const promptText = el("prompt-text");
const continuationText = el("continuation-text");
const notesInput = el("notes");
const scoreButtons = Array.from(document.querySelectorAll(".score-btn"));
const suggestionArea = el("suggestion-area");
const revealSuggestion = el("reveal-suggestion");
const suggestionBox = el("suggestion-box");
const prevButton = el("prev");
const nextButton = el("next");
const clearButton = el("clear");

function currentItem() { return ITEMS[state.current]; }

function labelFor(itemIdValue) {
  const existing = state.labels[itemIdValue];
  if (existing && typeof existing === "object") {
    return {
      score: typeof existing.score === "number" ? existing.score : null,
      notes: typeof existing.notes === "string" ? existing.notes : "",
      suggestion_revealed: Boolean(existing.suggestion_revealed),
      updated_at: existing.updated_at || null,
    };
  }
  return { score: null, notes: "", suggestion_revealed: false,
    updated_at: null };
}

function ensureLabel(itemIdValue) {
  if (!state.labels[itemIdValue]) {
    state.labels[itemIdValue] = labelFor(itemIdValue);
  }
  return state.labels[itemIdValue];
}

function save() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (err) {
    console.warn("localStorage save failed", err);
  }
}

function labeledCount() {
  return ITEMS.reduce((count, item) => {
    const label = state.labels[item.id];
    return count + (label && typeof label.score === "number" ? 1 : 0);
  }, 0);
}

function render() {
  const item = currentItem();
  const label = labelFor(item.id);
  annotatorInput.value = state.annotator_id;
  itemPosition.textContent = `Item ${state.current + 1} of ${N_ITEMS}`;
  itemId.textContent = item.id;
  promptText.textContent = item.prompt;
  continuationText.textContent = item.continuation;
  notesInput.value = label.notes;
  scoreButtons.forEach((button) => {
    const value = Number(button.dataset.score);
    button.classList.toggle("selected", label.score === value);
    button.setAttribute("aria-pressed",
      label.score === value ? "true" : "false");
  });
  const count = labeledCount();
  progressFill.style.width = `${N_ITEMS ? (100 * count / N_ITEMS) : 0}%`;
  progressText.textContent = `${count} / ${N_ITEMS} labeled`;
  prevButton.disabled = state.current === 0;
  nextButton.disabled = state.current >= N_ITEMS - 1;
  const suggestion = SUGGESTIONS[item.id];
  if (suggestion) {
    suggestionArea.hidden = false;
    suggestionBox.hidden = !label.suggestion_revealed;
    if (label.suggestion_revealed) {
      const scoreText = suggestion.suggested_score === null ||
        suggestion.suggested_score === undefined
        ? "n/a" : suggestion.suggested_score;
      suggestionBox.textContent =
        `Model draft (${suggestion.model || "qwen3:4b"}, NOT human): ` +
        `suggested score ${scoreText}. ` +
        (suggestion.suggested_reasoning || "");
    }
  } else {
    suggestionArea.hidden = true;
    suggestionBox.hidden = true;
  }
}

function setScore(score) {
  const item = currentItem();
  const label = ensureLabel(item.id);
  label.score = score;
  label.updated_at = new Date().toISOString();
  save();
  render();
}

function clearScore() {
  const item = currentItem();
  const label = ensureLabel(item.id);
  label.score = null;
  label.updated_at = new Date().toISOString();
  save();
  render();
}

function go(delta) {
  const next = state.current + delta;
  if (next >= 0 && next < N_ITEMS) {
    state.current = next;
    save();
    render();
  }
}

function csvEscape(value) {
  const text = value === null || value === undefined ? "" : String(value);
  if (/[",\\n\\r]/.test(text)) {
    return '"' + text.replace(/"/g, '""') + '"';
  }
  return text;
}

function exportRecords() {
  return ITEMS.map((item) => {
    const label = labelFor(item.id);
    const suggestion = SUGGESTIONS[item.id] || null;
    return {
      order: item.order,
      id: item.id,
      annotator_id: state.annotator_id || "anonymous",
      human_score: label.score,
      human_notes: label.notes,
      source: "human",
      confirmed: typeof label.score === "number",
      model_suggestion: suggestion ? {
        suggested_score: suggestion.suggested_score,
        model: suggestion.model || "qwen3:4b",
        source: "model_draft",
        confirmed: false,
      } : null,
      timestamp: label.updated_at,
    };
  });
}

function download(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadJSONL() {
  const records = exportRecords();
  const lines = records.map((record) => JSON.stringify(record));
  const suffix = (state.annotator_id || "anonymous")
    .replace(/[^A-Za-z0-9_-]+/g, "_");
  download(`phase11_human_labels_${suffix}.jsonl`,
    lines.join("\\n") + "\\n", "application/x-ndjson");
}

function downloadCSV() {
  const records = exportRecords();
  const header = ["order", "id", "annotator_id", "human_score",
    "human_notes", "source", "confirmed", "timestamp"];
  const rows = [header.join(",")];
  for (const record of records) {
    rows.push([
      record.order,
      record.id,
      record.annotator_id,
      record.human_score === null ? "" : record.human_score,
      record.human_notes,
      record.source,
      record.confirmed ? "true" : "false",
      record.timestamp || "",
    ].map(csvEscape).join(","));
  }
  const suffix = (state.annotator_id || "anonymous")
    .replace(/[^A-Za-z0-9_-]+/g, "_");
  download(`phase11_human_labels_${suffix}.csv`,
    rows.join("\\n") + "\\n", "text/csv");
}

scoreButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setScore(Number(button.dataset.score));
  });
});
prevButton.addEventListener("click", () => go(-1));
nextButton.addEventListener("click", () => go(1));
clearButton.addEventListener("click", clearScore);
annotatorInput.addEventListener("input", () => {
  state.annotator_id = annotatorInput.value;
  save();
});
notesInput.addEventListener("input", () => {
  const item = currentItem();
  const label = ensureLabel(item.id);
  label.notes = notesInput.value;
  label.updated_at = new Date().toISOString();
  save();
});
revealSuggestion.addEventListener("click", () => {
  const item = currentItem();
  const label = ensureLabel(item.id);
  label.suggestion_revealed = true;
  save();
  render();
});
el("download-json").addEventListener("click", downloadJSONL);
el("download-csv").addEventListener("click", downloadCSV);
el("reset").addEventListener("click", () => {
  if (window.confirm("Clear all saved labels in this browser?")) {
    state.labels = {};
    save();
    render();
  }
});
document.addEventListener("keydown", (event) => {
  const target = event.target;
  if (target && (target.tagName === "INPUT" ||
      target.tagName === "TEXTAREA")) {
    return;
  }
  if (event.key >= "1" && event.key <= "5") {
    setScore(Number(event.key));
    event.preventDefault();
  } else if (event.key === "ArrowLeft") {
    go(-1);
    event.preventDefault();
  } else if (event.key === "ArrowRight") {
    go(1);
    event.preventDefault();
  } else if (event.key === "Backspace" || event.key === "Delete") {
    clearScore();
    event.preventDefault();
  }
});
render();
</script>
</body>
</html>
"""


def render_annotation_html(
    items: list[dict],
    suggestions: dict[str, dict] | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> str:
    """Render the self-contained HTML annotation tool."""
    suggestions = suggestions or {}
    return (
        _HTML_TEMPLATE.replace("__N_ITEMS__", str(len(items)))
        .replace("__SEED__", str(int(seed)))
        .replace("__ITEMS_JSON__", _json_for_script(items))
        .replace("__SUGGESTIONS_JSON__", _json_for_script(suggestions))
    )


def export_annotation_sheet(
    phase10_results_path: str | Path = DEFAULT_PHASE10_RESULTS,
    html_path: str | Path = DEFAULT_HTML,
    csv_path: str | Path = DEFAULT_CSV,
    jsonl_path: str | Path = DEFAULT_JSONL,
    *,
    seed: int = DEFAULT_SEED,
    draft_path: str | Path | None = None,
    items: list[dict] | None = None,
) -> dict:
    """Export the blind annotation sheet to HTML, CSV, and JSONL."""
    if items is None:
        items = load_items_from_phase10(phase10_results_path)
    ordered = blind_order(items, seed)
    suggestions = _load_draft_suggestions(draft_path)

    csv_output = Path(csv_path)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "order",
            "id",
            "prompt",
            "continuation",
            "human_score",
            "human_notes",
            "annotator_id",
        ]
    )
    for item in ordered:
        writer.writerow(
            [
                item["order"],
                item["id"],
                item["prompt"],
                item["continuation"],
                "",
                "",
                "",
            ]
        )
    csv_output.write_text(buffer.getvalue(), encoding="utf-8")

    _write_jsonl(jsonl_path, ordered)

    html_output = Path(html_path)
    html_output.parent.mkdir(parents=True, exist_ok=True)
    html_output.write_text(
        render_annotation_html(ordered, suggestions, seed=seed),
        encoding="utf-8",
    )
    return {
        "n_items": len(ordered),
        "seed": int(seed),
        "order": [item["id"] for item in ordered],
        "html_path": str(html_path),
        "csv_path": str(csv_path),
        "jsonl_path": str(jsonl_path),
        "draft_path": (
            str(draft_path) if draft_path is not None else None
        ),
        "suggestions_embedded": len(suggestions),
        "blind": True,
    }


def _parse_bool_flag(value, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "pass", "passed"}:
        return True
    if text in {"false", "0", "no", "n", "fail", "failed"}:
        return False
    return default


def _parse_score_value(value) -> tuple[float | None, bool]:
    """Return ``(score, was_blank)``; invalid scores return ``(None, False)``."""
    if value is None:
        return None, True
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None, False
        if 1.0 <= numeric <= 5.0:
            return numeric, False
        return None, False
    text = str(value).strip()
    if not text:
        return None, True
    try:
        numeric = float(text)
    except ValueError:
        return None, False
    if not math.isfinite(numeric):
        return None, False
    if 1.0 <= numeric <= 5.0:
        return numeric, False
    return None, False


def _read_annotation_file(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    stripped = text.strip()
    if not stripped:
        return []
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        return [dict(row) for row in reader]
    if suffix in {".jsonl", ".ndjson"} or not stripped.startswith("["):
        records: list[dict] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        if records or suffix in {".jsonl", ".ndjson"}:
            return records
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []


def load_annotations(
    paths: str | Path | list[str | Path] | tuple[str | Path, ...] | None,
) -> dict:
    """Load human labels from JSONL/CSV files, ignoring model drafts.

    Returns a dict with ``human_labels`` (valid, confirmed, non-draft
    records), ``model_drafts`` (records marked ``source="model_draft"`` or
    ``confirmed=false``), ``missing_score_rows``, ``invalid_score_rows``,
    ``duplicates``, and ``files``. Missing or blank scores are skipped
    gracefully.
    """
    if paths is None:
        path_list: list[Path] = []
    elif isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(path) for path in paths]

    human_labels: list[dict] = []
    model_drafts: list[dict] = []
    missing_score_rows: list[dict] = []
    invalid_score_rows: list[dict] = []
    duplicates: list[dict] = []
    seen: dict[tuple[str, str], int] = {}
    files: list[str] = []

    for path in path_list:
        if not path.exists():
            continue
        files.append(str(path))
        for row_index, row in enumerate(
            _read_annotation_file(path), start=1
        ):
            item_id = (
                row.get("id")
                or row.get("item_id")
                or row.get("item")
            )
            if item_id is None or str(item_id).strip() == "":
                continue
            item_id = str(item_id).strip()
            annotator = (
                row.get("annotator_id")
                or row.get("annotator")
                or row.get("rater")
                or "anonymous"
            )
            annotator = str(annotator).strip() or "anonymous"
            source = str(row.get("source") or "human").strip().lower()
            confirmed = _parse_bool_flag(
                row.get("confirmed"),
                default=source not in _MODEL_DRAFT_SOURCES,
            )
            raw_score = row.get("human_score")
            if raw_score is None or str(raw_score).strip() == "":
                raw_score = row.get("score")
            if raw_score is None or str(raw_score).strip() == "":
                raw_score = row.get("suggested_score")
                if raw_score is not None and source not in _MODEL_DRAFT_SOURCES:
                    # A suggested_score without a draft source is not human.
                    source = "model_draft"
                    confirmed = False
            score, was_blank = _parse_score_value(raw_score)
            notes = (
                row.get("human_notes")
                or row.get("notes")
                or row.get("note")
                or ""
            )
            record = {
                "id": item_id,
                "annotator_id": annotator,
                "human_score": score,
                "human_notes": str(notes),
                "source": source,
                "confirmed": bool(confirmed),
                "path": str(path),
                "row": row_index,
            }
            if source in _MODEL_DRAFT_SOURCES or not confirmed:
                record["suggested_score"] = score
                model_drafts.append(record)
                continue
            if was_blank:
                missing_score_rows.append(record)
                continue
            if score is None:
                record["raw_score"] = raw_score
                invalid_score_rows.append(record)
                continue
            key = (item_id, annotator)
            if key in seen:
                duplicates.append(record)
                human_labels[seen[key]] = record
            else:
                seen[key] = len(human_labels)
                human_labels.append(record)

    return {
        "human_labels": human_labels,
        "model_drafts": model_drafts,
        "missing_score_rows": missing_score_rows,
        "invalid_score_rows": invalid_score_rows,
        "duplicates": duplicates,
        "files": files,
        "n_records": (
            len(human_labels)
            + len(model_drafts)
            + len(missing_score_rows)
            + len(invalid_score_rows)
        ),
    }


def krippendorff_alpha(
    annotations: dict[str, dict[str, float]],
    level: str = "ordinal",
) -> float | None:
    """Compute Krippendorff's alpha for ordinal or nominal scores.

    ``annotations`` maps annotator id -> {item id: score}. Units with fewer
    than two values are ignored. Returns ``None`` when alpha is undefined
    (no multi-annotator units, fewer than two distinct values, or zero
    expected disagreement).
    """
    if level not in {"ordinal", "nominal"}:
        raise ValueError(
            f"level must be 'ordinal' or 'nominal', got {level!r}"
        )
    if not annotations:
        return None
    item_ids = sorted(
        {
            item_id
            for per_item in annotations.values()
            for item_id in per_item
        }
    )
    units: list[list[float]] = []
    for item_id in item_ids:
        values = [
            float(per_item[item_id])
            for per_item in annotations.values()
            if item_id in per_item
        ]
        if len(values) >= 2:
            units.append(values)
    if not units:
        return None
    distinct = sorted({value for unit in units for value in unit})
    if len(distinct) < 2:
        return None
    index = {value: position for position, value in enumerate(distinct)}
    k = len(distinct)
    coincidence = [[0.0] * k for _ in range(k)]
    for unit in units:
        m = len(unit)
        for i, value_i in enumerate(unit):
            for j, value_j in enumerate(unit):
                if i == j:
                    continue
                coincidence[index[value_i]][index[value_j]] += 1.0 / (
                    m - 1
                )
    marginals = [
        sum(coincidence[i][j] for j in range(k)) for i in range(k)
    ]
    total = sum(marginals)
    if total <= 1.0:
        return None
    expected = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if i == j:
                expected[i][j] = (
                    marginals[i] * (marginals[i] - 1.0) / (total - 1.0)
                )
            else:
                expected[i][j] = (
                    marginals[i] * marginals[j] / (total - 1.0)
                )

    def delta_squared(i: int, j: int) -> float:
        if i == j:
            return 0.0
        if level == "nominal":
            return 1.0
        low, high = (i, j) if i < j else (j, i)
        cumulative = sum(
            marginals[g] for g in range(low, high + 1)
        ) - (marginals[low] + marginals[high]) / 2.0
        return cumulative * cumulative

    observed_disagreement = sum(
        coincidence[i][j] * delta_squared(i, j)
        for i in range(k)
        for j in range(k)
    )
    expected_disagreement = sum(
        expected[i][j] * delta_squared(i, j)
        for i in range(k)
        for j in range(k)
    )
    if expected_disagreement <= 1e-12:
        return None
    return float(1.0 - observed_disagreement / expected_disagreement)


def compute_iaa(human_labels: list[dict]) -> dict | None:
    """Compute inter-annotator agreement for human labels.

    Returns ``None`` when fewer than two annotators have labels or no item
    has labels from two annotators. Otherwise returns pairwise Cohen's
    kappa, quadratic-weighted kappa, percent agreement, within-one
    agreement, and Krippendorff's alpha (ordinal and nominal).
    """
    from .llm_judge import cohen_kappa

    by_annotator: dict[str, dict[str, float]] = {}
    for record in human_labels:
        score = record.get("human_score")
        if score is None:
            continue
        annotator = str(record.get("annotator_id") or "anonymous")
        item_id = str(record.get("id"))
        by_annotator.setdefault(annotator, {})[item_id] = float(score)
    annotators = sorted(by_annotator)
    if len(annotators) < 2:
        return None

    pairwise: dict[str, dict] = {}
    for index, annotator_a in enumerate(annotators):
        for annotator_b in annotators[index + 1 :]:
            common = sorted(
                set(by_annotator[annotator_a])
                & set(by_annotator[annotator_b])
            )
            if not common:
                continue
            scores_a = [by_annotator[annotator_a][item] for item in common]
            scores_b = [by_annotator[annotator_b][item] for item in common]
            n = len(common)
            exact = sum(
                1 for a, b in zip(scores_a, scores_b) if a == b
            ) / n
            within_one = sum(
                1
                for a, b in zip(scores_a, scores_b)
                if abs(a - b) <= 1.0 + 1e-9
            ) / n
            pairwise[f"{annotator_a}__vs__{annotator_b}"] = {
                "annotator_a": annotator_a,
                "annotator_b": annotator_b,
                "n_common": n,
                "percent_agreement": float(exact),
                "within_one_agreement": float(within_one),
                "cohen_kappa": cohen_kappa(scores_a, scores_b),
                "quadratic_weighted_kappa": cohen_kappa(
                    scores_a, scores_b, weights="quadratic"
                ),
                "mean_abs_diff": float(
                    sum(
                        abs(a - b) for a, b in zip(scores_a, scores_b)
                    )
                    / n
                ),
            }
    if not pairwise:
        return None

    kappas = [
        entry["cohen_kappa"]
        for entry in pairwise.values()
        if entry["cohen_kappa"] is not None
    ]
    qwks = [
        entry["quadratic_weighted_kappa"]
        for entry in pairwise.values()
        if entry["quadratic_weighted_kappa"] is not None
    ]
    percent = [
        entry["percent_agreement"] for entry in pairwise.values()
    ]
    within_one = [
        entry["within_one_agreement"] for entry in pairwise.values()
    ]
    item_ids = sorted(
        {
            item_id
            for per_item in by_annotator.values()
            for item_id in per_item
        }
    )
    multi_items = [
        item_id
        for item_id in item_ids
        if sum(
            1 for per_item in by_annotator.values() if item_id in per_item
        )
        >= 2
    ]
    unanimous = 0
    for item_id in multi_items:
        values = [
            per_item[item_id]
            for per_item in by_annotator.values()
            if item_id in per_item
        ]
        if len(set(values)) == 1:
            unanimous += 1
    return {
        "n_annotators": len(annotators),
        "annotators": annotators,
        "n_items_labeled": len(item_ids),
        "n_items_multi_annotator": len(multi_items),
        "n_pairs": len(pairwise),
        "mean_cohen_kappa": (
            float(sum(kappas) / len(kappas)) if kappas else None
        ),
        "mean_quadratic_weighted_kappa": (
            float(sum(qwks) / len(qwks)) if qwks else None
        ),
        "mean_percent_agreement": float(sum(percent) / len(percent)),
        "mean_within_one_agreement": float(
            sum(within_one) / len(within_one)
        ),
        "unanimous_agreement_rate": (
            float(unanimous / len(multi_items)) if multi_items else None
        ),
        "krippendorff_alpha": {
            "ordinal": krippendorff_alpha(by_annotator, "ordinal"),
            "nominal": krippendorff_alpha(by_annotator, "nominal"),
        },
        "pairwise": pairwise,
    }


def _mode(values: list[float]) -> tuple[float | None, list[float]]:
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None, []
    highest = max(counts.values())
    modes = sorted(
        value for value, count in counts.items() if count == highest
    )
    if len(modes) == 1:
        return float(modes[0]), modes
    return None, modes


def adjudicate_labels(
    human_labels: list[dict],
    *,
    all_item_ids: list[str] | None = None,
) -> dict:
    """Aggregate human labels into mean/majority scores and disagreements."""
    by_item: dict[str, dict[str, float]] = {}
    notes_by_item: dict[str, dict[str, str]] = {}
    for record in human_labels:
        score = record.get("human_score")
        if score is None:
            continue
        item_id = str(record.get("id"))
        annotator = str(record.get("annotator_id") or "anonymous")
        by_item.setdefault(item_id, {})[annotator] = float(score)
        notes_by_item.setdefault(item_id, {})[annotator] = str(
            record.get("human_notes") or ""
        )
    item_ids = (
        [str(item_id) for item_id in all_item_ids]
        if all_item_ids is not None
        else sorted(by_item)
    )
    for item_id in by_item:
        if item_id not in item_ids:
            item_ids.append(item_id)

    items: dict[str, dict] = {}
    disagreement_list: list[dict] = []
    unlabeled: list[str] = []
    for item_id in item_ids:
        scores_by_annotator = by_item.get(item_id, {})
        if not scores_by_annotator:
            unlabeled.append(item_id)
            items[item_id] = {
                "scores": {},
                "n_annotators": 0,
                "mean": None,
                "median": None,
                "majority": None,
                "adjudicated": None,
                "spread": None,
                "disagreed": False,
                "major_disagreement": False,
            }
            continue
        values = list(scores_by_annotator.values())
        ordered = sorted(values)
        n = len(values)
        if n % 2:
            median = ordered[n // 2]
        else:
            median = (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
        mean = sum(values) / n
        majority, modes = _mode(values)
        adjudicated = majority if majority is not None else mean
        spread = max(values) - min(values)
        disagreed = len(set(values)) > 1
        major_disagreement = spread >= 2.0 - 1e-9
        entry = {
            "scores": scores_by_annotator,
            "notes": notes_by_item.get(item_id, {}),
            "n_annotators": n,
            "mean": float(mean),
            "median": float(median),
            "majority": majority,
            "modes": modes,
            "adjudicated": float(adjudicated),
            "spread": float(spread),
            "disagreed": bool(disagreed),
            "major_disagreement": bool(major_disagreement),
        }
        items[item_id] = entry
        if disagreed:
            disagreement_list.append(
                {
                    "id": item_id,
                    "scores": scores_by_annotator,
                    "mean": float(mean),
                    "majority": majority,
                    "adjudicated": float(adjudicated),
                    "spread": float(spread),
                    "major_disagreement": bool(major_disagreement),
                }
            )
    disagreement_list.sort(
        key=lambda entry: (-entry["spread"], entry["id"])
    )
    labeled = [item_id for item_id in item_ids if item_id in by_item]
    return {
        "n_items": len(item_ids),
        "n_labeled": len(labeled),
        "n_unlabeled": len(unlabeled),
        "n_disagreed": len(disagreement_list),
        "n_major_disagreement": sum(
            1 for entry in disagreement_list if entry["major_disagreement"]
        ),
        "items": items,
        "disagreement_list": disagreement_list,
        "unlabeled_item_ids": unlabeled,
    }


def judge_vs_human_metrics(
    judge_scores: dict[str, float | None],
    human_scores: dict[str, float | None],
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict | None:
    """Compute judge-vs-human (or judge-vs-reference) alignment metrics."""
    from .llm_judge import calibration_metrics
    from .ollama_judge import judge_calibration_metrics

    aligned_ids = sorted(
        item_id
        for item_id, human_score in human_scores.items()
        if human_score is not None
        and judge_scores.get(item_id) is not None
    )
    if not aligned_ids:
        return None
    human_values = [float(human_scores[item_id]) for item_id in aligned_ids]
    judge_values = [float(judge_scores[item_id]) for item_id in aligned_ids]
    calibration = calibration_metrics(
        human_values, judge_values, pass_threshold
    )
    ece = judge_calibration_metrics(
        judge_values,
        [value >= pass_threshold for value in human_values],
        pass_threshold,
    )
    return {
        "n": len(aligned_ids),
        "pass_threshold": float(pass_threshold),
        "human_mean": float(sum(human_values) / len(human_values)),
        "judge_mean": float(sum(judge_values) / len(judge_values)),
        "binary": calibration["binary"],
        "quadratic_weighted_kappa": calibration[
            "quadratic_weighted_kappa"
        ],
        "likert": calibration["likert"],
        "ece_brier": ece,
        "item_ids": aligned_ids,
    }


def model_model_agreement(
    judge_scores_by_model: dict[str, dict[str, float | None]],
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict:
    """Compute pairwise agreement between model judges."""
    from .llm_judge import calibration_metrics
    from .ollama_judge import judge_calibration_metrics

    models = sorted(judge_scores_by_model)
    pairs: dict[str, dict] = {}
    for index, model_a in enumerate(models):
        for model_b in models[index + 1 :]:
            scores_a = judge_scores_by_model[model_a]
            scores_b = judge_scores_by_model[model_b]
            aligned_ids = sorted(
                item_id
                for item_id in set(scores_a) | set(scores_b)
                if scores_a.get(item_id) is not None
                and scores_b.get(item_id) is not None
            )
            if not aligned_ids:
                pairs[f"{model_a}__vs__{model_b}"] = {
                    "reference_model": model_a,
                    "judge_model": model_b,
                    "n": 0,
                    "binary": None,
                    "quadratic_weighted_kappa": None,
                    "likert": None,
                    "ece_brier": None,
                }
                continue
            values_a = [float(scores_a[item_id]) for item_id in aligned_ids]
            values_b = [float(scores_b[item_id]) for item_id in aligned_ids]
            forward = calibration_metrics(
                values_a, values_b, pass_threshold
            )
            reverse = calibration_metrics(
                values_b, values_a, pass_threshold
            )
            ece = judge_calibration_metrics(
                values_b,
                [value >= pass_threshold for value in values_a],
                pass_threshold,
            )
            pairs[f"{model_a}__vs__{model_b}"] = {
                "reference_model": model_a,
                "judge_model": model_b,
                "n": len(aligned_ids),
                "binary": forward["binary"],
                "binary_reverse": reverse["binary"],
                "quadratic_weighted_kappa": forward[
                    "quadratic_weighted_kappa"
                ],
                "likert": forward["likert"],
                "ece_brier": ece,
            }
    return {
        "models": models,
        "n_pairs": len(pairs),
        "pairs": pairs,
    }


def silver_standard_metrics(
    judge_scores_by_model: dict[str, dict[str, float | None]],
    *,
    reference_model: str = DEFAULT_REFERENCE_MODEL,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict:
    """Compare judges against a silver-standard model (default qwen3:4b)."""
    reference_scores = judge_scores_by_model.get(reference_model)
    if not reference_scores:
        return {
            "available": False,
            "is_human": False,
            "reference_model": reference_model,
            "error": (
                f"reference model {reference_model!r} scores unavailable"
            ),
            "judges": {},
        }
    judges: dict[str, dict | None] = {}
    for model, scores in judge_scores_by_model.items():
        if model == reference_model:
            continue
        judges[model] = judge_vs_human_metrics(
            scores,
            reference_scores,
            pass_threshold=pass_threshold,
        )
    return {
        "available": True,
        "is_human": False,
        "reference_model": reference_model,
        "note": (
            "Silver-standard metrics compare judges to "
            f"{reference_model} model labels, NOT human labels."
        ),
        "pass_threshold": float(pass_threshold),
        "judges": judges,
    }


def generate_annotation_draft(
    phase11_results_path: str | Path = DEFAULT_PHASE11_RESULTS,
    output_path: str | Path = DEFAULT_DRAFT,
    *,
    model: str = DEFAULT_REFERENCE_MODEL,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Write qwen3:4b suggestions as a clearly-marked model draft JSONL."""
    payload = json.loads(
        Path(phase11_results_path).read_text(encoding="utf-8")
    )
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(
            f"no samples found in {phase11_results_path}"
        )
    items = [
        {
            "id": str(sample.get("id", "")),
            "prompt": str(sample.get("prompt", "")),
            "continuation": str(sample.get("continuation", "")),
        }
        for sample in samples
    ]
    ordered = blind_order(items, seed)
    by_id = {
        str(sample.get("id", "")): sample for sample in samples
    }
    records: list[dict] = []
    with_suggestions = 0
    for item in ordered:
        sample = by_id.get(item["id"], {})
        judge_block = (sample.get("judges") or {}).get(model) or {}
        score = judge_block.get("score")
        if score is not None:
            with_suggestions += 1
        records.append(
            {
                "order": item["order"],
                "id": item["id"],
                "prompt": item["prompt"],
                "continuation": item["continuation"],
                "human_score": None,
                "human_notes": "",
                "annotator_id": "",
                "suggested_score": score,
                "suggested_passed": judge_block.get("passed"),
                "suggested_dimensions": judge_block.get("dimensions") or {},
                "suggested_criteria": judge_block.get("criteria") or {},
                "suggested_reasoning": judge_block.get("reasoning") or "",
                "source": "model_draft",
                "confirmed": False,
                "model": model,
                "note": (
                    "Model-generated suggestion, NOT a human label. "
                    "Requires human confirmation."
                ),
            }
        )
    _write_jsonl(output_path, records)
    return {
        "available": True,
        "n_items": len(records),
        "n_with_suggestions": with_suggestions,
        "model": model,
        "output_path": str(output_path),
        "source": "model_draft",
        "confirmed": False,
        "note": (
            "Model-generated suggestions, NOT human labels; "
            "requires human confirmation."
        ),
    }


def _load_judge_scores(
    phase11_results_path: str | Path,
    phase10_results_path: str | Path,
) -> tuple[dict[str, dict[str, float | None]], dict]:
    """Load per-model judge scores keyed by item id."""
    scores: dict[str, dict[str, float | None]] = {}
    metadata: dict = {
        "phase11_available": False,
        "phase11_error": None,
        "models": [],
    }
    phase11_path = Path(phase11_results_path)
    if phase11_path.exists():
        try:
            payload = json.loads(
                phase11_path.read_text(encoding="utf-8")
            )
            samples = payload.get("samples") or []
            for sample in samples:
                item_id = str(sample.get("id", ""))
                for model, block in (
                    sample.get("judges") or {}
                ).items():
                    if not isinstance(block, dict):
                        continue
                    score = block.get("score")
                    scores.setdefault(str(model), {})[item_id] = (
                        None if score is None else float(score)
                    )
            metadata["phase11_available"] = bool(samples)
            metadata["models"] = sorted(scores)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            metadata["phase11_error"] = f"{type(exc).__name__}: {exc}"
    else:
        metadata["phase11_error"] = (
            f"file not found: {phase11_results_path}"
        )
    if "qwen2.5-0.5b" not in scores:
        phase10_path = Path(phase10_results_path)
        if phase10_path.exists():
            try:
                payload = json.loads(
                    phase10_path.read_text(encoding="utf-8")
                )
                for sample in payload.get("samples") or []:
                    item_id = str(sample.get("id", ""))
                    score = sample.get("local_score")
                    scores.setdefault("qwen2.5-0.5b", {})[item_id] = (
                        None if score is None else float(score)
                    )
                if "qwen2.5-0.5b" not in metadata["models"]:
                    metadata["models"] = sorted(scores)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                metadata["phase10_error"] = f"{type(exc).__name__}: {exc}"
    return scores, metadata


def run_human_label_pipeline(
    phase10_results_path: str | Path = DEFAULT_PHASE10_RESULTS,
    phase11_results_path: str | Path = DEFAULT_PHASE11_RESULTS,
    html_path: str | Path = DEFAULT_HTML,
    csv_path: str | Path = DEFAULT_CSV,
    jsonl_path: str | Path = DEFAULT_JSONL,
    draft_path: str | Path = DEFAULT_DRAFT,
    results_path: str | Path | None = DEFAULT_RESULTS,
    *,
    label_paths: list[str | Path] | None = None,
    seed: int = DEFAULT_SEED,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    reference_model: str = DEFAULT_REFERENCE_MODEL,
    embed_draft_in_html: bool = True,
) -> dict:
    """Run export, draft generation, import, IAA, adjudication, and metrics."""
    items = load_items_from_phase10(phase10_results_path)
    all_item_ids = [item["id"] for item in items]

    draft_meta: dict
    if Path(phase11_results_path).exists():
        try:
            draft_meta = generate_annotation_draft(
                phase11_results_path,
                draft_path,
                model=reference_model,
                seed=seed,
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            draft_meta = {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
                "output_path": str(draft_path),
            }
    else:
        draft_meta = {
            "available": False,
            "error": f"file not found: {phase11_results_path}",
            "output_path": str(draft_path),
        }

    sheet_meta = export_annotation_sheet(
        phase10_results_path,
        html_path,
        csv_path,
        jsonl_path,
        seed=seed,
        draft_path=(
            draft_path
            if embed_draft_in_html and draft_meta.get("available")
            else None
        ),
        items=items,
    )

    loaded = load_annotations(label_paths or [])
    human_labels = loaded["human_labels"]
    adjudication = adjudicate_labels(
        human_labels, all_item_ids=all_item_ids
    )
    labeled_ids = {
        item_id
        for item_id, entry in adjudication["items"].items()
        if entry["n_annotators"] > 0
    }
    human_labeled = len(labeled_ids)
    human_pending = len(all_item_ids) - human_labeled
    iaa = compute_iaa(human_labels) if human_labels else None
    iaa_note = None
    if human_labels and iaa is None:
        iaa_note = (
            "IAA requires at least two annotators with overlapping items"
        )

    judge_scores, judge_meta = _load_judge_scores(
        phase11_results_path, phase10_results_path
    )

    human_metrics: dict | None = None
    if human_labels and labeled_ids:
        adjudicated_scores = {
            item_id: entry["adjudicated"]
            for item_id, entry in adjudication["items"].items()
            if entry["adjudicated"] is not None
        }
        human_metrics = {}
        for model in sorted(judge_scores):
            human_metrics[model] = judge_vs_human_metrics(
                judge_scores[model],
                adjudicated_scores,
                pass_threshold=pass_threshold,
            )

    silver = silver_standard_metrics(
        judge_scores,
        reference_model=reference_model,
        pass_threshold=pass_threshold,
    )
    model_agreement = model_model_agreement(
        judge_scores, pass_threshold=pass_threshold
    )

    status = (
        "pending"
        if human_labeled == 0
        else ("partial" if human_pending > 0 else "complete")
    )
    silver_judges = silver.get("judges") or {}
    silver_parts = []
    for model in sorted(silver_judges):
        metrics = silver_judges[model]
        if not metrics:
            continue
        silver_parts.append(
            f"{model} vs {reference_model}: QWK "
            f"{_format_optional(metrics['quadratic_weighted_kappa'])}, "
            f"Pearson "
            f"{_format_optional(metrics['likert']['pearson_r'])}"
        )
    agreement_parts = []
    for pair_name, pair in (model_agreement.get("pairs") or {}).items():
        if not pair or pair.get("n", 0) == 0:
            continue
        agreement_parts.append(
            f"{pair_name}: QWK "
            f"{_format_optional(pair['quadratic_weighted_kappa'])}, "
            f"Pearson {_format_optional(pair['likert']['pearson_r'])}"
        )
    verdict = (
        f"Human labels {human_labeled}/{len(all_item_ids)} labeled "
        f"({human_pending} pending); "
        + (
            "silver-standard (NOT human) "
            + "; ".join(silver_parts)
            if silver_parts
            else "silver-standard metrics unavailable"
        )
        + (
            "; model-model agreement "
            + "; ".join(agreement_parts)
            if agreement_parts
            else ""
        )
        + f"; annotation sheet exported ({len(all_item_ids)} blind items, "
        f"seed {seed})"
    )

    caveats = [
        (
            f"Human labels are {human_labeled}/{len(all_item_ids)} "
            f"labeled ({human_pending} pending); human_metrics and iaa are "
            "null until real human labels are imported."
        ),
        (
            "Silver-standard metrics compare judges to "
            f"{reference_model} model labels, NOT human labels."
        ),
        (
            "Model-model agreement measures consistency between model "
            "judges, not correctness or human alignment."
        ),
        (
            "The annotation sheet is blind (no judge scores); draft "
            "suggestions are model drafts marked source='model_draft' and "
            "confirmed=false and must be confirmed by a human."
        ),
        (
            "The annotation draft is pre-filled with qwen3:4b suggestions "
            "for convenience only; it is not a human label file."
        ),
    ]
    if not judge_meta.get("phase11_available"):
        caveats.append(
            "Phase 11 judge results unavailable: "
            f"{judge_meta.get('phase11_error')}"
        )
    if not silver.get("available"):
        caveats.append(
            "Silver-standard reference unavailable: "
            f"{silver.get('error')}"
        )

    payload = {
        "verdict": verdict,
        "summary": {
            "human_labels_total": len(all_item_ids),
            "human_labels_labeled": int(human_labeled),
            "human_labels_pending": int(human_pending),
            "human_labels_status": status,
            "human_label_records": len(human_labels),
            "model_draft_records_ignored": len(loaded["model_drafts"]),
            "missing_score_rows": len(loaded["missing_score_rows"]),
            "invalid_score_rows": len(loaded["invalid_score_rows"]),
            "duplicate_rows": len(loaded["duplicates"]),
            "iaa_available": iaa is not None,
            "silver_standard_available": bool(silver.get("available")),
            "reference_model": reference_model,
            "blocked": False,
        },
        "human_labels_pending": int(human_pending),
        "human_labels_total": len(all_item_ids),
        "human_labels_labeled": int(human_labeled),
        "human_labels_status": status,
        "human_metrics": human_metrics,
        "iaa": iaa,
        "iaa_note": iaa_note,
        "adjudication": adjudication,
        "silver_standard": silver,
        "model_model_agreement": model_agreement,
        "annotation_sheet": sheet_meta,
        "annotation_draft": draft_meta,
        "import": {
            "files": loaded["files"],
            "n_records": loaded["n_records"],
            "human_label_records": len(human_labels),
            "model_draft_records_ignored": len(loaded["model_drafts"]),
            "missing_score_rows": len(loaded["missing_score_rows"]),
            "invalid_score_rows": len(loaded["invalid_score_rows"]),
            "duplicates": len(loaded["duplicates"]),
        },
        "judge_sources": judge_meta,
        "config": {
            "phase10_results_path": str(phase10_results_path),
            "phase11_results_path": str(phase11_results_path),
            "label_paths": [str(path) for path in (label_paths or [])],
            "seed": int(seed),
            "pass_threshold": float(pass_threshold),
            "reference_model": reference_model,
            "embed_draft_in_html": bool(embed_draft_in_html),
        },
        "caveats": caveats,
        "blocked": False,
    }
    if results_path is not None:
        _write_json(results_path, payload)
    return payload


def _format_optional(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 11 human annotation workflow: export blind sheets, "
            "generate model drafts, import labels, compute IAA/adjudication "
            "and judge-vs-human metrics."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser(
        "export", help="Export the blind annotation sheet"
    )
    export_parser.add_argument(
        "--phase10-results", default=DEFAULT_PHASE10_RESULTS
    )
    export_parser.add_argument("--html", default=DEFAULT_HTML)
    export_parser.add_argument("--csv", default=DEFAULT_CSV)
    export_parser.add_argument("--jsonl", default=DEFAULT_JSONL)
    export_parser.add_argument("--draft", default=None)
    export_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    draft_parser = subparsers.add_parser(
        "draft", help="Generate the qwen3:4b model-draft JSONL"
    )
    draft_parser.add_argument(
        "--phase11-results", default=DEFAULT_PHASE11_RESULTS
    )
    draft_parser.add_argument("--out", default=DEFAULT_DRAFT)
    draft_parser.add_argument(
        "--model", default=DEFAULT_REFERENCE_MODEL
    )
    draft_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Import labels and compute metrics"
    )
    evaluate_parser.add_argument(
        "--phase10-results", default=DEFAULT_PHASE10_RESULTS
    )
    evaluate_parser.add_argument(
        "--phase11-results", default=DEFAULT_PHASE11_RESULTS
    )
    evaluate_parser.add_argument("--labels", nargs="*", default=[])
    evaluate_parser.add_argument("--out", default=DEFAULT_RESULTS)
    evaluate_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    evaluate_parser.add_argument(
        "--pass-threshold", type=float, default=DEFAULT_PASS_THRESHOLD
    )
    evaluate_parser.add_argument(
        "--reference-model", default=DEFAULT_REFERENCE_MODEL
    )

    run_parser = subparsers.add_parser(
        "run", help="Run export, draft, import, and evaluation"
    )
    run_parser.add_argument(
        "--phase10-results", default=DEFAULT_PHASE10_RESULTS
    )
    run_parser.add_argument(
        "--phase11-results", default=DEFAULT_PHASE11_RESULTS
    )
    run_parser.add_argument("--html", default=DEFAULT_HTML)
    run_parser.add_argument("--csv", default=DEFAULT_CSV)
    run_parser.add_argument("--jsonl", default=DEFAULT_JSONL)
    run_parser.add_argument("--draft", default=DEFAULT_DRAFT)
    run_parser.add_argument("--out", default=DEFAULT_RESULTS)
    run_parser.add_argument("--labels", nargs="*", default=[])
    run_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run_parser.add_argument(
        "--pass-threshold", type=float, default=DEFAULT_PASS_THRESHOLD
    )
    run_parser.add_argument(
        "--reference-model", default=DEFAULT_REFERENCE_MODEL
    )
    run_parser.add_argument(
        "--no-embed-draft", action="store_true"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export":
        meta = export_annotation_sheet(
            args.phase10_results,
            args.html,
            args.csv,
            args.jsonl,
            seed=args.seed,
            draft_path=args.draft,
        )
        print(
            f"Exported {meta['n_items']} blind items "
            f"(seed {meta['seed']}) to {meta['html_path']}, "
            f"{meta['csv_path']}, {meta['jsonl_path']}"
        )
        return 0
    if args.command == "draft":
        meta = generate_annotation_draft(
            args.phase11_results,
            args.out,
            model=args.model,
            seed=args.seed,
        )
        print(
            f"Wrote {meta['n_items']} model-draft records "
            f"({meta['n_with_suggestions']} with suggestions) to "
            f"{meta['output_path']}"
        )
        return 0
    if args.command == "evaluate":
        payload = run_human_label_pipeline(
            args.phase10_results,
            args.phase11_results,
            results_path=args.out,
            label_paths=args.labels,
            seed=args.seed,
            pass_threshold=args.pass_threshold,
            reference_model=args.reference_model,
        )
        print(f"Verdict: {payload['verdict']}")
        print(f"Wrote {args.out}")
        return 0
    if args.command == "run":
        payload = run_human_label_pipeline(
            args.phase10_results,
            args.phase11_results,
            args.html,
            args.csv,
            args.jsonl,
            args.draft,
            args.out,
            label_paths=args.labels,
            seed=args.seed,
            pass_threshold=args.pass_threshold,
            reference_model=args.reference_model,
            embed_draft_in_html=not args.no_embed_draft,
        )
        print(f"Verdict: {payload['verdict']}")
        print(f"Wrote {args.out}")
        return 0
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
