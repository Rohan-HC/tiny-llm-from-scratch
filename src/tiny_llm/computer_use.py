"""Phase 11 computer-use agent loop: real browser, real OCR, real LLM policy.

A self-contained computer-use evaluation that closes the loop end to end:

* **Local web app** -- self-contained HTML/JS pages (buttons, forms, lists,
  checkboxes, navigation, scrolling, search) served by Python's
  ``http.server`` on ``127.0.0.1``.
* **Real browser** -- Playwright drives system Chrome headless, captures PNG
  screenshots, and executes mouse/keyboard actions (click, type, scroll).
* **Real OCR** -- RapidOCR (``rapidocr_onnxruntime``) extracts text boxes and
  bounding boxes from each screenshot; the policy sees OCR text + center
  coordinates, never the DOM.
* **Real LLM policy** -- Ollama ``qwen3:1.7b`` (stdlib ``urllib``, ``think:
  false``, temperature 0, fixed seed) receives the goal and OCR elements and
  replies with one JSON action: ``click`` (x, y), ``type`` (text), ``scroll``
  (dy), or ``done``.  The loop runs at most ``max_steps`` steps and verifies
  success from DOM state (clicked flag, form value, URL, checkbox, ...).
* **Baselines** -- a DOM-oracle policy (same LLM, DOM text + boxes instead of
  OCR), a no-op policy (always ``done``), and a seeded random-click policy.
* **OCR accuracy** -- OCR boxes are compared against DOM ground-truth text
  (exact match rate, character error rate, target-label detection).

The CLI writes ``reports/phase11_computer_use_results.json`` and
``reports/phase11_computer_use_tasks.json``.  Heavy dependencies (playwright,
rapidocr_onnxruntime) are imported lazily so unit tests run without Chrome,
RapidOCR, or Ollama.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import math
import os
import random
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_TASKS_OUT",
    "DEFAULT_CHROME_PATH",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_VIEWPORT",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_SEED",
    "TASKS",
    "APP_CSS",
    "build_app_pages",
    "start_app_server",
    "stop_app_server",
    "polygon_to_bbox",
    "RapidOCRBackend",
    "sort_ocr_boxes",
    "clamp_point",
    "map_screenshot_to_viewport",
    "parse_action",
    "build_policy_prompt",
    "OllamaClient",
    "OllamaPolicy",
    "RandomPolicy",
    "NoOpPolicy",
    "DOM_ELEMENTS_JS",
    "BrowserSession",
    "run_task_episode",
    "compare_ocr_to_dom",
    "evaluate_ocr_accuracy",
    "summarize_episodes",
    "build_tasks_payload",
    "build_verdict",
    "run_computer_use_eval",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase11_computer_use_results.json"
DEFAULT_TASKS_OUT = "reports/phase11_computer_use_tasks.json"
DEFAULT_CHROME_PATH = "C:/Program Files/Google/Chrome/Application/chrome.exe"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = "qwen3:1.7b"
DEFAULT_VIEWPORT = (800, 600)
DEFAULT_MAX_STEPS = 8
DEFAULT_RANDOM_MAX_STEPS = 2
DEFAULT_SEED = 1337
DEFAULT_OLLAMA_TIMEOUT = 600.0
DEFAULT_WARMUP_TIMEOUT = 900.0
MAX_PROMPT_ELEMENTS = 40

_ACTION_TYPES = ("click", "type", "scroll", "done")


# --- text helpers ----------------------------------------------------------


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _edit_distance(a: str, b: str) -> int:
    a = str(a)
    b = str(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    ref = _norm_text(reference)
    hyp = _norm_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(_edit_distance(ref, hyp)) / float(len(ref))


def _mean(values: list[float]) -> float:
    return float(sum(values)) / len(values) if values else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (float(pct) / 100.0)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


# --- local web app ---------------------------------------------------------

APP_CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: Arial, Helvetica, sans-serif; background: #f4f6f9; color: #111827; }
header { background: #1e3a5f; color: #ffffff; padding: 12px 24px; }
header h1 { margin: 0; font-size: 26px; }
nav { background: #2b5c8a; padding: 10px 24px; }
nav a { display: inline-block; color: #ffffff; font-size: 18px; text-decoration: none; margin-right: 22px; padding: 6px 12px; border: 1px solid #ffffff; border-radius: 5px; }
main { padding: 20px 24px; }
h2 { font-size: 24px; margin: 8px 0 14px 0; }
p { font-size: 18px; margin: 8px 0; }
.row { margin: 10px 0; }
button { font-size: 18px; padding: 10px 18px; margin: 8px 10px 8px 0; border: 2px solid #1e3a5f; border-radius: 6px; background: #ffffff; color: #111827; cursor: pointer; }
button:hover { background: #e5edf7; }
input[type="text"] { font-size: 18px; padding: 9px 10px; margin: 8px 10px 8px 0; border: 2px solid #1e3a5f; border-radius: 5px; width: 260px; background: #ffffff; color: #111827; }
label { display: inline-block; font-size: 18px; margin: 10px 22px 10px 0; padding: 6px 8px; border: 1px solid #94a3b8; border-radius: 5px; background: #ffffff; }
label input { width: 18px; height: 18px; vertical-align: middle; margin-right: 6px; }
.list button { display: block; width: 320px; text-align: left; }
.status { margin-top: 18px; font-size: 18px; font-weight: bold; color: #1e3a5f; }
""".strip()

_NAV_ITEMS = (
    ("Home", "/"),
    ("Profile", "/profile"),
    ("Settings", "/settings"),
    ("Help", "/help"),
    ("Billing", "/billing"),
)

_COMMON_STATE_JS = """
window.__state = { clicked: null, submitted: false, email: '', selected: null, checked: {}, searched: false, query: '' };
function setStatus(text) { document.getElementById('status').textContent = text; }
""".strip()

_SCROLL_LINES = (
    "Order summary: 2 items.",
    "Shipping: standard delivery.",
    "Payment: card ending 4242.",
    "Estimated arrival: Friday.",
    "Packing: gift wrap included.",
    "Courier: local express.",
    "Reference: order 1042.",
    "Support: help@example.com.",
    "Warehouse: north depot.",
    "Tracking: available after dispatch.",
    "Returns: 30 day window.",
    "Warranty: 12 months.",
    "Discount: none applied.",
    "Tax: included in total.",
    "Currency: US dollars.",
    "Invoice: sent by email.",
    "Delivery notes: leave at door.",
    "Priority: standard.",
    "Batch: 2026 spring.",
    "Quality check: passed.",
    "Items: notebook and pen set.",
    "Weight: 0.8 kilograms.",
    "Dimensions: 22 by 15 centimeters.",
    "Insurance: included.",
    "Signature: not required.",
    "Review: five stars welcome.",
)


def _page(title: str, body: str, script: str = "") -> str:
    nav = "".join(
        f'<a href="{href}">{html.escape(label)}</a>'
        for label, href in _NAV_ITEMS
    )
    extra_script = f"\n<script>\n{script}\n</script>" if script else ""
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(title)}</title>\n<style>\n{APP_CSS}\n</style>\n</head>\n"
        "<body>\n"
        "<header><h1>Task Console</h1></header>\n"
        f"<nav>{nav}</nav>\n"
        "<main>\n"
        f"<h2>{html.escape(title)}</h2>\n"
        f"{body}\n"
        '<div id="status" class="status">Ready</div>\n'
        "</main>\n"
        f"<script>\n{_COMMON_STATE_JS}\n</script>"
        f"{extra_script}\n"
        "</body>\n</html>\n"
    )


def build_app_pages() -> dict[str, str]:
    """Build the self-contained HTML pages for the local task app."""
    pages: dict[str, str] = {}

    pages["/"] = _page(
        "Home",
        "<p>Welcome to the Task Console demo application.</p>\n"
        "<p>Use the navigation bar to open a page.</p>",
    )

    pages["/buttons"] = _page(
        "Actions",
        "<p>Choose an action below.</p>\n"
        '<div class="row">\n'
        '<button onclick="clicked(\'Save Draft\')">Save Draft</button>\n'
        '<button onclick="clicked(\'Export Report\')">Export Report</button>\n'
        '<button onclick="clicked(\'Delete All\')">Delete All</button>\n'
        '<button onclick="clicked(\'Print\')">Print</button>\n'
        '<button onclick="clicked(\'Share\')">Share</button>\n'
        "</div>",
        "function clicked(label) { window.__state.clicked = label; setStatus('Clicked: ' + label); }",
    )

    pages["/form"] = _page(
        "Newsletter",
        "<p>Subscribe to the newsletter.</p>\n"
        '<div class="row">\n'
        '<input type="text" id="email" placeholder="Email address" autocomplete="off">\n'
        '<input type="text" id="name" placeholder="Full name" autocomplete="off">\n'
        "</div>\n"
        '<div class="row">\n'
        '<button onclick="subscribe()">Subscribe</button>\n'
        '<button onclick="resetForm()">Reset</button>\n'
        "</div>",
        """
function subscribe() {
  var email = document.getElementById('email').value.trim();
  window.__state.email = email;
  window.__state.submitted = true;
  setStatus('Subscribed: ' + email);
}
function resetForm() {
  document.getElementById('email').value = '';
  document.getElementById('name').value = '';
  window.__state.submitted = false;
  setStatus('Form reset');
}
""".strip(),
    )

    pages["/list"] = _page(
        "Fruit List",
        "<p>Pick one item from the fruit list.</p>\n"
        '<div class="list">\n'
        + "\n".join(
            f'<button onclick="selectItem(\'{name}\')">{name}</button>'
            for name in ("Apple", "Banana", "Cherry", "Date", "Elderberry", "Fig")
        )
        + "\n</div>",
        "function selectItem(name) { window.__state.selected = name; setStatus('Selected: ' + name); }",
    )

    pages["/toggle"] = _page(
        "Preferences",
        "<p>Update your preferences.</p>\n"
        '<div class="row">\n'
        '<label><input type="checkbox" id="remember"> Remember me</label>\n'
        '<label><input type="checkbox" id="dark-mode"> Dark mode</label>\n'
        '<label><input type="checkbox" id="newsletter"> Newsletter</label>\n'
        "</div>",
        """
document.querySelectorAll('input[type=checkbox]').forEach(function(box) {
  box.addEventListener('change', function() {
    window.__state.checked[box.id] = box.checked;
    setStatus('Preferences updated');
  });
});
""".strip(),
    )

    scroll_body = (
        "\n".join(f"<p>{html.escape(line)}</p>" for line in _SCROLL_LINES)
        + "\n"
        + '<button onclick="confirmOrder()">Confirm Order</button>'
    )
    pages["/scroll"] = _page(
        "Checkout",
        scroll_body,
        "function confirmOrder() { window.__state.clicked = 'Confirm Order'; setStatus('Order confirmed'); }",
    )

    pages["/search"] = _page(
        "Catalog Search",
        "<p>Search the product catalog.</p>\n"
        '<div class="row">\n'
        '<input type="text" id="search" placeholder="Search products" autocomplete="off">\n'
        '<button onclick="doSearch()">Search</button>\n'
        '<button onclick="clearSearch()">Clear</button>\n'
        "</div>",
        """
function doSearch() {
  var q = document.getElementById('search').value.trim();
  window.__state.query = q;
  window.__state.searched = true;
  setStatus('Results for: ' + q);
}
function clearSearch() {
  document.getElementById('search').value = '';
  window.__state.searched = false;
  setStatus('Search cleared');
}
""".strip(),
    )

    pages["/billing"] = _page(
        "Billing",
        "<p>Manage your invoices and payments.</p>\n"
        '<div class="row">\n'
        '<button onclick="clicked(\'Download Invoice\')">Download Invoice</button>\n'
        '<button onclick="clicked(\'Pay Now\')">Pay Now</button>\n'
        '<button onclick="clicked(\'Cancel Plan\')">Cancel Plan</button>\n'
        "</div>",
        "function clicked(label) { window.__state.clicked = label; setStatus('Clicked: ' + label); }",
    )

    pages["/settings"] = _page(
        "Settings",
        "<p>You are on the settings page.</p>",
    )
    pages["/profile"] = _page(
        "Profile",
        "<p>You are on the profile page.</p>",
    )
    pages["/help"] = _page(
        "Help",
        "<p>You are on the help page.</p>",
    )
    return pages


class _AppRequestHandler(BaseHTTPRequestHandler):
    pages: dict[str, str] = {}

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = self.path.split("?", 1)[0]
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")
        body = self.pages.get(path)
        if body is None:
            payload = b"<h1>404 Not Found</h1>"
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def start_app_server(
    pages: dict[str, str] | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    """Serve the local task app on an ephemeral 127.0.0.1 port."""
    page_map = dict(pages) if pages is not None else build_app_pages()
    handler = type("_BoundAppRequestHandler", (_AppRequestHandler,), {"pages": page_map})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def stop_app_server(server: ThreadingHTTPServer | None) -> None:
    if server is None:
        return
    try:
        server.shutdown()
        server.server_close()
    except Exception:
        pass


# --- task suite ------------------------------------------------------------

TASKS: tuple[dict, ...] = (
    {
        "id": "click_button",
        "category": "click",
        "goal": "Click the button labeled 'Export Report'.",
        "start_path": "/buttons",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": "window.__state.clicked === 'Export Report'",
        "target_texts": ["Export Report"],
    },
    {
        "id": "fill_form",
        "category": "form",
        "goal": "Enter ada@example.com in the Email address field and click the Subscribe button.",
        "start_path": "/form",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": (
            "document.getElementById('email').value.trim() === 'ada@example.com' "
            "&& window.__state.submitted === true"
        ),
        "target_texts": ["Email address", "Subscribe"],
    },
    {
        "id": "select_item",
        "category": "list",
        "goal": "Select 'Banana' from the fruit list.",
        "start_path": "/list",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": "window.__state.selected === 'Banana'",
        "target_texts": ["Banana"],
    },
    {
        "id": "navigate",
        "category": "navigation",
        "goal": "Go to the Settings page.",
        "start_path": "/",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": "location.pathname === '/settings'",
        "target_texts": ["Settings"],
    },
    {
        "id": "toggle_checkbox",
        "category": "checkbox",
        "goal": "Turn on the Dark mode checkbox.",
        "start_path": "/toggle",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": "document.getElementById('dark-mode').checked === true",
        "target_texts": ["Dark mode"],
    },
    {
        "id": "scroll_click",
        "category": "scroll",
        "goal": "Scroll down and click the 'Confirm Order' button.",
        "start_path": "/scroll",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": "window.__state.clicked === 'Confirm Order'",
        "target_texts": ["Confirm Order"],
        "target_below_fold": True,
    },
    {
        "id": "search_type",
        "category": "type",
        "goal": "Type 'quantum' into the Search products field and click the Search button.",
        "start_path": "/search",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": (
            "document.getElementById('search').value.trim() === 'quantum' "
            "&& window.__state.searched === true"
        ),
        "target_texts": ["Search products", "Search"],
    },
    {
        "id": "nav_then_click",
        "category": "navigation_click",
        "goal": "Go to the Billing page, then click the 'Download Invoice' button.",
        "start_path": "/",
        "max_steps": DEFAULT_MAX_STEPS,
        "verify_js": (
            "location.pathname === '/billing' "
            "&& window.__state.clicked === 'Download Invoice'"
        ),
        "target_texts": ["Billing", "Download Invoice"],
        "probe_paths": ["/", "/billing"],
    },
)


# --- OCR -------------------------------------------------------------------


def polygon_to_bbox(polygon) -> tuple[float, float, float, float]:
    points = np.asarray(polygon, dtype=float).reshape(-1, 2)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


class RapidOCRBackend:
    """Lazy wrapper around rapidocr_onnxruntime.RapidOCR."""

    def __init__(self, **kwargs) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR(**kwargs)

    def __call__(self, image) -> tuple[list[dict], float]:
        if isinstance(image, Image.Image):
            array = np.asarray(image.convert("RGB"))
        else:
            array = np.asarray(image)
        start = time.perf_counter()
        result, _elapse = self.engine(array)
        latency = float(time.perf_counter() - start)
        boxes: list[dict] = []
        for item in result or []:
            polygon, text, score = item[0], item[1], item[2]
            bbox = polygon_to_bbox(polygon)
            boxes.append(
                {
                    "text": str(text),
                    "score": float(score),
                    "bbox": [float(v) for v in bbox],
                    "x": (bbox[0] + bbox[2]) / 2.0,
                    "y": (bbox[1] + bbox[3]) / 2.0,
                }
            )
        return boxes, latency


def sort_ocr_boxes(boxes: list[dict]) -> list[dict]:
    """Sort OCR boxes in reading order (rows top-to-bottom, left-to-right)."""
    items = [dict(box) for box in boxes if str(box.get("text", "")).strip()]
    if not items:
        return []
    heights = [
        max(1.0, float(box["bbox"][3]) - float(box["bbox"][1])) for box in items
    ]
    tolerance = max(6.0, 0.6 * float(np.median(heights)))
    ordered = sorted(items, key=lambda b: (float(b["y"]), float(b["x"])))
    rows: list[dict] = []
    for box in ordered:
        cy = float(box["y"])
        placed = False
        for row in rows:
            if abs(cy - row["cy"]) <= tolerance:
                row["boxes"].append(box)
                row["cy"] = sum(float(b["y"]) for b in row["boxes"]) / len(
                    row["boxes"]
                )
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "boxes": [box]})
    rows.sort(key=lambda row: row["cy"])
    result: list[dict] = []
    for row in rows:
        result.extend(sorted(row["boxes"], key=lambda b: float(b["x"])))
    return result


# --- coordinate mapping ----------------------------------------------------


def clamp_point(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    """Clamp a point to integer pixel coordinates inside ``width x height``."""
    w = max(1, int(width))
    h = max(1, int(height))
    cx = int(round(min(max(float(x), 0.0), float(w - 1))))
    cy = int(round(min(max(float(y), 0.0), float(h - 1))))
    return cx, cy


def map_screenshot_to_viewport(
    x: float,
    y: float,
    image_size: tuple[int, int],
    viewport_size: tuple[int, int],
) -> tuple[int, int]:
    """Map screenshot pixel coordinates to viewport (CSS pixel) coordinates."""
    img_w = max(1, int(image_size[0]))
    img_h = max(1, int(image_size[1]))
    vp_w = max(1, int(viewport_size[0]))
    vp_h = max(1, int(viewport_size[1]))
    scale_x = float(vp_w) / float(img_w)
    scale_y = float(vp_h) / float(img_h)
    return clamp_point(float(x) * scale_x, float(y) * scale_y, vp_w, vp_h)


# --- action parsing --------------------------------------------------------


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S | re.I).strip()


_NUM_QUOTE_RE = re.compile(
    r'("(?:x|y|dy|delta|amount)"\s*:\s*-?\d+(?:\.\d+)?)"'
)


def _loads_lenient(candidate: str) -> dict | None:
    for attempt in (candidate, _NUM_QUOTE_RE.sub(r"\1", candidate)):
        try:
            obj = json.loads(attempt)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _extract_json_object(text: str) -> dict | None:
    cleaned = _strip_think(text)
    if not cleaned:
        return None
    candidates: list[str] = [cleaned]
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S | re.I):
        candidates.append(match.group(1).strip())
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        obj = _loads_lenient(candidate)
        if obj is not None:
            return obj
    for match in re.finditer(r"\{[^{}]*\}", cleaned, flags=re.S):
        obj = _loads_lenient(match.group(0))
        if obj is not None:
            return obj
    return None


def parse_action(text: str) -> dict:
    """Parse one LLM reply into a validated action dict."""
    obj = _extract_json_object(text)
    if obj is None:
        return {
            "action": "invalid",
            "parse_ok": False,
            "error": "no JSON object found",
        }
    action = str(obj.get("action", "")).strip().lower()
    if action not in _ACTION_TYPES:
        return {
            "action": "invalid",
            "parse_ok": False,
            "error": f"unknown action: {action!r}",
        }
    if action == "click":
        try:
            x = float(obj["x"])
            y = float(obj["y"])
        except (KeyError, TypeError, ValueError):
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": "click requires numeric x and y",
            }
        if not (math.isfinite(x) and math.isfinite(y)):
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": "click coordinates must be finite",
            }
        return {"action": "click", "x": x, "y": y, "parse_ok": True, "error": None}
    if action == "type":
        if "text" not in obj or not isinstance(obj["text"], str):
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": "type requires string text",
            }
        return {
            "action": "type",
            "text": obj["text"],
            "parse_ok": True,
            "error": None,
        }
    if action == "scroll":
        raw_dy = None
        for key in ("dy", "delta", "amount"):
            if key in obj:
                raw_dy = obj[key]
                break
        try:
            dy = float(raw_dy)
        except (TypeError, ValueError):
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": "scroll requires numeric dy",
            }
        if not math.isfinite(dy):
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": "scroll dy must be finite",
            }
        return {"action": "scroll", "dy": dy, "parse_ok": True, "error": None}
    return {"action": "done", "parse_ok": True, "error": None}


# --- policy prompt and policies --------------------------------------------


def _format_history_item(item: dict) -> str:
    action = str(item.get("action", "invalid"))
    executed = item.get("executed") or {}
    result = str(item.get("result", ""))
    if action == "click":
        return f"click ({executed.get('x')}, {executed.get('y')}) -> {result}"
    if action == "type":
        text = str(executed.get("text", ""))
        if len(text) > 40:
            text = text[:40] + "..."
        return f'type "{text}" -> {result}'
    if action == "scroll":
        return f"scroll {executed.get('dy')} -> {result}"
    if action == "done":
        return "done"
    return f"invalid -> {result}"


def build_policy_prompt(obs: dict) -> str:
    """Build the compact policy prompt from goal + OCR/DOM elements."""
    goal = str(obs.get("goal", ""))
    elements = obs.get("elements") or []
    step = int(obs.get("step", 1))
    max_steps = int(obs.get("max_steps", DEFAULT_MAX_STEPS))
    viewport = obs.get("viewport") or DEFAULT_VIEWPORT
    width, height = int(viewport[0]), int(viewport[1])
    lines = [
        "You are a computer-use agent controlling a web browser.",
        f"Goal: {goal}",
        f"Screen: {width}x{height} pixels. Step {step} of {max_steps}.",
        "Visible elements (text @ center x,y):",
    ]
    if elements:
        for index, element in enumerate(elements[:MAX_PROMPT_ELEMENTS], start=1):
            text = (
                str(element.get("text", ""))
                .replace('"', "'")
                .replace("\n", " ")
                .strip()
            )
            cx = int(round(float(element.get("x", 0.0))))
            cy = int(round(float(element.get("y", 0.0))))
            lines.append(f'{index}. "{text}" @ ({cx}, {cy})')
    else:
        lines.append("(no elements detected)")
    history = obs.get("history") or []
    if history:
        lines.append("Recent actions:")
        for item in history[-4:]:
            lines.append(f"- {_format_history_item(item)}")
    lines.extend(
        [
            "Rules:",
            '- To click an element, reply {"action":"click","x":<int>,"y":<int>} using the center coordinates of that element.',
            '- If the last action clicked a text field and the goal asks to enter or type text, reply {"action":"type","text":"<text>"} with the text from the goal.',
            '- If the element you need is not visible in the list, reply {"action":"scroll","dy":500}.',
            '- Reply {"action":"done"} only when the goal is complete.',
            "Reply with exactly one JSON object and nothing else.",
        ]
    )
    return "\n".join(lines)


class OllamaClient:
    """Minimal stdlib Ollama /api/generate client."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_LLM_MODEL,
        timeout: float = DEFAULT_OLLAMA_TIMEOUT,
        transport=None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model)
        self.timeout = float(timeout)
        self.transport = transport

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        url = f"{self.base_url}{path}"
        effective_timeout = float(timeout if timeout is not None else self.timeout)
        if self.transport is not None:
            return self.transport(url, payload, effective_timeout)
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=effective_timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"ollama request failed: {type(exc).__name__}: {exc}"
            ) from exc

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        num_predict: int = 96,
        temperature: float = 0.0,
        seed: int = 42,
        think: bool = False,
        timeout: float | None = None,
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "prompt": str(prompt),
            "stream": False,
            "think": bool(think),
            "options": {
                "temperature": float(temperature),
                "seed": int(seed),
                "num_predict": int(num_predict),
            },
        }
        if system:
            payload["system"] = str(system)
        start = time.perf_counter()
        data = self._post("/api/generate", payload, timeout=timeout)
        elapsed = float(time.perf_counter() - start)
        return {
            "text": str(data.get("response", "") or "").strip(),
            "elapsed_s": elapsed,
            "total_duration_s": float(data.get("total_duration", 0) or 0) / 1e9,
            "load_duration_s": float(data.get("load_duration", 0) or 0) / 1e9,
            "eval_count": data.get("eval_count"),
            "model": self.model,
        }

    def warmup(self, timeout: float = DEFAULT_WARMUP_TIMEOUT) -> dict:
        return self.generate(
            "Reply with the single word OK.",
            num_predict=4,
            temperature=0.0,
            seed=42,
            think=False,
            timeout=timeout,
        )


class OllamaPolicy:
    """LLM policy: goal + OCR elements -> one JSON browser action."""

    needs_observation = True
    abort_on_error = True

    def __init__(
        self,
        client: OllamaClient,
        num_predict: int = 96,
        seed: int = 42,
    ) -> None:
        self.client = client
        self.num_predict = int(num_predict)
        self.seed = int(seed)
        self.calls = 0
        self.errors = 0
        self.max_load_duration_s = 0.0
        self.total_eval_count = 0

    def act(self, obs: dict) -> dict:
        prompt = build_policy_prompt(obs)
        self.calls += 1
        try:
            out = self.client.generate(
                prompt,
                num_predict=self.num_predict,
                temperature=0.0,
                seed=self.seed,
                think=False,
            )
        except Exception as exc:
            self.errors += 1
            return {
                "action": "invalid",
                "parse_ok": False,
                "error": f"ollama error: {type(exc).__name__}: {exc}",
                "latency_s": 0.0,
                "raw": "",
                "model": self.client.model,
            }
        self.max_load_duration_s = max(
            self.max_load_duration_s, float(out.get("load_duration_s", 0.0))
        )
        if out.get("eval_count"):
            self.total_eval_count += int(out["eval_count"])
        parsed = parse_action(out["text"])
        parsed["latency_s"] = float(out["elapsed_s"])
        parsed["raw"] = out["text"]
        parsed["model"] = out["model"]
        parsed["eval_count"] = out.get("eval_count")
        parsed["load_duration_s"] = float(out.get("load_duration_s", 0.0))
        return parsed


class RandomPolicy:
    """Seeded random-click baseline over the observed elements."""

    needs_observation = True

    def __init__(self, seed: int = 0, stop_prob: float = 0.1) -> None:
        self.rng = random.Random(int(seed))
        self.stop_prob = float(stop_prob)

    def act(self, obs: dict) -> dict:
        elements = obs.get("elements") or []
        if not elements or self.rng.random() < self.stop_prob:
            return {
                "action": "done",
                "latency_s": 0.0,
                "raw": "",
                "parse_ok": True,
                "error": None,
            }
        element = self.rng.choice(elements)
        return {
            "action": "click",
            "x": float(element["x"]),
            "y": float(element["y"]),
            "latency_s": 0.0,
            "raw": "",
            "parse_ok": True,
            "error": None,
        }


class NoOpPolicy:
    """No-op baseline: always reports done without acting."""

    needs_observation = False

    def act(self, obs: dict) -> dict:
        return {
            "action": "done",
            "latency_s": 0.0,
            "raw": "",
            "parse_ok": True,
            "error": None,
        }


# --- browser ---------------------------------------------------------------

DOM_ELEMENTS_JS = r"""
() => {
  const selector = 'button, a, input, label, h1, h2, h3, p, [role="button"]';
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(selector)) {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (r.bottom <= 0 || r.top >= window.innerHeight || r.right <= 0 || r.left >= window.innerWidth) continue;
    let text = '';
    if (el.tagName === 'INPUT') {
      text = el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.value || '';
    } else {
      text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    }
    if (!text) continue;
    const key = text + '@' + Math.round(r.left) + ',' + Math.round(r.top);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      text: text,
      x: r.left + r.width / 2,
      y: r.top + r.height / 2,
      bbox: [r.left, r.top, r.right, r.bottom],
      tag: el.tagName.toLowerCase(),
    });
  }
  return out;
}
"""


class BrowserSession:
    """Playwright + system Chrome headless session."""

    def __init__(
        self,
        chrome_path: str | None = None,
        headless: bool = True,
        viewport: tuple[int, int] = DEFAULT_VIEWPORT,
    ) -> None:
        self.chrome_path = (
            chrome_path or os.environ.get("CHROME_PATH") or DEFAULT_CHROME_PATH
        )
        self.headless = bool(headless)
        self.viewport = (int(viewport[0]), int(viewport[1]))
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    @property
    def viewport_size(self) -> tuple[int, int]:
        return self.viewport

    def start(self) -> "BrowserSession":
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(
                executable_path=self.chrome_path,
                headless=self.headless,
            )
            self._context = self._browser.new_context(
                viewport={"width": self.viewport[0], "height": self.viewport[1]},
                device_scale_factor=1,
            )
            self._page = self._context.new_page()
            self._page.set_default_timeout(15000)
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        for obj in (self._context, self._browser):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

    def __enter__(self) -> "BrowserSession":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def goto(self, url: str) -> None:
        self._page.goto(url, wait_until="load", timeout=30000)
        self._page.wait_for_timeout(120)

    def screenshot_png(self) -> bytes:
        return self._page.screenshot(type="png")

    def click(self, x: float, y: float) -> None:
        self._page.mouse.click(float(x), float(y))
        try:
            self._page.wait_for_load_state("load", timeout=5000)
        except Exception:
            pass
        self._page.wait_for_timeout(180)

    def type_text(self, text: str) -> None:
        self._page.keyboard.type(str(text), delay=8)
        self._page.wait_for_timeout(120)

    def scroll(self, dy: float) -> None:
        self._page.mouse.wheel(0, float(dy))
        self._page.wait_for_timeout(350)

    def verify(self, js: str) -> bool:
        try:
            return bool(self._page.evaluate(js))
        except Exception:
            return False

    def dom_elements(self) -> list[dict]:
        return list(self._page.evaluate(DOM_ELEMENTS_JS) or [])

    def current_url(self) -> str:
        return str(self._page.url)


# --- episode loop ----------------------------------------------------------


def run_task_episode(
    task: dict,
    browser,
    policy,
    ocr_fn=None,
    base_url: str = "",
    max_steps: int | None = None,
    observation_mode: str = "ocr",
    seed: int = DEFAULT_SEED,
    screenshot_dir: str | Path | None = None,
) -> dict:
    """Run one task episode: observe -> policy -> act -> verify, up to max_steps."""
    if observation_mode not in ("ocr", "dom"):
        raise ValueError(f"unknown observation_mode: {observation_mode!r}")
    steps_limit = int(
        max_steps if max_steps is not None else task.get("max_steps", DEFAULT_MAX_STEPS)
    )
    start_url = str(base_url).rstrip("/") + str(task["start_path"])
    browser.goto(start_url)
    viewport = tuple(getattr(browser, "viewport_size", DEFAULT_VIEWPORT))
    history: list[dict] = []
    steps: list[dict] = []
    success = False
    stopped_reason = "max_steps"
    policy_error: str | None = None
    needs_observation = bool(getattr(policy, "needs_observation", True))
    episode_start = time.perf_counter()
    shot_index = 0
    for step in range(1, steps_limit + 1):
        step_start = time.perf_counter()
        ocr_latency = 0.0
        image_size = viewport
        elements: list[dict] = []
        if observation_mode == "dom":
            elements = list(browser.dom_elements())
        elif needs_observation:
            png = browser.screenshot_png()
            image = Image.open(io.BytesIO(png)).convert("RGB")
            image_size = image.size
            if screenshot_dir is not None:
                shot_index += 1
                out_dir = Path(screenshot_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                image.save(out_dir / f"{task['id']}_step{shot_index}.png")
            if ocr_fn is None:
                raise RuntimeError("ocr_fn is required for OCR observation mode")
            elements, ocr_latency = ocr_fn(image)
            elements = sort_ocr_boxes(elements)
        obs = {
            "task_id": task.get("id", ""),
            "goal": task.get("goal", ""),
            "elements": elements,
            "step": step,
            "max_steps": steps_limit,
            "viewport": viewport,
            "history": list(history[-4:]),
        }
        policy_out = policy.act(obs)
        action = str(policy_out.get("action", "invalid"))
        llm_latency = float(policy_out.get("latency_s", 0.0))
        if policy_out.get("error") and action == "invalid" and policy_error is None:
            policy_error = str(policy_out.get("error"))
        action_start = time.perf_counter()
        executed: dict
        if action == "click":
            x, y = map_screenshot_to_viewport(
                policy_out["x"], policy_out["y"], image_size, viewport
            )
            browser.click(x, y)
            executed = {"action": "click", "x": x, "y": y}
            result = f"clicked at ({x}, {y})"
        elif action == "type":
            text = str(policy_out["text"])
            browser.type_text(text)
            executed = {"action": "type", "text": text}
            result = f"typed {len(text)} characters"
        elif action == "scroll":
            dy = int(round(float(policy_out["dy"])))
            browser.scroll(dy)
            executed = {"action": "scroll", "dy": dy}
            result = f"scrolled {dy}"
        elif action == "done":
            executed = {"action": "done"}
            result = "done"
        else:
            executed = {"action": "invalid"}
            result = f"invalid action: {policy_out.get('error', 'unknown')}"
        action_latency = float(time.perf_counter() - action_start)
        try:
            verified = bool(browser.verify(task["verify_js"]))
        except Exception:
            verified = False
        step_latency = float(time.perf_counter() - step_start)
        steps.append(
            {
                "step": step,
                "action": action,
                "executed": executed,
                "raw_response": str(policy_out.get("raw", "")),
                "parse_ok": bool(
                    policy_out.get("parse_ok", action != "invalid")
                ),
                "error": policy_out.get("error"),
                "num_elements": len(elements),
                "ocr_latency_s": float(ocr_latency),
                "llm_latency_s": llm_latency,
                "action_latency_s": action_latency,
                "step_latency_s": step_latency,
                "verified": verified,
                "result": result,
            }
        )
        history.append({"action": action, "executed": executed, "result": result})
        if verified:
            success = True
            stopped_reason = "verified"
            break
        if action == "done":
            stopped_reason = "done_unverified"
            break
        if (
            action == "invalid"
            and str(policy_out.get("error", "")).startswith("ollama error")
            and bool(getattr(policy, "abort_on_error", False))
        ):
            stopped_reason = "policy_error"
            break
    total_latency = float(time.perf_counter() - episode_start)
    final_url = None
    if hasattr(browser, "current_url"):
        try:
            final_url = browser.current_url()
        except Exception:
            final_url = None
    return {
        "task_id": str(task.get("id", "")),
        "goal": str(task.get("goal", "")),
        "success": bool(success),
        "steps_used": len(steps),
        "max_steps": steps_limit,
        "stopped_reason": stopped_reason,
        "policy_error": policy_error,
        "total_latency_s": total_latency,
        "final_url": final_url,
        "steps": steps,
    }


# --- OCR accuracy ----------------------------------------------------------


def compare_ocr_to_dom(boxes: list[dict], dom_elements: list[dict]) -> dict:
    """Compare OCR boxes with DOM ground-truth text elements."""
    records: list[dict] = []
    for element in dom_elements:
        ref = _norm_text(element.get("text", ""))
        if not ref:
            continue
        bbox = element.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        matched = []
        for box in boxes:
            bx = float(box.get("x", 0.0))
            by = float(box.get("y", 0.0))
            if (
                float(bbox[0]) - 4.0 <= bx <= float(bbox[2]) + 4.0
                and float(bbox[1]) - 4.0 <= by <= float(bbox[3]) + 4.0
            ):
                matched.append(box)
        matched = sort_ocr_boxes(matched)
        hyp = " ".join(_norm_text(b.get("text", "")) for b in matched).strip()
        records.append(
            {
                "ref": ref,
                "hyp": hyp,
                "cer": char_error_rate(ref, hyp),
                "exact": hyp == ref,
            }
        )
    n = len(records)
    return {
        "n": n,
        "exact_match_rate": (
            sum(1 for r in records if r["exact"]) / n if n else 0.0
        ),
        "mean_cer": _mean([float(r["cer"]) for r in records]),
        "records": records,
    }


def evaluate_ocr_accuracy(
    tasks: list[dict] | tuple[dict, ...],
    browser,
    ocr_fn,
    base_url: str = "",
    screenshot_dir: str | Path | None = None,
) -> dict:
    """Measure OCR text accuracy and target-label detection per task."""
    per_task: list[dict] = []
    all_records: list[dict] = []
    latencies: list[float] = []
    box_counts: list[int] = []
    target_total = 0
    target_hits = 0
    for task in tasks:
        probe_paths = list(task.get("probe_paths") or [task["start_path"]])
        screens: list[dict] = []
        for index, path in enumerate(probe_paths):
            browser.goto(str(base_url).rstrip("/") + str(path))
            png = browser.screenshot_png()
            image = Image.open(io.BytesIO(png)).convert("RGB")
            boxes, latency = ocr_fn(image)
            boxes = sort_ocr_boxes(boxes)
            dom = list(browser.dom_elements())
            screens.append(
                {
                    "path": str(path),
                    "boxes": boxes,
                    "dom": dom,
                    "latency_s": float(latency),
                }
            )
            latencies.append(float(latency))
            box_counts.append(len(boxes))
            if task.get("target_below_fold") and index == 0:
                browser.scroll(3000)
                png2 = browser.screenshot_png()
                image2 = Image.open(io.BytesIO(png2)).convert("RGB")
                boxes2, latency2 = ocr_fn(image2)
                boxes2 = sort_ocr_boxes(boxes2)
                dom2 = list(browser.dom_elements())
                screens.append(
                    {
                        "path": f"{path}#scrolled",
                        "boxes": boxes2,
                        "dom": dom2,
                        "latency_s": float(latency2),
                    }
                )
                latencies.append(float(latency2))
                box_counts.append(len(boxes2))
        first = screens[0]
        text_metrics = compare_ocr_to_dom(first["boxes"], first["dom"])
        all_records.extend(text_metrics["records"])
        all_text = " ".join(
            _norm_text(box.get("text", ""))
            for screen in screens
            for box in screen["boxes"]
        )
        task_targets = {}
        for target in task.get("target_texts", []):
            hit = _norm_text(target) in all_text
            task_targets[str(target)] = bool(hit)
            target_total += 1
            target_hits += 1 if hit else 0
        per_task.append(
            {
                "task_id": str(task["id"]),
                "screens": [
                    {
                        "path": screen["path"],
                        "num_boxes": len(screen["boxes"]),
                        "ocr_latency_s": screen["latency_s"],
                        "texts": [box["text"] for box in screen["boxes"]],
                    }
                    for screen in screens
                ],
                "text_exact_match_rate": text_metrics["exact_match_rate"],
                "text_mean_cer": text_metrics["mean_cer"],
                "num_dom_elements": text_metrics["n"],
                "target_detected": task_targets,
            }
        )
    n_records = len(all_records)
    return {
        "available": True,
        "blocked": False,
        "error": None,
        "engine": "rapidocr_onnxruntime",
        "num_tasks": len(per_task),
        "num_screens": len(latencies),
        "overall": {
            "n": n_records,
            "exact_match_rate": (
                sum(1 for r in all_records if r["exact"]) / n_records
                if n_records
                else 0.0
            ),
            "mean_cer": _mean([float(r["cer"]) for r in all_records]),
            "mean_ocr_latency_s": _mean(latencies),
            "median_ocr_latency_s": _percentile(latencies, 50),
            "p95_ocr_latency_s": _percentile(latencies, 95),
            "mean_boxes_per_screen": _mean([float(c) for c in box_counts]),
        },
        "target_detection": {
            "total": target_total,
            "hits": target_hits,
            "rate": (target_hits / target_total) if target_total else 0.0,
        },
        "per_task": per_task,
    }


# --- summaries -------------------------------------------------------------


def summarize_episodes(episodes: list[dict]) -> dict:
    n = len(episodes)
    if n == 0:
        return {
            "num_tasks": 0,
            "successes": 0,
            "success_rate": 0.0,
            "mean_steps": 0.0,
            "total_steps": 0,
            "mean_step_latency_s": 0.0,
            "median_step_latency_s": 0.0,
            "p95_step_latency_s": 0.0,
            "mean_ocr_latency_s": 0.0,
            "mean_llm_latency_s": 0.0,
            "median_llm_latency_s": 0.0,
            "p95_llm_latency_s": 0.0,
            "parse_failure_rate": 0.0,
            "mean_total_latency_s": 0.0,
            "total_latency_s": 0.0,
        }
    successes = sum(1 for e in episodes if e.get("success"))
    steps = [int(e.get("steps_used", 0)) for e in episodes]
    step_records = [s for e in episodes for s in e.get("steps", [])]
    ocr_lat = [
        float(s["ocr_latency_s"])
        for s in step_records
        if float(s.get("ocr_latency_s", 0.0)) > 0.0
    ]
    llm_lat = [
        float(s["llm_latency_s"])
        for s in step_records
        if float(s.get("llm_latency_s", 0.0)) > 0.0
    ]
    step_lat = [float(s.get("step_latency_s", 0.0)) for s in step_records]
    parse_failures = sum(1 for s in step_records if not s.get("parse_ok", True))
    total_lat = [float(e.get("total_latency_s", 0.0)) for e in episodes]
    return {
        "num_tasks": n,
        "successes": successes,
        "success_rate": successes / n,
        "mean_steps": _mean([float(s) for s in steps]),
        "total_steps": len(step_records),
        "mean_step_latency_s": _mean(step_lat),
        "median_step_latency_s": _percentile(step_lat, 50),
        "p95_step_latency_s": _percentile(step_lat, 95),
        "mean_ocr_latency_s": _mean(ocr_lat),
        "mean_llm_latency_s": _mean(llm_lat),
        "median_llm_latency_s": _percentile(llm_lat, 50),
        "p95_llm_latency_s": _percentile(llm_lat, 95),
        "parse_failure_rate": (
            parse_failures / len(step_records) if step_records else 0.0
        ),
        "mean_total_latency_s": _mean(total_lat),
        "total_latency_s": float(sum(total_lat)),
    }


def build_tasks_payload(tasks: list[dict] | tuple[dict, ...], config: dict) -> dict:
    return {
        "phase": 11,
        "suite": "computer_use",
        "seed": int(config.get("seed", DEFAULT_SEED)),
        "viewport": list(config.get("viewport", DEFAULT_VIEWPORT)),
        "app": {
            "server": "python http.server (ThreadingHTTPServer on 127.0.0.1)",
            "routes": sorted(build_app_pages().keys()),
        },
        "tasks": [
            {
                "id": str(task["id"]),
                "category": str(task["category"]),
                "goal": str(task["goal"]),
                "start_path": str(task["start_path"]),
                "max_steps": int(task.get("max_steps", DEFAULT_MAX_STEPS)),
                "verify_js": str(task["verify_js"]),
                "target_texts": list(task.get("target_texts", [])),
                "target_below_fold": bool(task.get("target_below_fold", False)),
                "probe_paths": list(
                    task.get("probe_paths") or [task["start_path"]]
                ),
            }
            for task in tasks
        ],
    }


def build_verdict(summary: dict) -> str:
    if summary.get("blocked"):
        return f"Blocked: {summary.get('blocked_reason', 'unknown')}"
    parts: list[str] = []
    if "llm_ocr_success_rate" in summary:
        parts.append(
            "Real computer-use loop (Playwright + RapidOCR + "
            f"{summary.get('llm_model', DEFAULT_LLM_MODEL)}): "
            f"{summary['llm_ocr_successes']}/{summary['num_tasks']} tasks solved "
            f"({summary['llm_ocr_success_rate']:.1%}), mean "
            f"{summary['llm_ocr_mean_steps']:.2f} steps, "
            f"{summary['llm_ocr_mean_llm_latency_s']:.2f}s LLM/step, "
            f"{summary['llm_ocr_mean_ocr_latency_s']:.2f}s OCR/step"
        )
    if "dom_oracle_success_rate" in summary:
        parts.append(
            f"DOM-oracle baseline {summary['dom_oracle_successes']}/{summary['num_tasks']} "
            f"({summary['dom_oracle_success_rate']:.1%})"
        )
    if "noop_success_rate" in summary:
        parts.append(
            f"no-op {summary['noop_successes']}/{summary['num_tasks']} "
            f"({summary['noop_success_rate']:.1%})"
        )
    if "random_success_rate" in summary:
        parts.append(
            f"random-click {summary['random_successes']}/{summary['num_tasks']} "
            f"({summary['random_success_rate']:.1%})"
        )
    if "ocr_text_exact_match_rate" in summary:
        parts.append(
            f"OCR text exact match {summary['ocr_text_exact_match_rate']:.1%}, "
            f"CER {summary['ocr_text_mean_cer']:.3f}, target detection "
            f"{summary['ocr_target_detection_rate']:.1%}"
        )
    return "; ".join(parts) + "." if parts else "No stages ran."


# --- orchestration ---------------------------------------------------------


def _write_json(path: str | Path | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _default_caveats(summary: dict, config: dict) -> list[str]:
    caveats = [
        "Tasks run against a local self-contained HTML/JS app served by Python http.server on 127.0.0.1, not real websites; DOM state (clicked flag, input value, URL, checkbox) is the success oracle.",
        "The OCR policy observes only screenshot pixels through RapidOCR text boxes (text + center coordinates); the DOM-oracle baseline uses the same LLM policy with DOM text + bounding boxes instead of OCR, so it measures the cost of OCR errors and is not a deployable policy.",
        "RapidOCR (PP-OCRv3 ONNX) runs on CPU on a shared machine that was under heavy load from other agents during the run; OCR latency and step latency are noisy and should be read as upper bounds.",
        f"LLM policy is Ollama {config.get('llm_model', DEFAULT_LLM_MODEL)} with think=false, temperature 0, seed {config.get('llm_seed', 42)}, num_predict {config.get('num_predict', 96)}; single deterministic run over {summary.get('num_tasks', 0)} tasks without confidence intervals.",
        f"Random-click baseline picks a random OCR element center (10% chance to stop per step) and never types or scrolls; it runs with max_steps={config.get('random_max_steps', DEFAULT_RANDOM_MAX_STEPS)} to bound OCR cost. No-op baseline always replies done.",
        "Screenshots are captured at device_scale_factor=1 (CSS pixels); map_screenshot_to_viewport scales screenshot pixels to viewport pixels and clamps to bounds, so non-1.0 scale factors are handled but not exercised by the default run.",
        "OCR accuracy compares OCR boxes whose centers fall inside each visible DOM element's bounding box against that element's normalized text (exact match and character error rate); target detection checks whether each task's target label appears in OCR text on the initial screen (plus a scrolled or destination screen where the task defines one).",
    ]
    if summary.get("llm_warmup_s"):
        caveats.append(
            f"Ollama warmup (model load) took {summary['llm_warmup_s']:.1f}s under shared load; the first LLM call includes model load time, later calls do not."
        )
    if summary.get("llm_ocr_blocked"):
        caveats.append(
            f"LLM OCR policy was blocked: {summary.get('llm_ocr_error')}"
        )
    if summary.get("dom_oracle_blocked"):
        caveats.append(
            f"DOM-oracle baseline was blocked: {summary.get('dom_oracle_error')}"
        )
    if summary.get("ocr_accuracy_blocked"):
        caveats.append(
            f"OCR accuracy stage was blocked: {summary.get('ocr_accuracy_error')}"
        )
    return caveats


def _assemble_summary(
    result: dict, model: str, llm_warmup_s: float, run_start: float
) -> None:
    """Fill result['summary'], ['verdict'], and ['caveats'] from completed stages."""
    task_ids = result.get("config", {}).get("task_ids", [])
    summary: dict = {
        "num_tasks": len(task_ids),
        "llm_model": str(model),
        "llm_warmup_s": float(llm_warmup_s),
    }
    llm_base = result["baselines"].get("llm_ocr") or {}
    if llm_base.get("available"):
        s = llm_base["summary"]
        summary.update(
            {
                "llm_ocr_successes": s["successes"],
                "llm_ocr_success_rate": s["success_rate"],
                "llm_ocr_mean_steps": s["mean_steps"],
                "llm_ocr_total_steps": s["total_steps"],
                "llm_ocr_mean_step_latency_s": s["mean_step_latency_s"],
                "llm_ocr_median_step_latency_s": s["median_step_latency_s"],
                "llm_ocr_p95_step_latency_s": s["p95_step_latency_s"],
                "llm_ocr_mean_ocr_latency_s": s["mean_ocr_latency_s"],
                "llm_ocr_mean_llm_latency_s": s["mean_llm_latency_s"],
                "llm_ocr_median_llm_latency_s": s["median_llm_latency_s"],
                "llm_ocr_p95_llm_latency_s": s["p95_llm_latency_s"],
                "llm_ocr_parse_failure_rate": s["parse_failure_rate"],
                "llm_ocr_mean_total_latency_s": s["mean_total_latency_s"],
                "llm_ocr_max_load_duration_s": s.get("max_load_duration_s", 0.0),
                "llm_ocr_total_eval_count": s.get("total_eval_count", 0),
            }
        )
    else:
        summary["llm_ocr_blocked"] = bool(llm_base.get("blocked", False))
        summary["llm_ocr_skipped"] = bool(llm_base.get("skipped", False))
        summary["llm_ocr_error"] = llm_base.get("error")
    dom_base = result["baselines"].get("dom_oracle") or {}
    if dom_base.get("available"):
        s = dom_base["summary"]
        summary.update(
            {
                "dom_oracle_successes": s["successes"],
                "dom_oracle_success_rate": s["success_rate"],
                "dom_oracle_mean_steps": s["mean_steps"],
                "dom_oracle_mean_llm_latency_s": s["mean_llm_latency_s"],
                "dom_oracle_parse_failure_rate": s["parse_failure_rate"],
            }
        )
    else:
        summary["dom_oracle_blocked"] = bool(dom_base.get("blocked", False))
        summary["dom_oracle_skipped"] = bool(dom_base.get("skipped", False))
        summary["dom_oracle_error"] = dom_base.get("error")
    noop_base = result["baselines"].get("noop") or {}
    if noop_base.get("available"):
        s = noop_base["summary"]
        summary.update(
            {
                "noop_successes": s["successes"],
                "noop_success_rate": s["success_rate"],
            }
        )
    random_base = result["baselines"].get("random") or {}
    if random_base.get("available"):
        s = random_base["summary"]
        summary.update(
            {
                "random_successes": s["successes"],
                "random_success_rate": s["success_rate"],
                "random_mean_steps": s["mean_steps"],
            }
        )
    else:
        summary["random_blocked"] = bool(random_base.get("blocked", False))
        summary["random_skipped"] = bool(random_base.get("skipped", False))
        summary["random_error"] = random_base.get("error")
    ocr_acc = result["ocr_accuracy"]
    if ocr_acc.get("available"):
        summary.update(
            {
                "ocr_text_exact_match_rate": ocr_acc["overall"]["exact_match_rate"],
                "ocr_text_mean_cer": ocr_acc["overall"]["mean_cer"],
                "ocr_mean_latency_s": ocr_acc["overall"]["mean_ocr_latency_s"],
                "ocr_median_latency_s": ocr_acc["overall"]["median_ocr_latency_s"],
                "ocr_p95_latency_s": ocr_acc["overall"]["p95_ocr_latency_s"],
                "ocr_mean_boxes_per_screen": ocr_acc["overall"]["mean_boxes_per_screen"],
                "ocr_num_screens": ocr_acc["num_screens"],
                "ocr_num_text_elements": ocr_acc["overall"]["n"],
                "ocr_target_detection_rate": ocr_acc["target_detection"]["rate"],
                "ocr_target_detection_hits": ocr_acc["target_detection"]["hits"],
                "ocr_target_detection_total": ocr_acc["target_detection"]["total"],
            }
        )
    else:
        summary["ocr_accuracy_blocked"] = bool(ocr_acc.get("blocked", False))
        summary["ocr_accuracy_skipped"] = bool(ocr_acc.get("skipped", False))
        summary["ocr_accuracy_error"] = ocr_acc.get("error")
    summary["total_runtime_s"] = float(time.perf_counter() - run_start)
    summary["total_runtime_s"] = float(time.perf_counter() - run_start)
    result["summary"] = summary
    result["verdict"] = build_verdict(summary)
    result["caveats"] = _default_caveats(summary, result.get("config", {}))


def run_computer_use_eval(
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    chrome_path: str | None = None,
    headless: bool = True,
    viewport: tuple[int, int] = DEFAULT_VIEWPORT,
    max_steps: int = DEFAULT_MAX_STEPS,
    random_max_steps: int = DEFAULT_RANDOM_MAX_STEPS,
    seed: int = DEFAULT_SEED,
    task_ids: list[str] | None = None,
    skip_llm: bool = False,
    skip_dom_oracle: bool = False,
    skip_random: bool = False,
    skip_noop: bool = False,
    skip_ocr_accuracy: bool = False,
    screenshot_dir: str | Path | None = None,
    results_path: str | Path | None = DEFAULT_RESULTS,
    tasks_out_path: str | Path | None = DEFAULT_TASKS_OUT,
    browser=None,
    ocr_fn=None,
    llm_policy=None,
    random_policy_factory=None,
    noop_policy=None,
    warmup: bool = True,
    write_files: bool = True,
    reuse_results_path: str | Path | None = None,
) -> dict:
    """Run the full Phase 11 computer-use evaluation and write results JSON."""
    run_start = time.perf_counter()
    tasks = [
        dict(task)
        for task in TASKS
        if task_ids is None or task["id"] in set(task_ids)
    ]
    if not tasks:
        raise ValueError("no tasks selected")
    config = {
        "seed": int(seed),
        "llm_model": str(model),
        "llm_seed": 42,
        "num_predict": 96,
        "ollama_url": str(ollama_url),
        "chrome_path": str(chrome_path or os.environ.get("CHROME_PATH") or DEFAULT_CHROME_PATH),
        "headless": bool(headless),
        "viewport": [int(viewport[0]), int(viewport[1])],
        "max_steps": int(max_steps),
        "random_max_steps": int(random_max_steps),
        "task_ids": [task["id"] for task in tasks],
        "skip_llm": bool(skip_llm),
        "skip_dom_oracle": bool(skip_dom_oracle),
        "skip_random": bool(skip_random),
        "skip_noop": bool(skip_noop),
        "skip_ocr_accuracy": bool(skip_ocr_accuracy),
        "screenshot_dir": str(screenshot_dir) if screenshot_dir else None,
        "reuse_results_path": str(reuse_results_path) if reuse_results_path else None,
    }
    result: dict = {
        "verdict": "",
        "summary": {},
        "config": config,
        "browser": {"available": False, "blocked": True, "error": None},
        "tasks": [],
        "baselines": {},
        "ocr_accuracy": {
            "available": False,
            "blocked": True,
            "error": None,
        },
        "caveats": [],
    }
    existing: dict | None = None
    if reuse_results_path is not None:
        try:
            existing = json.loads(
                Path(reuse_results_path).read_text(encoding="utf-8")
            )
        except Exception:
            existing = None
    for task in tasks:
        task["max_steps"] = int(max_steps)
    tasks_payload = build_tasks_payload(tasks, config)
    if write_files:
        _write_json(tasks_out_path, tasks_payload)

    server = None
    base_url = ""
    own_browser = False
    browser_obj = browser
    try:
        server, base_url = start_app_server(build_app_pages())
        if browser_obj is None:
            try:
                browser_obj = BrowserSession(
                    chrome_path=chrome_path,
                    headless=headless,
                    viewport=viewport,
                )
                browser_obj.start()
                own_browser = True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                result["browser"] = {
                    "available": False,
                    "blocked": True,
                    "error": error,
                }
                result["summary"] = {
                    "blocked": True,
                    "blocked_reason": f"browser launch failed: {error}",
                    "num_tasks": len(tasks),
                }
                result["verdict"] = build_verdict(result["summary"])
                result["caveats"] = _default_caveats(result["summary"], config)
                return result
        result["browser"] = {
            "available": True,
            "blocked": False,
            "error": None,
            "engine": "playwright_system_chrome",
            "chrome_path": config["chrome_path"],
            "headless": bool(headless),
            "viewport": [int(viewport[0]), int(viewport[1])],
        }

        # --- OCR backend (lazy) ---
        ocr_backend = ocr_fn
        ocr_error: str | None = None
        needs_ocr = (not skip_ocr_accuracy) or (not skip_llm) or (not skip_random)
        if ocr_backend is None and needs_ocr:
            try:
                ocr_backend = RapidOCRBackend()
            except Exception as exc:
                ocr_error = f"RapidOCR unavailable: {type(exc).__name__}: {exc}"
                ocr_backend = None
        if ocr_backend is None and not skip_llm:
            ocr_error = ocr_error or "RapidOCR unavailable: ocr_fn is None"
        if ocr_backend is None and not skip_random:
            ocr_error = ocr_error or "RapidOCR unavailable: ocr_fn is None"

        # --- LLM policy (OCR observation) ---
        policy_obj = llm_policy
        llm_blocked_error: str | None = None
        llm_warmup_s = 0.0
        if skip_llm:
            reused = (existing or {}).get("baselines", {}).get("llm_ocr") or {}
            if reused.get("available"):
                result["baselines"]["llm_ocr"] = reused
            else:
                result["baselines"]["llm_ocr"] = {
                    "available": False,
                    "blocked": False,
                    "skipped": True,
                    "error": None,
                }
        else:
            if policy_obj is None:
                client = OllamaClient(
                    base_url=ollama_url,
                    model=model,
                    timeout=DEFAULT_OLLAMA_TIMEOUT,
                )
                policy_obj = OllamaPolicy(client=client)
                if warmup:
                    try:
                        warm = client.warmup()
                        llm_warmup_s = float(warm["elapsed_s"])
                    except Exception as exc:
                        llm_blocked_error = (
                            f"ollama warmup failed: {type(exc).__name__}: {exc}"
                        )
            if llm_blocked_error is not None:
                result["baselines"]["llm_ocr"] = {
                    "available": False,
                    "blocked": True,
                    "error": llm_blocked_error,
                }
            elif ocr_backend is None:
                result["baselines"]["llm_ocr"] = {
                    "available": False,
                    "blocked": True,
                    "error": ocr_error or "RapidOCR unavailable",
                }
            else:
                episodes: list[dict] = []
                blocked_error = None
                for task in tasks:
                    episode = run_task_episode(
                        task,
                        browser_obj,
                        policy_obj,
                        ocr_fn=ocr_backend,
                        base_url=base_url,
                        max_steps=max_steps,
                        observation_mode="ocr",
                        seed=seed,
                        screenshot_dir=screenshot_dir,
                    )
                    episodes.append(episode)
                    if (
                        str(episode.get("policy_error") or "").startswith("ollama error")
                        and not episode["success"]
                    ):
                        blocked_error = str(episode["policy_error"])
                        break
                summary = summarize_episodes(episodes)
                summary["available"] = True
                summary["blocked"] = False
                summary["error"] = None
                summary["model"] = str(
                    getattr(getattr(policy_obj, "client", None), "model", model)
                )
                if hasattr(policy_obj, "max_load_duration_s"):
                    summary["max_load_duration_s"] = float(
                        policy_obj.max_load_duration_s
                    )
                if hasattr(policy_obj, "total_eval_count"):
                    summary["total_eval_count"] = int(policy_obj.total_eval_count)
                if hasattr(policy_obj, "calls"):
                    summary["llm_calls"] = int(policy_obj.calls)
                if hasattr(policy_obj, "errors"):
                    summary["llm_errors"] = int(policy_obj.errors)
                result["baselines"]["llm_ocr"] = {
                    "available": True,
                    "blocked": False,
                    "error": None,
                    "summary": summary,
                    "episodes": episodes,
                }
                if blocked_error is not None:
                    result["baselines"]["llm_ocr"]["blocked"] = True
                    result["baselines"]["llm_ocr"]["error"] = blocked_error
                    result["baselines"]["llm_ocr"]["available"] = False
                    llm_blocked_error = blocked_error

        # --- DOM-oracle baseline ---
        if skip_dom_oracle:
            reused = (existing or {}).get("baselines", {}).get("dom_oracle") or {}
            if reused.get("available"):
                result["baselines"]["dom_oracle"] = reused
            else:
                result["baselines"]["dom_oracle"] = {
                    "available": False,
                    "blocked": False,
                    "skipped": True,
                    "error": None,
                }
        elif skip_llm:
            result["baselines"]["dom_oracle"] = {
                "available": False,
                "blocked": False,
                "skipped": True,
                "error": None,
            }
        elif llm_blocked_error is not None:
            result["baselines"]["dom_oracle"] = {
                "available": False,
                "blocked": True,
                "error": llm_blocked_error,
            }
        else:
            episodes = []
            blocked_error = None
            for task in tasks:
                episode = run_task_episode(
                    task,
                    browser_obj,
                    policy_obj,
                    ocr_fn=None,
                    base_url=base_url,
                    max_steps=max_steps,
                    observation_mode="dom",
                    seed=seed,
                    screenshot_dir=None,
                )
                episodes.append(episode)
                if (
                    str(episode.get("policy_error") or "").startswith("ollama error")
                    and not episode["success"]
                ):
                    blocked_error = str(episode["policy_error"])
                    break
            summary = summarize_episodes(episodes)
            summary["available"] = True
            summary["blocked"] = False
            summary["error"] = None
            result["baselines"]["dom_oracle"] = {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": summary,
                "episodes": episodes,
            }
            if blocked_error is not None:
                result["baselines"]["dom_oracle"]["blocked"] = True
                result["baselines"]["dom_oracle"]["error"] = blocked_error
                result["baselines"]["dom_oracle"]["available"] = False

        # --- OCR accuracy ---
        if skip_ocr_accuracy:
            reused = (existing or {}).get("ocr_accuracy") or {}
            if reused.get("available"):
                result["ocr_accuracy"] = reused
            else:
                result["ocr_accuracy"] = {
                    "available": False,
                    "blocked": False,
                    "skipped": True,
                    "error": None,
                }
        elif ocr_backend is None:
            result["ocr_accuracy"] = {
                "available": False,
                "blocked": True,
                "error": ocr_error,
            }
        else:
            try:
                result["ocr_accuracy"] = evaluate_ocr_accuracy(
                    tasks,
                    browser_obj,
                    ocr_backend,
                    base_url=base_url,
                    screenshot_dir=screenshot_dir,
                )
            except Exception as exc:
                result["ocr_accuracy"] = {
                    "available": False,
                    "blocked": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        # --- no-op baseline ---
        if skip_noop:
            reused = (existing or {}).get("baselines", {}).get("noop") or {}
            if reused.get("available"):
                result["baselines"]["noop"] = reused
            else:
                result["baselines"]["noop"] = {
                    "available": False,
                    "blocked": False,
                    "skipped": True,
                    "error": None,
                }
        else:
            noop = noop_policy if noop_policy is not None else NoOpPolicy()
            episodes = [
                run_task_episode(
                    task,
                    browser_obj,
                    noop,
                    ocr_fn=None,
                    base_url=base_url,
                    max_steps=max_steps,
                    observation_mode="ocr",
                    seed=seed,
                )
                for task in tasks
            ]
            summary = summarize_episodes(episodes)
            summary["available"] = True
            summary["blocked"] = False
            summary["error"] = None
            result["baselines"]["noop"] = {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": summary,
                "episodes": episodes,
            }

        # --- random-click baseline ---
        if skip_random:
            reused = (existing or {}).get("baselines", {}).get("random") or {}
            if reused.get("available"):
                result["baselines"]["random"] = reused
            else:
                result["baselines"]["random"] = {
                    "available": False,
                    "blocked": False,
                    "skipped": True,
                    "error": None,
                }
        elif ocr_backend is None:
            result["baselines"]["random"] = {
                "available": False,
                "blocked": True,
                "error": ocr_error or "RapidOCR unavailable",
            }
        else:
            episodes = []
            for index, task in enumerate(tasks):
                if random_policy_factory is not None:
                    random_policy = random_policy_factory(task, seed + index)
                else:
                    random_policy = RandomPolicy(seed=seed + index)
                episodes.append(
                    run_task_episode(
                        task,
                        browser_obj,
                        random_policy,
                        ocr_fn=ocr_backend,
                        base_url=base_url,
                        max_steps=random_max_steps,
                        observation_mode="ocr",
                        seed=seed,
                    )
                )
            summary = summarize_episodes(episodes)
            summary["available"] = True
            summary["blocked"] = False
            summary["error"] = None
            result["baselines"]["random"] = {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": summary,
                "episodes": episodes,
            }

        # --- assemble per-task results ---
        policy_names = ("llm_ocr", "dom_oracle", "noop", "random")
        for task in tasks:
            task_result = {
                "id": task["id"],
                "category": task["category"],
                "goal": task["goal"],
                "start_path": task["start_path"],
                "max_steps": int(task["max_steps"]),
                "verify_js": task["verify_js"],
                "target_texts": list(task.get("target_texts", [])),
                "results": {},
            }
            for name in policy_names:
                baseline = result["baselines"].get(name) or {}
                episode = None
                for candidate in baseline.get("episodes", []):
                    if candidate.get("task_id") == task["id"]:
                        episode = candidate
                        break
                if episode is not None:
                    task_result["results"][name] = {
                        "success": episode["success"],
                        "steps_used": episode["steps_used"],
                        "stopped_reason": episode["stopped_reason"],
                        "total_latency_s": episode["total_latency_s"],
                        "actions": [
                            step["executed"] for step in episode["steps"]
                        ],
                    }
                else:
                    task_result["results"][name] = {
                        "available": False,
                        "blocked": bool(baseline.get("blocked", False)),
                        "skipped": bool(baseline.get("skipped", False)),
                        "error": baseline.get("error"),
                    }
            result["tasks"].append(task_result)

        # --- summary ---
        _assemble_summary(result, model, llm_warmup_s, run_start)
        return result
    finally:
        if own_browser and browser_obj is not None:
            try:
                browser_obj.close()
            except Exception:
                pass
        stop_app_server(server)
        if not result["summary"]:
            result["partial"] = True
            _assemble_summary(result, model, 0.0, run_start)
        if write_files:
            _write_json(results_path, result)

# --- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 11 computer-use agent loop: local web app, "
            "Playwright screenshots, RapidOCR, Ollama policy, baselines."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--tasks-out", default=DEFAULT_TASKS_OUT)
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--chrome-path", default=None)
    parser.add_argument("--viewport", default=f"{DEFAULT_VIEWPORT[0]}x{DEFAULT_VIEWPORT[1]}")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--random-max-steps", type=int, default=DEFAULT_RANDOM_MAX_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--task-ids", default=None)
    parser.add_argument("--screenshot-dir", default=None)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--skip-dom-oracle", action="store_true")
    parser.add_argument("--skip-random", action="store_true")
    parser.add_argument("--skip-noop", action="store_true")
    parser.add_argument("--skip-ocr-accuracy", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--reuse-results", default=None)
    return parser


def _parse_viewport(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX,]\s*(\d+)\s*", str(value))
    if not match:
        raise ValueError(f"viewport must look like WxH, got {value!r}")
    return int(match.group(1)), int(match.group(2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    viewport = _parse_viewport(args.viewport)
    task_ids = (
        [item.strip() for item in args.task_ids.split(",") if item.strip()]
        if args.task_ids
        else None
    )
    result = run_computer_use_eval(
        model=args.model,
        ollama_url=args.ollama_url,
        chrome_path=args.chrome_path,
        viewport=viewport,
        max_steps=args.max_steps,
        random_max_steps=args.random_max_steps,
        seed=args.seed,
        task_ids=task_ids,
        skip_llm=args.skip_llm,
        skip_dom_oracle=args.skip_dom_oracle,
        skip_random=args.skip_random,
        skip_noop=args.skip_noop,
        skip_ocr_accuracy=args.skip_ocr_accuracy,
        screenshot_dir=args.screenshot_dir,
        results_path=args.results,
        tasks_out_path=args.tasks_out,
        warmup=not args.no_warmup,
        reuse_results_path=args.reuse_results,
    )
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
