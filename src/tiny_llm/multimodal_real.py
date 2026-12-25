"""Phase 11 real multimodal evaluation: real OCR, real UI grounding, real voice.

Three evaluations share one CLI and results JSON:

* **Real OCR** -- text lines rendered with real Windows fonts (Arial, Calibri,
  Segoe UI, Georgia, Courier New, Times New Roman) at sizes 14-32 on light and
  dark backgrounds, with clean/noise/blur/rotation perturbations.  RapidOCR
  (PP-OCRv3 ONNX) extracts text; metrics are exact match, character error
  rate (CER), word error rate (WER), and latency, sliced by font, size,
  background, and perturbation.  A digit comparison pits the Phase 10 tiny
  MLP against RapidOCR recognition on real-font digits.
* **Real UI grounding** -- local HTML pages with buttons, fields, links,
  cards, and checkboxes rendered by system Chrome through Playwright at
  desktop/tablet/mobile viewports in light and dark themes.  DOM bounding
  boxes are ground truth; RapidOCR supplies text boxes; queries are grounded
  by text and description and scored with IoU >= 0.5 or center-in-box.
  qwen3:1.7b (Ollama) is also tested choosing among OCR boxes from a
  description.
* **Real voice** -- Windows SAPI TTS via ``win32com`` (available voices and
  rates) synthesizes 12 sentences; cached faster-whisper transcribes them
  (WER, RTF); qwen3:1.7b via Ollama replaces the Phase 10 rule responder for
  the assistant stage, with keyword relevance and end-to-end latency.

Heavy dependencies (rapidocr_onnxruntime, playwright, win32com, faster_whisper)
are imported lazily so unit tests can inject fakes without them.  The CLI
writes ``reports/phase11_multimodal_results.json``.
"""

from __future__ import annotations

import argparse
import gc
import html
import io
import json
import math
import os
import random
import re
import tempfile
import time
import unicodedata
import urllib.request
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from tiny_llm.multimodal_eval import (
    RuleResponder,
    TinyDigitClassifier,
    _bbox_iou,
    _center,
    _percentile,
    generate_digit_dataset,
    run_ui_grounding_evaluation as run_synthetic_ui_grounding_evaluation,
    word_error_rate,
)

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_FONTS",
    "DEFAULT_SIZES",
    "DEFAULT_BACKGROUNDS",
    "DEFAULT_PERTURBATIONS",
    "OCR_PHRASES",
    "DEFAULT_UI_VIEWPORTS",
    "DEFAULT_UI_THEMES",
    "UI_PAGES",
    "DEFAULT_VOICE_SENTENCES",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_WHISPER_MODEL",
    "DEFAULT_CHROME_PATH",
    "normalize_text",
    "normalize_ocr_text",
    "character_error_rate",
    "exact_match",
    "polygon_to_bbox",
    "sort_boxes_reading_order",
    "boxes_to_text",
    "render_text_line",
    "apply_perturbation",
    "render_digit_28",
    "render_digit_crop",
    "parse_digit_from_boxes",
    "RapidOCREngine",
    "run_real_ocr_evaluation",
    "run_digit_comparison",
    "build_ui_html",
    "render_ui_screenshots",
    "match_ocr_boxes",
    "ground_ui_query",
    "run_llm_box_chooser",
    "run_ui_grounding_evaluation",
    "response_relevance",
    "parse_llm_index",
    "SapiTTS",
    "OllamaClient",
    "RealWhisperTranscriber",
    "run_voice_evaluation",
    "run_multimodal_real_eval",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase11_multimodal_results.json"
DEFAULT_FONT_DIR = "C:/Windows/Fonts"
DEFAULT_CHROME_PATH = "C:/Program Files/Google/Chrome/Application/chrome.exe"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = "qwen3:1.7b"
DEFAULT_WHISPER_MODEL = "base"

DEFAULT_FONTS: tuple[tuple[str, str], ...] = (
    ("Arial", "arial.ttf"),
    ("Calibri", "calibri.ttf"),
    ("Segoe UI", "segoeui.ttf"),
    ("Georgia", "georgia.ttf"),
    ("Courier New", "cour.ttf"),
    ("Times New Roman", "times.ttf"),
)
DEFAULT_SIZES: tuple[int, ...] = (14, 22, 32)
DEFAULT_BACKGROUNDS: tuple[str, ...] = ("light", "dark")
DEFAULT_PERTURBATIONS: tuple[str, ...] = ("clean", "noise", "blur", "rotation")

OCR_PHRASES: tuple[str, ...] = (
    "Save changes to profile",
    "Welcome back, Alex",
    "Invoice 4821 total $129",
    "Meeting at 3:30 PM",
    "Reset your password",
    "Order confirmed Friday",
    "Search wireless mouse",
    "Update payment method",
    "Session expires in 15 min",
    "Download quarterly report",
    "Enable two-factor login",
    "Contact help@example.com",
)

DEFAULT_UI_VIEWPORTS: tuple[tuple[str, int, int], ...] = (
    ("desktop", 1280, 800),
    ("tablet", 768, 1024),
    ("mobile", 390, 844),
)
DEFAULT_UI_THEMES: tuple[str, ...] = ("light", "dark")

UI_PAGES: tuple[dict, ...] = (
    {
        "page_id": "account_settings",
        "title": "Account settings",
        "elements": (
            {
                "gid": "card_profile",
                "kind": "card",
                "text": "Profile summary",
                "body": "Signed in as Alex Morgan",
                "description": "the card showing your profile summary",
                "paraphrase": "the card with your account details",
            },
            {
                "gid": "card_billing",
                "kind": "card",
                "text": "Billing and invoices",
                "body": "Next payment on Friday",
                "description": "the card for billing and invoices",
                "paraphrase": "the card showing upcoming charges",
            },
            {
                "gid": "btn_save",
                "kind": "button",
                "text": "Save changes",
                "description": "the button that saves your changes",
                "paraphrase": "the button that stores your edits",
            },
            {
                "gid": "btn_cancel",
                "kind": "button",
                "text": "Cancel",
                "description": "the button that closes without saving",
                "paraphrase": "the button that discards your edits",
            },
            {
                "gid": "field_email",
                "kind": "field",
                "text": "Email address",
                "value": "alex@example.com",
                "description": "the field for your email address",
                "paraphrase": "the box where you type your mail",
            },
            {
                "gid": "field_search",
                "kind": "field",
                "text": "Search",
                "placeholder": "Search files",
                "description": "the box for searching content",
                "paraphrase": "the box for finding content",
            },
            {
                "gid": "link_help",
                "kind": "link",
                "text": "Help center",
                "description": "the link to the help center",
                "paraphrase": "the link for getting assistance",
            },
            {
                "gid": "link_report",
                "kind": "link",
                "text": "Download report",
                "description": "the link to download the report",
                "paraphrase": "the link to save a copy of the data",
            },
            {
                "gid": "check_remember",
                "kind": "checkbox",
                "text": "Remember me",
                "description": "the checkbox to remember you",
                "paraphrase": "the option to stay signed in",
            },
        ),
    },
    {
        "page_id": "team_dashboard",
        "title": "Team dashboard",
        "elements": (
            {
                "gid": "card_users",
                "kind": "card",
                "text": "Weekly active users",
                "body": "12,480 this week",
                "description": "the card showing weekly active users",
                "paraphrase": "the card with usage numbers",
            },
            {
                "gid": "card_tickets",
                "kind": "card",
                "text": "Open support tickets",
                "body": "38 waiting for reply",
                "description": "the card for open support tickets",
                "paraphrase": "the card showing pending requests",
            },
            {
                "gid": "btn_project",
                "kind": "button",
                "text": "Create new project",
                "description": "the button to create a new project",
                "paraphrase": "the button to start a new project",
            },
            {
                "gid": "btn_invite",
                "kind": "button",
                "text": "Invite teammate",
                "description": "the button to invite a teammate",
                "paraphrase": "the button to add a team member",
            },
            {
                "gid": "field_workspace",
                "kind": "field",
                "text": "Workspace name",
                "value": "Design team",
                "description": "the field for the workspace name",
                "paraphrase": "the box for the team name",
            },
            {
                "gid": "field_filter",
                "kind": "field",
                "text": "Filter by status",
                "placeholder": "Active",
                "description": "the field to filter by status",
                "paraphrase": "the box to narrow results by state",
            },
            {
                "gid": "link_analytics",
                "kind": "link",
                "text": "View analytics",
                "description": "the link to view analytics",
                "paraphrase": "the link to see usage charts",
            },
            {
                "gid": "link_export",
                "kind": "link",
                "text": "Export as CSV",
                "description": "the link to export as CSV",
                "paraphrase": "the link to save the table as a file",
            },
            {
                "gid": "check_notify",
                "kind": "checkbox",
                "text": "Email notifications",
                "description": "the checkbox for email notifications",
                "paraphrase": "the option for email alerts",
            },
        ),
    },
)

DEFAULT_VOICE_SENTENCES: tuple[dict, ...] = (
    {
        "id": "weather",
        "text": "What is the weather today?",
        "keywords": (
            "weather",
            "sunny",
            "rain",
            "cloud",
            "temperature",
            "degrees",
            "warm",
            "cold",
            "forecast",
        ),
    },
    {
        "id": "timer",
        "text": "Set a timer for five minutes.",
        "keywords": ("timer", "minute", "minutes", "alarm", "set"),
    },
    {
        "id": "music",
        "text": "Play some relaxing music.",
        "keywords": ("music", "play", "playing", "song", "relaxing", "track"),
    },
    {
        "id": "time",
        "text": "What time is it right now?",
        "keywords": ("time", "clock", "hour", "pm", "o'clock"),
    },
    {
        "id": "joke",
        "text": "Tell me a short joke.",
        "keywords": ("joke", "funny", "laugh", "why", "because", "humor"),
    },
    {
        "id": "reminder",
        "text": "Remind me to call the dentist.",
        "keywords": ("remind", "reminder", "dentist", "call", "note", "remember"),
    },
    {
        "id": "email",
        "text": "Check my email inbox.",
        "keywords": ("email", "mail", "inbox", "message", "messages"),
    },
    {
        "id": "news",
        "text": "Give me the latest news headlines.",
        "keywords": ("news", "headline", "headlines", "story", "stories", "latest"),
    },
    {
        "id": "lights",
        "text": "Turn on the kitchen lights.",
        "keywords": ("light", "lights", "kitchen", "on", "turn"),
    },
    {
        "id": "volume",
        "text": "Turn up the volume a little.",
        "keywords": ("volume", "sound", "louder", "up", "turn"),
    },
    {
        "id": "date",
        "text": "What is the date today?",
        "keywords": ("date", "today", "day", "december", "month", "year"),
    },
    {
        "id": "thanks",
        "text": "Thank you for your help.",
        "keywords": ("welcome", "happy", "help", "glad", "anytime", "pleasure"),
    },
)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "for",
        "of",
        "to",
        "that",
        "this",
        "your",
        "you",
        "is",
        "are",
        "in",
        "on",
        "with",
        "and",
        "or",
        "it",
        "its",
        "button",
        "field",
        "checkbox",
        "section",
        "control",
        "box",
        "card",
        "link",
        "option",
        "where",
        "by",
        "as",
        "at",
        "from",
        "show",
        "showing",
        "shows",
        "type",
        "stay",
        "signed",
        "getting",
        "copy",
        "table",
        "file",
        "member",
        "team",
        "results",
        "state",
        "usage",
        "numbers",
        "pending",
        "requests",
        "upcoming",
        "charges",
        "details",
        "account",
        "start",
        "add",
        "see",
        "charts",
        "narrow",
        "alerts",
        "assistance",
        "mail",
        "edits",
        "stores",
        "discards",
        "data",
    }
)

_DOM_EXTRACT_JS = """
() => Array.from(document.querySelectorAll('[data-gid]')).map(el => {
  const r = el.getBoundingClientRect();
  const labelEl = el.querySelector('[data-label]') || el;
  const range = document.createRange();
  range.selectNodeContents(labelEl);
  const rects = Array.from(range.getClientRects()).filter(q => q.width > 0 && q.height > 0);
  let tb;
  if (rects.length) {
    tb = [
      Math.min(...rects.map(q => q.left)),
      Math.min(...rects.map(q => q.top)),
      Math.max(...rects.map(q => q.right)),
      Math.max(...rects.map(q => q.bottom))
    ];
  } else {
    tb = [r.x, r.y, r.x + r.width, r.y + r.height];
  }
  return {
    element_id: el.dataset.gid,
    kind: el.dataset.kind,
    text: el.dataset.text || labelEl.innerText.trim(),
    description: el.dataset.description || '',
    paraphrase: el.dataset.paraphrase || '',
    element_bbox: [r.x, r.y, r.x + r.width, r.y + r.height],
    text_bbox: tb
  };
})
"""


# --- text normalization and metrics ----------------------------------------


def normalize_text(text: str) -> str:
    """Lowercase, NFKC-normalize, strip punctuation, and collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_ocr_text(text: str) -> str:
    """NFKC-normalize and collapse whitespace while preserving case/punctuation."""
    normalized = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", normalized).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i] + [0] * len(b)
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
        previous = current
    return int(previous[-1])


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Character-level Levenshtein distance divided by reference length."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(_levenshtein(ref, hyp) / len(ref))


def exact_match(reference: str, hypothesis: str) -> bool:
    return normalize_text(reference) == normalize_text(hypothesis)


# --- OCR rendering and RapidOCR wrapper ------------------------------------


def _default_font_dir() -> Path:
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or "C:/Windows"
    return Path(windir) / "Fonts"


def _progress(message: str) -> None:
    if os.environ.get("TINY_LLM_PROGRESS"):
        print(f"[progress] {message}", flush=True)


def _load_font(font_path: str | Path | None, size: int):
    if font_path is not None:
        path = Path(font_path)
        if path.exists():
            return ImageFont.truetype(str(path), int(size))
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _background_colors(background: str) -> dict[str, tuple[int, int, int]]:
    if background == "dark":
        return {"background": (28, 30, 36), "text": (238, 240, 246)}
    if background == "light":
        return {"background": (245, 246, 250), "text": (20, 20, 25)}
    raise ValueError(f"unknown background: {background!r}")


def apply_perturbation(
    image: Image.Image,
    perturbation: str,
    seed: int = 0,
    angle: float = 0.0,
    background: str = "light",
) -> Image.Image:
    """Apply clean/noise/blur/rotation to a rendered image."""
    if perturbation == "clean":
        return image
    if perturbation == "noise":
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
        rng = np.random.default_rng(int(seed))
        array = np.clip(
            array + rng.normal(0.0, 0.12 * 255.0, array.shape), 0.0, 255.0
        ).astype(np.uint8)
        return Image.fromarray(array)
    if perturbation == "blur":
        return image.filter(ImageFilter.GaussianBlur(1.5))
    if perturbation == "rotation":
        colors = _background_colors(background)
        return image.rotate(
            float(angle),
            resample=Image.BICUBIC,
            expand=True,
            fillcolor=colors["background"],
        )
    raise ValueError(f"unknown perturbation: {perturbation!r}")


def render_text_line(
    text: str,
    font_path: str | Path | None = None,
    font_size: int = 24,
    background: str = "light",
    perturbation: str = "clean",
    angle: float = 0.0,
    seed: int = 0,
    width: int = 640,
    height: int = 120,
) -> Image.Image:
    """Render one centered text line with a real font and optional perturbation."""
    colors = _background_colors(background)
    image = Image.new("RGB", (int(width), int(height)), colors["background"])
    draw = ImageDraw.Draw(image)
    font = _load_font(font_path, font_size)
    bbox = draw.textbbox((0, 0), str(text), font=font)
    text_width = max(1, bbox[2] - bbox[0])
    text_height = max(1, bbox[3] - bbox[1])
    x = (int(width) - text_width) // 2 - bbox[0]
    y = (int(height) - text_height) // 2 - bbox[1]
    draw.text((x, y), str(text), font=font, fill=colors["text"])
    return apply_perturbation(
        image,
        perturbation,
        seed=seed,
        angle=angle,
        background=background,
    )


def render_digit_28(
    digit: int,
    font_path: str | Path | None = None,
    font_size: int = 22,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Render one white-on-black 28x28 digit for the Phase 10 MLP."""
    image = Image.new("L", (28, 28), 0)
    draw = ImageDraw.Draw(image)
    font = _load_font(font_path, font_size)
    text = str(int(digit))
    bbox = draw.textbbox((0, 0), text, font=font)
    width = max(1, bbox[2] - bbox[0])
    height = max(1, bbox[3] - bbox[1])
    x = (28 - width) // 2 - bbox[0]
    y = (28 - height) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=255)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if noise > 0.0:
        rng = np.random.default_rng(int(seed))
        array = np.clip(
            array + rng.normal(0.0, float(noise), array.shape), 0.0, 1.0
        )
    return array.astype(np.float32)


def render_digit_crop(
    digit: int,
    font_path: str | Path | None = None,
    font_size: int = 22,
    noise: float = 0.0,
    seed: int = 0,
    width: int = 192,
    height: int = 48,
) -> Image.Image:
    """Render one digit on a padded light canvas for RapidOCR recognition."""
    colors = _background_colors("light")
    image = Image.new("RGB", (int(width), int(height)), colors["background"])
    draw = ImageDraw.Draw(image)
    font = _load_font(font_path, font_size)
    text = str(int(digit))
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = max(1, bbox[2] - bbox[0])
    text_height = max(1, bbox[3] - bbox[1])
    x = (int(width) - text_width) // 2 - bbox[0]
    y = (int(height) - text_height) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=colors["text"])
    if noise > 0.0:
        array = np.asarray(image, dtype=np.float32)
        rng = np.random.default_rng(int(seed))
        array = np.clip(
            array + rng.normal(0.0, float(noise) * 255.0, array.shape), 0.0, 255.0
        ).astype(np.uint8)
        image = Image.fromarray(array)
    return image


def polygon_to_bbox(points) -> list[float]:
    """Convert a 4-point OCR polygon to an axis-aligned [x0, y0, x1, y1] box."""
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] < 2 or array.shape[0] < 3:
        raise ValueError(f"invalid polygon points: {points!r}")
    return [
        float(array[:, 0].min()),
        float(array[:, 1].min()),
        float(array[:, 0].max()),
        float(array[:, 1].max()),
    ]


def _normalize_ocr_box(box) -> dict:
    if isinstance(box, dict):
        if "bbox" in box and box["bbox"] is not None:
            bbox = [float(v) for v in box["bbox"]]
        elif "polygon" in box and box["polygon"] is not None:
            bbox = polygon_to_bbox(box["polygon"])
        else:
            raise ValueError(f"OCR box missing bbox/polygon: {box!r}")
        return {
            "bbox": bbox,
            "text": str(box.get("text", "")),
            "score": float(box.get("score", 0.0)),
        }
    if isinstance(box, (list, tuple)) and len(box) >= 3:
        return {
            "bbox": polygon_to_bbox(box[0]),
            "text": str(box[1]),
            "score": float(box[2]),
        }
    raise ValueError(f"unsupported OCR box: {box!r}")


def _call_ocr(ocr_fn, image) -> tuple[list[dict], float]:
    start = time.perf_counter()
    result = ocr_fn(image)
    wall = float(time.perf_counter() - start)
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[1], (int, float))
    ):
        raw_boxes, elapsed = result[0], float(result[1])
    else:
        raw_boxes, elapsed = result, wall
    boxes = [_normalize_ocr_box(box) for box in (raw_boxes or [])]
    return boxes, elapsed


class RapidOCREngine:
    """Lazy wrapper around rapidocr_onnxruntime.RapidOCR."""

    def __init__(self, mode: str = "full", **kwargs) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.mode = str(mode)
        if self.mode == "rec":
            params = {
                "use_text_det": False,
                "use_angle_cls": False,
                "text_score": 0.0,
            }
            params.update(kwargs)
        elif self.mode == "full":
            params = dict(kwargs)
        else:
            raise ValueError(f"unknown RapidOCR mode: {mode!r}")
        self.engine = RapidOCR(**params)

    def __call__(self, image) -> tuple[list[dict], float]:
        if isinstance(image, Image.Image):
            array = np.asarray(image.convert("RGB"))
        else:
            array = np.asarray(image)
        start = time.perf_counter()
        result, _elapse = self.engine(array)
        wall = float(time.perf_counter() - start)
        boxes: list[dict] = []
        if result:
            for item in result:
                polygon, text, score = item[0], item[1], item[2]
                boxes.append(
                    {
                        "bbox": polygon_to_bbox(polygon),
                        "text": str(text),
                        "score": float(score),
                    }
                )
        return boxes, wall


def sort_boxes_reading_order(boxes: list[dict], mode: str = "line") -> list[dict]:
    """Sort OCR boxes left-to-right (line) or top-to-bottom rows (page)."""
    items = list(boxes)
    if mode == "line":
        return sorted(items, key=lambda b: (b["bbox"][0], b["bbox"][1]))
    if mode == "page":
        if not items:
            return []
        heights = [max(1.0, b["bbox"][3] - b["bbox"][1]) for b in items]
        tolerance = max(8.0, 0.6 * float(np.median(heights)))
        ordered = sorted(
            items,
            key=lambda b: ((b["bbox"][1] + b["bbox"][3]) / 2.0, b["bbox"][0]),
        )
        rows: list[dict] = []
        for box in ordered:
            cy = (box["bbox"][1] + box["bbox"][3]) / 2.0
            placed = False
            for row in rows:
                if abs(cy - row["cy"]) <= tolerance:
                    row["boxes"].append(box)
                    row["cy"] = sum(
                        (b["bbox"][1] + b["bbox"][3]) / 2.0 for b in row["boxes"]
                    ) / len(row["boxes"])
                    placed = True
                    break
            if not placed:
                rows.append({"cy": cy, "boxes": [box]})
        rows.sort(key=lambda row: row["cy"])
        result: list[dict] = []
        for row in rows:
            result.extend(sorted(row["boxes"], key=lambda b: b["bbox"][0]))
        return result
    raise ValueError(f"unknown sort mode: {mode!r}")


def boxes_to_text(boxes: list[dict], mode: str = "line") -> str:
    ordered = sort_boxes_reading_order(boxes, mode=mode)
    return " ".join(
        normalize_ocr_text(box.get("text", ""))
        for box in ordered
        if str(box.get("text", "")).strip()
    ).strip()


def _ocr_metrics(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "exact_match_rate": 0.0,
            "mean_cer": 0.0,
            "mean_wer": 0.0,
            "char_accuracy": 0.0,
            "mean_latency_s": 0.0,
            "median_latency_s": 0.0,
            "p95_latency_s": 0.0,
            "mean_ocr_score": 0.0,
        }
    latencies = [float(r["latency_s"]) for r in records]
    scores = [
        float(r["mean_score"])
        for r in records
        if r.get("mean_score") is not None
    ]
    mean_cer = sum(float(r["cer"]) for r in records) / n
    return {
        "n": n,
        "exact_match_rate": sum(1 for r in records if r["exact_match"]) / n,
        "mean_cer": mean_cer,
        "mean_wer": sum(float(r["wer"]) for r in records) / n,
        "char_accuracy": 1.0 - mean_cer,
        "mean_latency_s": sum(latencies) / n,
        "median_latency_s": _percentile(latencies, 50),
        "p95_latency_s": _percentile(latencies, 95),
        "mean_ocr_score": sum(scores) / len(scores) if scores else 0.0,
    }


def _group_ocr_metrics(records: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record[key]), []).append(record)
    return {name: _ocr_metrics(subset) for name, subset in groups.items()}


def run_real_ocr_evaluation(
    fonts: tuple[tuple[str, str | None], ...] = DEFAULT_FONTS,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    backgrounds: tuple[str, ...] = DEFAULT_BACKGROUNDS,
    perturbations: tuple[str, ...] = DEFAULT_PERTURBATIONS,
    phrases: tuple[str, ...] = OCR_PHRASES,
    seed: int = 1337,
    font_dir: str | Path | None = None,
    ocr_fn=None,
    max_images: int | None = None,
) -> dict:
    """Render real-font text lines and score RapidOCR extraction."""
    if not phrases:
        raise ValueError("phrases must not be empty")
    if not fonts or not sizes or not backgrounds or not perturbations:
        raise ValueError("fonts, sizes, backgrounds, perturbations must not be empty")
    if ocr_fn is None:
        try:
            ocr_fn = RapidOCREngine(mode="full")
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"RapidOCR unavailable: {type(exc).__name__}: {exc}",
                "engine": "rapidocr_onnxruntime",
                "num_images": 0,
                "overall": _ocr_metrics([]),
                "by_font": {},
                "by_size": {},
                "by_background": {},
                "by_perturbation": {},
                "records": [],
            }
    base_font_dir = Path(font_dir) if font_dir is not None else _default_font_dir()
    cases: list[tuple[str, str | None, int, str, str]] = []
    for font_name, font_file in fonts:
        for size in sizes:
            for background in backgrounds:
                for perturbation in perturbations:
                    cases.append(
                        (font_name, font_file, int(size), background, perturbation)
                    )
    if max_images is not None:
        cases = cases[: max(0, int(max_images))]
    records: list[dict] = []
    for index, (font_name, font_file, size, background, perturbation) in enumerate(cases):
        if index % 24 == 0:
            _progress(f"OCR text line {index + 1}/{len(cases)}")
        rng = random.Random(int(seed) + index * 7919)
        reference = str(phrases[rng.randrange(len(phrases))])
        font_path = None
        if font_file:
            candidate = base_font_dir / font_file
            if candidate.exists():
                font_path = candidate
        angle = 10.0 if index % 2 == 0 else -10.0
        image = render_text_line(
            reference,
            font_path=font_path,
            font_size=size,
            background=background,
            perturbation=perturbation,
            angle=angle,
            seed=int(seed) + index,
        )
        boxes, latency = _call_ocr(ocr_fn, image)
        ordered = sort_boxes_reading_order(boxes, mode="line")
        hypothesis = boxes_to_text(ordered, mode="line")
        scores = [float(box.get("score", 0.0)) for box in ordered]
        records.append(
            {
                "font": font_name,
                "font_file": font_file,
                "font_found": bool(font_path is not None) if font_file else True,
                "size": size,
                "background": background,
                "perturbation": perturbation,
                "reference": reference,
                "hypothesis": hypothesis,
                "exact_match": bool(exact_match(reference, hypothesis)),
                "cer": float(character_error_rate(reference, hypothesis)),
                "wer": float(word_error_rate(reference, hypothesis)),
                "latency_s": float(latency),
                "num_boxes": len(ordered),
                "mean_score": sum(scores) / len(scores) if scores else 0.0,
            }
        )
    return {
        "available": True,
        "blocked": False,
        "error": None,
        "engine": "rapidocr_onnxruntime",
        "num_images": len(records),
        "overall": _ocr_metrics(records),
        "by_font": _group_ocr_metrics(records, "font"),
        "by_size": _group_ocr_metrics(records, "size"),
        "by_background": _group_ocr_metrics(records, "background"),
        "by_perturbation": _group_ocr_metrics(records, "perturbation"),
        "records": records,
        "config": {
            "seed": int(seed),
            "fonts": [name for name, _ in fonts],
            "sizes": [int(s) for s in sizes],
            "backgrounds": list(backgrounds),
            "perturbations": list(perturbations),
            "num_phrases": len(phrases),
            "max_images": max_images,
        },
    }


def parse_digit_from_boxes(boxes: list[dict]) -> str | None:
    text = " ".join(str(box.get("text", "")) for box in boxes)
    text = unicodedata.normalize("NFKC", text)
    chars = [char for char in text if char.isalnum()]
    return chars[0] if chars else None


def _load_phase10_ocr_baseline() -> dict | None:
    path = Path("reports/phase10_multimodal_results.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ocr = data.get("ocr", {})
        return {
            "source": str(path),
            "mlp_clean_accuracy": ocr.get("mlp", {}).get("clean_accuracy"),
            "mlp_noisy_accuracy": ocr.get("mlp", {}).get("noisy_accuracy"),
            "centroid_clean_accuracy": ocr.get("centroid", {}).get("clean_accuracy"),
            "centroid_noisy_accuracy": ocr.get("centroid", {}).get("noisy_accuracy"),
            "num_train": ocr.get("num_train"),
            "num_test": ocr.get("num_test"),
            "params": ocr.get("model", {}).get("params"),
        }
    except Exception:
        return None


def _group_accuracy(records: list[dict], key: str, group_key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record[group_key]), []).append(record)
    return {
        name: {
            "n": len(subset),
            "accuracy": sum(1 for r in subset if r[key]) / len(subset),
        }
        for name, subset in groups.items()
    }


def run_digit_comparison(
    fonts: tuple[tuple[str, str | None], ...] = DEFAULT_FONTS,
    sizes: tuple[int, ...] = (18, 22, 26),
    perturbations: tuple[str, ...] = ("clean", "noise"),
    digits: tuple[int, ...] = tuple(range(10)),
    seed: int = 1337,
    font_dir: str | Path | None = None,
    ocr_fn=None,
    mlp=None,
    num_train: int = 800,
    epochs: int = 12,
    noise_level: float = 0.2,
) -> dict:
    """Compare the Phase 10 tiny MLP with RapidOCR on real-font digits."""
    if ocr_fn is None:
        try:
            ocr_fn = RapidOCREngine(mode="rec")
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"RapidOCR unavailable: {type(exc).__name__}: {exc}",
                "engine": "rapidocr_onnxruntime_rec_only",
                "num_samples": 0,
                "mlp": {},
                "rapidocr": {},
                "phase10_baseline": _load_phase10_ocr_baseline(),
                "records": [],
            }
    if mlp is None:
        X_train, y_train = generate_digit_dataset(int(num_train), seed=int(seed))
        mlp = TinyDigitClassifier(input_dim=784, hidden_dim=64, seed=int(seed))
        mlp.fit(
            X_train,
            y_train,
            epochs=int(epochs),
            batch_size=32,
            lr=0.01,
            seed=int(seed),
        )
    base_font_dir = Path(font_dir) if font_dir is not None else _default_font_dir()
    records: list[dict] = []
    for font_name, font_file in fonts:
        font_path = None
        if font_file:
            candidate = base_font_dir / font_file
            if candidate.exists():
                font_path = candidate
        for size in sizes:
            for perturbation in perturbations:
                noise = float(noise_level) if perturbation == "noise" else 0.0
                for digit in digits:
                    if len(records) % 60 == 0:
                        _progress(
                            f"Digit comparison sample {len(records) + 1} "
                            f"({font_name}, {size}, {perturbation})"
                        )
                    digit_int = int(digit)
                    mlp_input = render_digit_28(
                        digit_int,
                        font_path=font_path,
                        font_size=int(size),
                        noise=noise,
                        seed=int(seed) + digit_int,
                    )
                    mlp_pred = int(mlp.predict(mlp_input.reshape(1, -1))[0])
                    ocr_image = render_digit_crop(
                        digit_int,
                        font_path=font_path,
                        font_size=int(size),
                        noise=noise,
                        seed=int(seed) + digit_int,
                    )
                    boxes, latency = _call_ocr(ocr_fn, ocr_image)
                    ocr_pred = parse_digit_from_boxes(boxes)
                    records.append(
                        {
                            "font": font_name,
                            "size": int(size),
                            "perturbation": perturbation,
                            "digit": digit_int,
                            "mlp_pred": mlp_pred,
                            "mlp_correct": bool(mlp_pred == digit_int),
                            "ocr_pred": ocr_pred,
                            "ocr_correct": bool(ocr_pred == str(digit_int)),
                            "ocr_text": " ".join(
                                str(box.get("text", "")) for box in boxes
                            ),
                            "ocr_latency_s": float(latency),
                        }
                    )
    n = len(records)
    latencies = [float(r["ocr_latency_s"]) for r in records]
    mlp_metrics = {
        "n": n,
        "accuracy": sum(1 for r in records if r["mlp_correct"]) / n if n else 0.0,
        "by_font": _group_accuracy(records, "mlp_correct", "font"),
        "by_size": _group_accuracy(records, "mlp_correct", "size"),
        "by_perturbation": _group_accuracy(records, "mlp_correct", "perturbation"),
    }
    ocr_metrics = {
        "n": n,
        "accuracy": sum(1 for r in records if r["ocr_correct"]) / n if n else 0.0,
        "by_font": _group_accuracy(records, "ocr_correct", "font"),
        "by_size": _group_accuracy(records, "ocr_correct", "size"),
        "by_perturbation": _group_accuracy(records, "ocr_correct", "perturbation"),
        "mean_latency_s": sum(latencies) / n if n else 0.0,
        "median_latency_s": _percentile(latencies, 50),
        "p95_latency_s": _percentile(latencies, 95),
    }
    return {
        "available": True,
        "blocked": False,
        "error": None,
        "engine": "rapidocr_onnxruntime_rec_only",
        "num_samples": n,
        "mlp": mlp_metrics,
        "rapidocr": ocr_metrics,
        "phase10_baseline": _load_phase10_ocr_baseline(),
        "records": records,
        "config": {
            "seed": int(seed),
            "fonts": [name for name, _ in fonts],
            "sizes": [int(s) for s in sizes],
            "perturbations": list(perturbations),
            "digits": [int(d) for d in digits],
            "noise_level": float(noise_level),
            "num_train": int(num_train),
            "epochs": int(epochs),
        },
    }


# --- real UI grounding -----------------------------------------------------


def _ui_css() -> str:
    return """
:root {
  --bg: #f4f6fa; --panel: #ffffff; --text: #181c24; --muted: #4a5364;
  --border: #c3ccdc; --accent: #2f6fed; --accent-text: #ffffff;
  --link: #1f5fd0; --input-bg: #ffffff;
}
body[data-theme="dark"] {
  --bg: #1c1e24; --panel: #2c303a; --text: #eef0f6; --muted: #b8c0d0;
  --border: #6b7488; --accent: #2f6fed; --accent-text: #ffffff;
  --link: #8ab4ff; --input-bg: #3a3f4c;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 16px; background: var(--bg); color: var(--text);
  font-family: "Segoe UI", Arial, sans-serif;
}
h1 { font-size: 22px; margin: 0 0 12px; }
.grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px; max-width: 900px;
}
.card {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 12px;
}
.card h2 { font-size: 16px; margin: 0 0 4px; }
.card p { margin: 0; font-size: 13px; color: var(--muted); }
button {
  font: inherit; font-size: 14px; padding: 8px 14px; border-radius: 8px;
  border: 1px solid #7aa2ff; background: var(--accent);
  color: var(--accent-text); justify-self: start;
}
.field {
  display: flex; gap: 8px; align-items: center; font-size: 14px;
}
.field input {
  font: inherit; font-size: 13px; padding: 6px; border: 1px solid var(--border);
  border-radius: 6px; width: 55%; background: var(--input-bg); color: var(--text);
}
.check { display: flex; gap: 8px; align-items: center; font-size: 14px; }
a { color: var(--link); font-size: 14px; justify-self: start; }
@media (max-width: 520px) {
  .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .card { grid-column: 1 / -1; }
  .field { grid-column: 1 / -1; }
}
""".strip()


def build_ui_html(page: dict, theme: str = "light") -> str:
    """Build one local HTML page with data attributes for DOM ground truth."""
    if theme not in ("light", "dark"):
        raise ValueError(f"unknown theme: {theme!r}")
    parts: list[str] = []
    for element in page.get("elements", ()):
        gid = html.escape(str(element["gid"]))
        kind = html.escape(str(element["kind"]))
        text = html.escape(str(element["text"]))
        description = html.escape(str(element.get("description", "")))
        paraphrase = html.escape(str(element.get("paraphrase", "")))
        attrs = (
            f'data-gid="{gid}" data-kind="{kind}" data-text="{text}" '
            f'data-description="{description}" data-paraphrase="{paraphrase}"'
        )
        if kind == "card":
            body = html.escape(str(element.get("body", "")))
            parts.append(
                f'<div class="card" {attrs}><h2 data-label>{text}</h2>'
                f"<p>{body}</p></div>"
            )
        elif kind == "button":
            parts.append(
                f'<button type="button" {attrs}>{text}</button>'
            )
        elif kind == "link":
            parts.append(f'<a href="#" {attrs}>{text}</a>')
        elif kind == "field":
            input_attrs = ['type="text"']
            if element.get("value") is not None:
                input_attrs.append(
                    f'value="{html.escape(str(element["value"]))}"'
                )
            if element.get("placeholder") is not None:
                input_attrs.append(
                    f'placeholder="{html.escape(str(element["placeholder"]))}"'
                )
            parts.append(
                f'<label class="field" {attrs}><span data-label>{text}</span>'
                f'<input {" ".join(input_attrs)}></label>'
            )
        elif kind == "checkbox":
            parts.append(
                f'<label class="check" {attrs}><input type="checkbox">'
                f"<span data-label>{text}</span></label>"
            )
        else:
            raise ValueError(f"unknown UI element kind: {kind!r}")
    title = html.escape(str(page.get("title", "UI page")))
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{title}</title><style>{_ui_css()}</style></head>"
        f"<body data-theme=\"{html.escape(theme)}\"><h1>{title}</h1>"
        f"<main class=\"grid\">{''.join(parts)}</main></body></html>"
    )


def render_ui_screenshots(
    pages: tuple[dict, ...] = UI_PAGES,
    viewports: tuple[tuple[str, int, int], ...] = DEFAULT_UI_VIEWPORTS,
    themes: tuple[str, ...] = DEFAULT_UI_THEMES,
    chrome_path: str | None = None,
    headless: bool = True,
) -> list[dict]:
    """Render local HTML pages with system Chrome and capture DOM boxes."""
    from playwright.sync_api import sync_playwright

    executable = (
        chrome_path
        or os.environ.get("CHROME_PATH")
        or DEFAULT_CHROME_PATH
    )
    screens: list[dict] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=executable, headless=bool(headless)
        )
        try:
            for page_spec in pages:
                for viewport_name, width, height in viewports:
                    for theme in themes:
                        page = browser.new_page(
                            viewport={"width": int(width), "height": int(height)}
                        )
                        try:
                            page.set_content(
                                build_ui_html(page_spec, theme=theme),
                                wait_until="load",
                            )
                            page.wait_for_timeout(60)
                            png = page.screenshot(type="png")
                            elements = page.evaluate(_DOM_EXTRACT_JS)
                        finally:
                            page.close()
                        image = Image.open(io.BytesIO(png)).convert("RGB")
                        screens.append(
                            {
                                "screen_id": (
                                    f"{page_spec['page_id']}_{viewport_name}_{theme}"
                                ),
                                "page_id": str(page_spec["page_id"]),
                                "viewport": str(viewport_name),
                                "width": int(width),
                                "height": int(height),
                                "theme": str(theme),
                                "image": image,
                                "elements": [
                                    {
                                        "element_id": str(el["element_id"]),
                                        "kind": str(el["kind"]),
                                        "text": str(el["text"]),
                                        "description": str(el.get("description", "")),
                                        "paraphrase": str(el.get("paraphrase", "")),
                                        "element_bbox": [
                                            float(v) for v in el["element_bbox"]
                                        ],
                                        "text_bbox": [
                                            float(v) for v in el["text_bbox"]
                                        ],
                                    }
                                    for el in elements
                                ],
                            }
                        )
        finally:
            browser.close()
    return screens


def _stem(token: str) -> str:
    text = str(token).lower()
    if len(text) <= 3:
        return text
    if text.endswith("ies") and len(text) - 3 >= 3:
        return text[:-3] + "y"
    for suffix in ("ing", "es", "ed", "s"):
        if text.endswith(suffix) and len(text) - len(suffix) >= 3:
            return text[: -len(suffix)]
    return text


def _tokens_match(a: str, b: str, fuzzy: bool = False) -> bool:
    if a == b:
        return True
    if not fuzzy:
        return False
    stem_a, stem_b = _stem(a), _stem(b)
    if stem_a == stem_b:
        return True
    if len(stem_a) >= 3 and len(stem_b) >= 3:
        return stem_a.startswith(stem_b) or stem_b.startswith(stem_a)
    return False


def _token_coverage(
    query_tokens: list[str], box_tokens: list[str], fuzzy: bool
) -> tuple[float, float]:
    if not query_tokens:
        return 0.0, 0.0
    matched = [
        token
        for token in query_tokens
        if any(_tokens_match(token, box_token, fuzzy=fuzzy) for box_token in box_tokens)
    ]
    coverage = len(matched) / len(query_tokens)
    precision = len(matched) / max(len(box_tokens), 1)
    return coverage, precision


def _merged_box_candidates(
    q_norm: str,
    q_tokens: list[str],
    boxes: list[dict],
    fuzzy: bool,
) -> list[tuple]:
    candidates: list[tuple] = []
    if len(boxes) < 2:
        return candidates
    heights = [max(1.0, b["bbox"][3] - b["bbox"][1]) for b in boxes]
    row_tolerance = max(8.0, 0.6 * float(np.median(heights)))
    rows: list[dict] = []
    ordered = sorted(
        enumerate(boxes),
        key=lambda pair: (
            (pair[1]["bbox"][1] + pair[1]["bbox"][3]) / 2.0,
            pair[1]["bbox"][0],
        ),
    )
    for idx, box in ordered:
        cy = (box["bbox"][1] + box["bbox"][3]) / 2.0
        placed = False
        for row in rows:
            if abs(cy - row["cy"]) <= row_tolerance:
                row["items"].append((idx, box))
                row["cy"] = sum(
                    (b["bbox"][1] + b["bbox"][3]) / 2.0 for _, b in row["items"]
                ) / len(row["items"])
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "items": [(idx, box)]})
    for row in rows:
        items = sorted(row["items"], key=lambda pair: pair[1]["bbox"][0])
        for start in range(len(items)):
            for span in (2, 3):
                if start + span > len(items):
                    continue
                group = items[start : start + span]
                bboxes = [box["bbox"] for _, box in group]
                adjacent = True
                for left, right in zip(bboxes, bboxes[1:]):
                    gap = right[0] - left[2]
                    if gap < -8.0 or gap > 80.0:
                        adjacent = False
                        break
                if not adjacent:
                    continue
                texts = [
                    normalize_text(box.get("text", ""))
                    for _, box in group
                    if normalize_text(box.get("text", ""))
                ]
                if not texts:
                    continue
                merged_text = " ".join(texts)
                merged_tokens = merged_text.split()
                merged_bbox = [
                    min(b[0] for b in bboxes),
                    min(b[1] for b in bboxes),
                    max(b[2] for b in bboxes),
                    max(b[3] for b in bboxes),
                ]
                mean_score = (
                    sum(float(box.get("score", 0.0)) for _, box in group) / span
                )
                indices = [idx for idx, _ in group]
                if merged_text == q_norm:
                    candidates.append(
                        (
                            0.95 + 0.01 * mean_score,
                            "merged",
                            indices,
                            merged_bbox,
                            merged_text,
                        )
                    )
                    continue
                coverage, precision = _token_coverage(q_tokens, merged_tokens, fuzzy)
                if coverage >= 1.0:
                    candidates.append(
                        (
                            0.75 + 0.05 * precision + 0.01 * mean_score,
                            "merged",
                            indices,
                            merged_bbox,
                            merged_text,
                        )
                    )
    return candidates


def match_ocr_boxes(query: str, boxes: list[dict], mode: str = "text") -> dict:
    """Match a text or description query to one OCR box or a merged same-line group."""
    q_norm = normalize_text(query)
    if not q_norm or not boxes:
        return {
            "matched": False,
            "bbox": None,
            "text": None,
            "score": 0.0,
            "box_indices": [],
            "match_type": "none",
        }
    q_tokens = q_norm.split()
    if mode == "description":
        q_tokens = [token for token in q_tokens if token not in _STOPWORDS] or q_tokens
    elif mode != "text":
        raise ValueError(f"unknown match mode: {mode!r}")
    fuzzy = mode == "description"
    candidates: list[tuple] = []
    for idx, box in enumerate(boxes):
        b_norm = normalize_text(box.get("text", ""))
        if not b_norm:
            continue
        b_tokens = b_norm.split()
        ocr_score = float(box.get("score", 0.0))
        if b_norm == q_norm:
            candidates.append(
                (1.0 + 0.01 * ocr_score, "exact", [idx], box["bbox"], box["text"])
            )
            continue
        if mode == "text" and len(b_norm) >= 3:
            q_in_b = re.search(
                rf"(^|\s){re.escape(q_norm)}(\s|$)", b_norm
            ) is not None
            b_in_q = re.search(
                rf"(^|\s){re.escape(b_norm)}(\s|$)", q_norm
            ) is not None
            if q_in_b or b_in_q:
                ratio = len(q_norm) / max(len(b_norm), 1)
                candidates.append(
                    (
                        0.85 + 0.05 * min(ratio, 1.0) + 0.01 * ocr_score,
                        "substring",
                        [idx],
                        box["bbox"],
                        box["text"],
                    )
                )
        coverage, precision = _token_coverage(q_tokens, b_tokens, fuzzy)
        if coverage >= 1.0:
            base = 0.8 if fuzzy else 0.9
            match_type = "fuzzy_tokens" if fuzzy else "tokens"
            candidates.append(
                (
                    base + 0.05 * precision + 0.01 * ocr_score,
                    match_type,
                    [idx],
                    box["bbox"],
                    box["text"],
                )
            )
    if not any(candidate[1] == "exact" for candidate in candidates):
        candidates.extend(_merged_box_candidates(q_norm, q_tokens, boxes, fuzzy))
    if not candidates:
        return {
            "matched": False,
            "bbox": None,
            "text": None,
            "score": 0.0,
            "box_indices": [],
            "match_type": "none",
        }
    priority = {
        "exact": 5,
        "merged": 4,
        "substring": 3,
        "tokens": 2,
        "fuzzy_tokens": 1,
    }
    candidates.sort(
        key=lambda c: (round(float(c[0]), 6), priority.get(c[1], 0)), reverse=True
    )
    best = candidates[0]
    return {
        "matched": True,
        "bbox": [float(v) for v in best[3]],
        "text": str(best[4]),
        "score": float(best[0]),
        "box_indices": [int(i) for i in best[2]],
        "match_type": str(best[1]),
    }


def ground_ui_query(
    screen: dict,
    element: dict,
    query: str,
    boxes: list[dict],
    mode: str = "text",
) -> dict:
    """Ground one query against OCR boxes and score against DOM ground truth."""
    start = time.perf_counter()
    match = match_ocr_boxes(query, boxes, mode=mode)
    latency = float(time.perf_counter() - start)
    pred_bbox = match["bbox"]
    element_bbox = tuple(float(v) for v in element["element_bbox"])
    text_bbox = tuple(float(v) for v in element["text_bbox"])
    iou_element = _bbox_iou(tuple(pred_bbox), element_bbox) if pred_bbox else 0.0
    iou_text = _bbox_iou(tuple(pred_bbox), text_bbox) if pred_bbox else 0.0
    center_hit = False
    text_center_hit = False
    center_distance = None
    if pred_bbox is not None:
        cx, cy = _center(tuple(pred_bbox))
        ex0, ey0, ex1, ey1 = element_bbox
        center_hit = bool(ex0 <= cx <= ex1 and ey0 <= cy <= ey1)
        tx0, ty0, tx1, ty1 = text_bbox
        text_center_hit = bool(tx0 <= cx <= tx1 and ty0 <= cy <= ty1)
        ecx, ecy = _center(element_bbox)
        center_distance = float(math.hypot(cx - ecx, cy - ecy))
    hit = bool(iou_element >= 0.5 or center_hit)
    text_hit = bool(iou_text >= 0.5 or text_center_hit)
    label_match = bool(
        match["matched"]
        and normalize_text(match["text"]) == normalize_text(element["text"])
    )
    return {
        "screen_id": str(screen["screen_id"]),
        "page_id": str(screen.get("page_id", "")),
        "viewport": str(screen.get("viewport", "")),
        "theme": str(screen.get("theme", "")),
        "element_id": str(element["element_id"]),
        "kind": str(element["kind"]),
        "query_type": str(mode),
        "query": str(query),
        "target_text": str(element["text"]),
        "matched_text": match["text"],
        "match_type": match["match_type"],
        "matched": bool(match["matched"]),
        "pred_bbox": pred_bbox,
        "target_element_bbox": list(element_bbox),
        "target_text_bbox": list(text_bbox),
        "iou_element": float(iou_element),
        "iou_text": float(iou_text),
        "center_hit": bool(center_hit),
        "text_center_hit": bool(text_center_hit),
        "hit": bool(hit),
        "text_hit": bool(text_hit),
        "label_match": bool(label_match),
        "score": float(match["score"]),
        "center_distance_px": center_distance,
        "grounding_latency_s": latency,
    }


def _grounding_metrics(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "hit_rate": 0.0,
            "iou_hit_rate": 0.0,
            "center_hit_rate": 0.0,
            "text_hit_rate": 0.0,
            "text_iou_hit_rate": 0.0,
            "text_center_hit_rate": 0.0,
            "label_match_rate": 0.0,
            "no_match_rate": 0.0,
            "mean_iou_element": 0.0,
            "mean_iou_text": 0.0,
            "mean_center_distance_px": None,
            "mean_grounding_latency_s": 0.0,
            "mean_score": 0.0,
        }
    distances = [
        float(r["center_distance_px"])
        for r in records
        if r.get("center_distance_px") is not None
    ]
    return {
        "n": n,
        "hit_rate": sum(1 for r in records if r["hit"]) / n,
        "iou_hit_rate": sum(1 for r in records if r["iou_element"] >= 0.5) / n,
        "center_hit_rate": sum(1 for r in records if r["center_hit"]) / n,
        "text_hit_rate": sum(1 for r in records if r["text_hit"]) / n,
        "text_iou_hit_rate": sum(1 for r in records if r["iou_text"] >= 0.5) / n,
        "text_center_hit_rate": sum(1 for r in records if r["text_center_hit"]) / n,
        "label_match_rate": sum(1 for r in records if r["label_match"]) / n,
        "no_match_rate": sum(1 for r in records if not r["matched"]) / n,
        "mean_iou_element": sum(float(r["iou_element"]) for r in records) / n,
        "mean_iou_text": sum(float(r["iou_text"]) for r in records) / n,
        "mean_center_distance_px": (
            sum(distances) / len(distances) if distances else None
        ),
        "mean_grounding_latency_s": (
            sum(float(r["grounding_latency_s"]) for r in records) / n
        ),
        "mean_score": sum(float(r["score"]) for r in records) / n,
    }


def _group_grounding_metrics(records: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record[key]), []).append(record)
    return {name: _grounding_metrics(subset) for name, subset in groups.items()}


def _load_phase10_ui_baseline(seed: int = 1337) -> dict:
    path = Path("reports/phase10_multimodal_results.json")
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ui = data.get("ui_grounding", {})
            overall = ui.get("overall", {})
            by_type = ui.get("by_query_type", {})
            return {
                "source": str(path),
                "num_screens": ui.get("num_screens"),
                "num_queries": ui.get("num_queries"),
                "iou_hit_rate": overall.get("iou_hit_rate"),
                "center_hit_rate": overall.get("center_hit_rate"),
                "label_resolution_accuracy": overall.get("label_resolution_accuracy"),
                "mean_iou": overall.get("mean_iou"),
                "text_query_iou_hit_rate": by_type.get("text", {}).get("iou_hit_rate"),
                "description_query_iou_hit_rate": by_type.get("description", {}).get(
                    "iou_hit_rate"
                ),
            }
        except Exception:
            pass
    fallback = run_synthetic_ui_grounding_evaluation(num_screens=4, seed=int(seed))
    overall = fallback.get("overall", {})
    by_type = fallback.get("by_query_type", {})
    return {
        "source": "recomputed:run_ui_grounding_evaluation(num_screens=4)",
        "num_screens": fallback.get("num_screens"),
        "num_queries": fallback.get("num_queries"),
        "iou_hit_rate": overall.get("iou_hit_rate"),
        "center_hit_rate": overall.get("center_hit_rate"),
        "label_resolution_accuracy": overall.get("label_resolution_accuracy"),
        "mean_iou": overall.get("mean_iou"),
        "text_query_iou_hit_rate": by_type.get("text", {}).get("iou_hit_rate"),
        "description_query_iou_hit_rate": by_type.get("description", {}).get(
            "iou_hit_rate"
        ),
    }


def parse_llm_index(response: str, num_boxes: int) -> int | None:
    text = str(response or "").strip()
    if not text or num_boxes <= 0:
        return None
    patterns = (
        r"^\s*(\d+)",
        r"index\s*[:=]?\s*(\d+)",
        r"answer\s*[:=]?\s*(\d+)",
        r"(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            index = int(match.group(1))
            if 0 <= index < int(num_boxes):
                return index
    return None


def _call_llm(llm_fn, prompt: str, system: str | None = None) -> tuple[str, float]:
    start = time.perf_counter()
    result = llm_fn(prompt, system=system)
    wall = float(time.perf_counter() - start)
    if isinstance(result, dict):
        text = str(result.get("text", result.get("response", "")) or "").strip()
        latency = float(result.get("elapsed_s", wall))
    else:
        text = str(result or "").strip()
        latency = wall
    return text, latency


def run_llm_box_chooser(
    screens: list[dict],
    boxes_by_screen: dict[str, list[dict]],
    llm_fn=None,
    model: str = DEFAULT_LLM_MODEL,
    max_queries: int = 16,
    seed: int = 1337,
) -> dict:
    """Ask an LLM to choose one OCR box index from a description query."""
    if llm_fn is None:
        client = OllamaClient(model=model)
        llm_fn = lambda prompt, system=None: client.generate(
            prompt, system=system, num_predict=8, temperature=0.0, seed=int(seed)
        )
    pairs: list[tuple[dict, dict]] = []
    for screen_index, screen in enumerate(screens):
        elements = screen.get("elements", [])
        if not elements:
            continue
        pairs.append((screen, elements[screen_index % len(elements)]))
    for screen_index, screen in enumerate(screens):
        if len(pairs) >= int(max_queries):
            break
        elements = screen.get("elements", [])
        if len(elements) > 1:
            pairs.append((screen, elements[(screen_index + 1) % len(elements)]))
    pairs = pairs[: max(0, int(max_queries))]
    system = "You are a UI grounding assistant. Reply with only the option number."
    records: list[dict] = []
    for pair_index, (screen, element) in enumerate(pairs):
        _progress(f"UI LLM box chooser {pair_index + 1}/{len(pairs)}")
        boxes = boxes_by_screen.get(str(screen["screen_id"]), [])
        if not boxes:
            continue
        query = str(element.get("paraphrase") or element.get("description") or element["text"])
        labels = "\n".join(
            f"{index}: {normalize_ocr_text(box.get('text', ''))}"
            for index, box in enumerate(boxes)
        )
        prompt = (
            f"Options:\n{labels}\n\n"
            f'Which option number matches this description: "{query}"?\n'
            "Reply with only the number."
        )
        try:
            response, latency = _call_llm(llm_fn, prompt, system=system)
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"{type(exc).__name__}: {exc}",
                "model": str(model),
                "num_queries": 0,
                "records": [],
            }
        parsed_index = parse_llm_index(response, len(boxes))
        pred_bbox = boxes[parsed_index]["bbox"] if parsed_index is not None else None
        element_bbox = tuple(float(v) for v in element["element_bbox"])
        text_bbox = tuple(float(v) for v in element["text_bbox"])
        iou_element = _bbox_iou(tuple(pred_bbox), element_bbox) if pred_bbox else 0.0
        iou_text = _bbox_iou(tuple(pred_bbox), text_bbox) if pred_bbox else 0.0
        center_hit = False
        text_center_hit = False
        if pred_bbox is not None:
            cx, cy = _center(tuple(pred_bbox))
            ex0, ey0, ex1, ey1 = element_bbox
            center_hit = bool(ex0 <= cx <= ex1 and ey0 <= cy <= ey1)
            tx0, ty0, tx1, ty1 = text_bbox
            text_center_hit = bool(tx0 <= cx <= tx1 and ty0 <= cy <= ty1)
        hit = bool(iou_element >= 0.5 or center_hit)
        text_hit = bool(iou_text >= 0.5 or text_center_hit)
        label_match = bool(
            parsed_index is not None
            and normalize_text(boxes[parsed_index]["text"])
            == normalize_text(element["text"])
        )
        heuristic = match_ocr_boxes(query, boxes, mode="description")
        heuristic_bbox = heuristic["bbox"]
        heuristic_hit = False
        heuristic_text_hit = False
        if heuristic_bbox is not None:
            h_iou = _bbox_iou(tuple(heuristic_bbox), element_bbox)
            h_text_iou = _bbox_iou(tuple(heuristic_bbox), text_bbox)
            h_cx, h_cy = _center(tuple(heuristic_bbox))
            ex0, ey0, ex1, ey1 = element_bbox
            tx0, ty0, tx1, ty1 = text_bbox
            heuristic_hit = bool(
                h_iou >= 0.5 or (ex0 <= h_cx <= ex1 and ey0 <= h_cy <= ey1)
            )
            heuristic_text_hit = bool(
                h_text_iou >= 0.5 or (tx0 <= h_cx <= tx1 and ty0 <= h_cy <= ty1)
            )
        records.append(
            {
                "screen_id": str(screen["screen_id"]),
                "element_id": str(element["element_id"]),
                "query": query,
                "target_text": str(element["text"]),
                "labels": [normalize_ocr_text(box.get("text", "")) for box in boxes],
                "raw_response": response,
                "parsed_index": parsed_index,
                "parse_ok": bool(parsed_index is not None),
                "pred_text": (
                    normalize_ocr_text(boxes[parsed_index]["text"])
                    if parsed_index is not None
                    else None
                ),
                "pred_bbox": pred_bbox,
                "iou_element": float(iou_element),
                "iou_text": float(iou_text),
                "center_hit": bool(center_hit),
                "text_center_hit": bool(text_center_hit),
                "hit": bool(hit),
                "text_hit": bool(text_hit),
                "label_match": bool(label_match),
                "latency_s": float(latency),
                "heuristic_match_type": heuristic["match_type"],
                "heuristic_hit": bool(heuristic_hit),
                "heuristic_text_hit": bool(heuristic_text_hit),
            }
        )
    n = len(records)
    latencies = [float(r["latency_s"]) for r in records]
    return {
        "available": True,
        "blocked": False,
        "error": None,
        "model": str(model),
        "num_queries": n,
        "hit_rate": sum(1 for r in records if r["hit"]) / n if n else 0.0,
        "text_hit_rate": sum(1 for r in records if r["text_hit"]) / n if n else 0.0,
        "label_match_rate": sum(1 for r in records if r["label_match"]) / n if n else 0.0,
        "parse_failure_rate": sum(1 for r in records if not r["parse_ok"]) / n if n else 0.0,
        "mean_latency_s": sum(latencies) / n if n else 0.0,
        "median_latency_s": _percentile(latencies, 50),
        "p95_latency_s": _percentile(latencies, 95),
        "heuristic_hit_rate": (
            sum(1 for r in records if r["heuristic_hit"]) / n if n else 0.0
        ),
        "heuristic_text_hit_rate": (
            sum(1 for r in records if r["heuristic_text_hit"]) / n if n else 0.0
        ),
        "records": records,
    }


def run_ui_grounding_evaluation(
    pages: tuple[dict, ...] = UI_PAGES,
    viewports: tuple[tuple[str, int, int], ...] = DEFAULT_UI_VIEWPORTS,
    themes: tuple[str, ...] = DEFAULT_UI_THEMES,
    seed: int = 1337,
    chrome_path: str | None = None,
    renderer_fn=None,
    ocr_fn=None,
    llm_fn=None,
    llm_model: str = DEFAULT_LLM_MODEL,
    max_llm_queries: int = 16,
    synthetic_baseline: dict | None = None,
    query_types: tuple[str, ...] = ("text", "description"),
    run_llm: bool = True,
) -> dict:
    """Render real HTML screenshots, OCR them, and score UI grounding."""
    if renderer_fn is None:
        try:
            screens = render_ui_screenshots(
                pages=pages,
                viewports=viewports,
                themes=themes,
                chrome_path=chrome_path,
            )
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"Playwright/Chrome unavailable: {type(exc).__name__}: {exc}",
                "num_screens": 0,
                "num_queries": 0,
                "overall": _grounding_metrics([]),
                "by_query_type": {},
                "by_kind": {},
                "by_viewport": {},
                "by_theme": {},
                "by_page": {},
                "synthetic_baseline": synthetic_baseline,
                "llm_box_chooser": {
                    "available": False,
                    "blocked": True,
                    "error": "renderer unavailable",
                },
                "screens": [],
                "records": [],
            }
    else:
        try:
            screens = renderer_fn(pages=pages, viewports=viewports, themes=themes)
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"Playwright/Chrome unavailable: {type(exc).__name__}: {exc}",
                "num_screens": 0,
                "num_queries": 0,
                "overall": _grounding_metrics([]),
                "by_query_type": {},
                "by_kind": {},
                "by_viewport": {},
                "by_theme": {},
                "by_page": {},
                "synthetic_baseline": synthetic_baseline,
                "llm_box_chooser": {
                    "available": False,
                    "blocked": True,
                    "error": "renderer unavailable",
                },
                "screens": [],
                "records": [],
            }
    if ocr_fn is None:
        try:
            ocr_fn = RapidOCREngine(mode="full")
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"RapidOCR unavailable: {type(exc).__name__}: {exc}",
                "num_screens": len(screens),
                "num_queries": 0,
                "overall": _grounding_metrics([]),
                "by_query_type": {},
                "by_kind": {},
                "by_viewport": {},
                "by_theme": {},
                "by_page": {},
                "synthetic_baseline": synthetic_baseline,
                "llm_box_chooser": {
                    "available": False,
                    "blocked": True,
                    "error": "OCR unavailable",
                },
                "screens": [],
                "records": [],
            }
    records: list[dict] = []
    screen_meta: list[dict] = []
    boxes_by_screen: dict[str, list[dict]] = {}
    try:
        screen_ocr_results = [
            _call_ocr(ocr_fn, screen["image"]) for screen in screens
        ]
    except Exception as exc:
        return {
            "available": False,
            "blocked": True,
            "error": f"RapidOCR failed on screenshots: {type(exc).__name__}: {exc}",
            "num_screens": len(screens),
            "num_queries": 0,
            "overall": _grounding_metrics([]),
            "by_query_type": {},
            "by_kind": {},
            "by_viewport": {},
            "by_theme": {},
            "by_page": {},
            "synthetic_baseline": synthetic_baseline,
            "llm_box_chooser": {
                "available": False,
                "blocked": True,
                "error": "OCR failed",
            },
            "screens": [],
            "records": [],
        }
    for screen_index, (screen, (boxes, ocr_latency)) in enumerate(
        zip(screens, screen_ocr_results)
    ):
        _progress(
            f"UI screen {screen_index + 1}/{len(screens)}: {screen.get('screen_id')}"
        )
        ordered = sort_boxes_reading_order(boxes, mode="page")
        boxes_by_screen[str(screen["screen_id"])] = ordered
        screen_meta.append(
            {
                "screen_id": str(screen["screen_id"]),
                "page_id": str(screen.get("page_id", "")),
                "viewport": str(screen.get("viewport", "")),
                "width": int(screen.get("width", 0)),
                "height": int(screen.get("height", 0)),
                "theme": str(screen.get("theme", "")),
                "ocr_latency_s": float(ocr_latency),
                "ocr_boxes": ordered,
                "elements": [
                    {
                        "element_id": str(el["element_id"]),
                        "kind": str(el["kind"]),
                        "text": str(el["text"]),
                        "description": str(el.get("description", "")),
                        "paraphrase": str(el.get("paraphrase", "")),
                        "element_bbox": [float(v) for v in el["element_bbox"]],
                        "text_bbox": [float(v) for v in el["text_bbox"]],
                    }
                    for el in screen.get("elements", [])
                ],
            }
        )
        for element in screen.get("elements", []):
            for query_type in query_types:
                if query_type == "text":
                    query = str(element["text"])
                elif query_type == "description":
                    query = str(element.get("description", ""))
                else:
                    raise ValueError(f"unknown query type: {query_type!r}")
                records.append(
                    ground_ui_query(screen, element, query, ordered, mode=query_type)
                )
    overall = _grounding_metrics(records)
    by_query_type = {
        query_type: _grounding_metrics(
            [r for r in records if r["query_type"] == query_type]
        )
        for query_type in query_types
    }
    if synthetic_baseline is None:
        synthetic_baseline = _load_phase10_ui_baseline(seed=seed)
    if run_llm:
        llm_result = run_llm_box_chooser(
            screen_meta,
            boxes_by_screen,
            llm_fn=llm_fn,
            model=llm_model,
            max_queries=max_llm_queries,
            seed=seed,
        )
    else:
        llm_result = {
            "available": False,
            "blocked": False,
            "skipped": True,
            "reason": "LLM box chooser disabled",
            "model": str(llm_model),
            "num_queries": 0,
            "records": [],
        }
    return {
        "available": True,
        "blocked": False,
        "error": None,
        "engine": "rapidocr_onnxruntime",
        "renderer": "playwright_system_chrome",
        "num_screens": len(screen_meta),
        "num_queries": len(records),
        "overall": overall,
        "by_query_type": by_query_type,
        "by_kind": _group_grounding_metrics(records, "kind"),
        "by_viewport": _group_grounding_metrics(records, "viewport"),
        "by_theme": _group_grounding_metrics(records, "theme"),
        "by_page": _group_grounding_metrics(records, "page_id"),
        "synthetic_baseline": synthetic_baseline,
        "llm_box_chooser": llm_result,
        "screens": screen_meta,
        "records": records,
        "config": {
            "seed": int(seed),
            "pages": [str(p["page_id"]) for p in pages],
            "viewports": [
                {"name": name, "width": int(w), "height": int(h)}
                for name, w, h in viewports
            ],
            "themes": list(themes),
            "query_types": list(query_types),
            "max_llm_queries": int(max_llm_queries),
            "llm_model": str(llm_model),
        },
    }


# --- real voice ------------------------------------------------------------


def response_relevance(response: str, keywords) -> dict:
    """Keyword check for assistant response relevance."""
    text = str(response or "").lower()
    hits: list[str] = []
    for keyword in keywords or ():
        word = str(keyword).lower().strip()
        if not word:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text):
            hits.append(str(keyword))
    return {"relevant": bool(hits), "hits": hits, "num_hits": len(hits)}


def wav_duration_s(wav_path: str | Path) -> float:
    with wave.open(str(wav_path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return float(frames / rate) if rate else 0.0


class SapiTTS:
    """Windows SAPI TTS through win32com (SAPI.SpVoice + SAPI.SpFileStream)."""

    def __init__(self) -> None:
        import win32com.client

        self._win32com = win32com.client
        self.voice = win32com.client.Dispatch("SAPI.SpVoice")
        self._voices = self.voice.GetVoices()
        self.voices: list[dict] = []
        for index in range(self._voices.Count):
            item = self._voices.Item(index)
            self.voices.append(
                {
                    "index": index,
                    "name": str(item.GetDescription()),
                    "attribute_name": str(item.GetAttribute("Name")),
                    "language": str(item.GetAttribute("Language")),
                    "gender": str(item.GetAttribute("Gender")),
                }
            )

    def synthesize(
        self,
        text: str,
        wav_path: str | Path,
        voice_index: int = 0,
        rate: int = 0,
    ) -> dict:
        start = time.perf_counter()
        stream = None
        try:
            if self._voices.Count:
                self.voice.Voice = self._voices.Item(
                    int(voice_index) % self._voices.Count
                )
            self.voice.Rate = int(rate)
            path = Path(wav_path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = self._win32com.Dispatch("SAPI.SpFileStream")
            stream.Open(str(path), 3, False)
            self.voice.AudioOutputStream = stream
            self.voice.Speak(str(text))
            stream.Close()
            stream = None
            elapsed = float(time.perf_counter() - start)
            size = path.stat().st_size if path.exists() else 0
            return {
                "ok": bool(size > 0),
                "elapsed_s": elapsed,
                "size_bytes": int(size),
                "error": None if size > 0 else "wav file was not created",
            }
        except Exception as exc:
            if stream is not None:
                try:
                    stream.Close()
                except Exception:
                    pass
            return {
                "ok": False,
                "elapsed_s": float(time.perf_counter() - start),
                "size_bytes": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }


class OllamaClient:
    """Minimal stdlib Ollama /api/generate client."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_LLM_MODEL,
        timeout: float = 300.0,
        transport=None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model)
        self.timeout = float(timeout)
        self.transport = transport

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        if self.transport is not None:
            return self.transport(url, payload, self.timeout)
        data = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(3):
            request = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(
            f"ollama request failed: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        num_predict: int = 64,
        temperature: float = 0.0,
        seed: int = 42,
        think: bool = False,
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
        data = self._post("/api/generate", payload)
        elapsed = float(time.perf_counter() - start)
        return {
            "text": str(data.get("response", "") or "").strip(),
            "elapsed_s": elapsed,
            "total_duration_s": float(data.get("total_duration", 0) or 0) / 1e9,
            "load_duration_s": float(data.get("load_duration", 0) or 0) / 1e9,
            "eval_count": data.get("eval_count"),
            "model": self.model,
        }


class RealWhisperTranscriber:
    """faster-whisper wrapper with greedy decoding and bounded CPU threads."""

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = "cpu",
        compute_type: str = "int8",
        local_files_only: bool = True,
        cache_dir: str | Path | None = None,
        beam_size: int = 1,
        cpu_threads: int = 4,
        num_workers: int = 1,
    ) -> None:
        from faster_whisper import WhisperModel

        from tiny_llm.multimodal_eval import find_faster_whisper_snapshot

        snapshot = find_faster_whisper_snapshot(model_size, cache_dir=cache_dir)
        self.model_path = str(snapshot) if snapshot is not None else str(model_size)
        self.device = str(device)
        self.compute_type = str(compute_type)
        self.beam_size = int(beam_size)
        self.cpu_threads = int(cpu_threads)
        self.num_workers = int(num_workers)
        start = time.perf_counter()
        self.model = WhisperModel(
            self.model_path,
            device=self.device,
            compute_type=self.compute_type,
            local_files_only=bool(local_files_only),
            cpu_threads=self.cpu_threads,
            num_workers=self.num_workers,
        )
        self.load_s = float(time.perf_counter() - start)

    def transcribe(self, wav_path: str | Path) -> dict:
        start = time.perf_counter()
        segments, info = self.model.transcribe(
            str(wav_path), beam_size=self.beam_size
        )
        transcript = " ".join(
            segment.text.strip() for segment in segments
        ).strip()
        elapsed = float(time.perf_counter() - start)
        return {
            "transcript": transcript,
            "elapsed_s": elapsed,
            "duration_s": getattr(info, "duration", None),
            "language": getattr(info, "language", None),
            "language_probability": getattr(info, "language_probability", None),
            "model_path": self.model_path,
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "cpu_threads": self.cpu_threads,
        }


def _asr_metrics(clips: list[dict]) -> dict:
    scored = [clip for clip in clips if clip.get("asr_ok")]
    n = len(scored)
    if n == 0:
        return {
            "n": 0,
            "mean_wer": None,
            "median_wer": None,
            "exact_match_rate": None,
            "mean_rtf": None,
            "median_rtf": None,
            "mean_asr_latency_s": None,
            "median_asr_latency_s": None,
            "p95_asr_latency_s": None,
            "by_voice": {},
            "by_rate": {},
        }
    wers = [float(c["wer"]) for c in scored]
    rtfs = [float(c["rtf"]) for c in scored if c.get("rtf") is not None]
    latencies = [float(c["asr_latency_s"]) for c in scored]

    def _group(key: str) -> dict:
        groups: dict[str, list[dict]] = {}
        for clip in scored:
            groups.setdefault(str(clip[key]), []).append(clip)
        return {
            name: {
                "n": len(subset),
                "mean_wer": sum(float(c["wer"]) for c in subset) / len(subset),
                "mean_rtf": (
                    sum(float(c["rtf"]) for c in subset if c.get("rtf") is not None)
                    / max(
                        1,
                        sum(1 for c in subset if c.get("rtf") is not None),
                    )
                ),
                "mean_asr_latency_s": sum(
                    float(c["asr_latency_s"]) for c in subset
                )
                / len(subset),
            }
            for name, subset in groups.items()
        }

    return {
        "n": n,
        "mean_wer": sum(wers) / n,
        "median_wer": _percentile(wers, 50),
        "exact_match_rate": sum(1 for c in scored if c["exact_match"]) / n,
        "mean_rtf": sum(rtfs) / len(rtfs) if rtfs else None,
        "median_rtf": _percentile(rtfs, 50),
        "mean_asr_latency_s": sum(latencies) / n,
        "median_asr_latency_s": _percentile(latencies, 50),
        "p95_asr_latency_s": _percentile(latencies, 95),
        "by_voice": _group("voice_name"),
        "by_rate": _group("rate"),
    }


def run_voice_llm_stage(
    clips: list[dict],
    sentences: tuple[dict, ...] | list[dict],
    tts_fn,
    llm_fn=None,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    seed: int = 1337,
    vad_silence_s: float = 0.3,
    max_response_start_s: float = 2.0,
    max_turn_latency_s: float = 5.0,
    tmp_path: str | Path | None = None,
) -> dict:
    """Run the LLM assistant stage over ASR clips and score relevance/latency."""
    if llm_fn is None:
        client = OllamaClient(base_url=ollama_url, model=llm_model)
        llm_fn = lambda prompt, system=None: client.generate(
            prompt,
            system=system,
            num_predict=48,
            temperature=0.0,
            seed=int(seed),
        )
    system = "You are a concise voice assistant. Reply in one short sentence."
    responder = RuleResponder()
    turns: list[dict] = []
    rule_responses: list[dict] = []
    llm_error: str | None = None
    temp_ctx = None
    if tmp_path is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="tiny_llm_voice_llm_")
        work_dir = Path(temp_ctx.name)
    else:
        work_dir = Path(tmp_path)
    try:
        for sentence_index, sentence in enumerate(sentences):
            sentence_id = str(sentence.get("id", sentence_index))
            sentence_clips = [
                c
                for c in clips
                if str(c.get("sentence_id")) == sentence_id and c.get("asr_ok")
            ]
            if not sentence_clips:
                continue
            clip = sentence_clips[0]
            transcript = str(clip.get("transcript", ""))
            keywords = sentence.get("keywords", ())
            rule_start = time.perf_counter()
            rule_text = responder.respond(transcript)
            rule_latency = float(time.perf_counter() - rule_start)
            rule_rel = response_relevance(rule_text, keywords)
            rule_responses.append(
                {
                    "sentence_id": sentence_id,
                    "transcript": transcript,
                    "response_text": rule_text,
                    "relevant": bool(rule_rel["relevant"]),
                    "hits": rule_rel["hits"],
                    "latency_s": rule_latency,
                }
            )
            if llm_error is not None:
                continue
            _progress(f"Voice LLM turn {sentence_index + 1}/{len(sentences)}")
            try:
                response_text, llm_latency = _call_llm(
                    llm_fn, transcript, system=system
                )
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {exc}"
                continue
            relevance = response_relevance(response_text, keywords)
            response_wav = work_dir / f"assistant_{sentence_index:02d}.wav"
            tts_start = time.perf_counter()
            tts_result = tts_fn(
                response_text or "Okay.",
                response_wav,
                voice_index=int(clip.get("voice_index", 0)),
                rate=0,
            )
            tts_latency = float(time.perf_counter() - tts_start)
            if isinstance(tts_result, dict):
                tts_ok = bool(tts_result.get("ok")) and response_wav.exists()
                tts_error = tts_result.get("error")
                tts_latency = float(tts_result.get("elapsed_s", tts_latency))
            else:
                tts_ok = bool(tts_result) and response_wav.exists()
                tts_error = None
            asr_latency = float(clip.get("asr_latency_s") or 0.0)
            response_start_s = float(vad_silence_s + asr_latency + llm_latency)
            turn_latency_s = float(response_start_s + tts_latency)
            e2e_latency_s = float(asr_latency + llm_latency + tts_latency)
            turns.append(
                {
                    "sentence_id": sentence_id,
                    "reference_text": str(sentence["text"]),
                    "transcript": transcript,
                    "wer": float(clip.get("wer") or 0.0),
                    "asr_latency_s": asr_latency,
                    "response_text": response_text,
                    "relevant": bool(relevance["relevant"]),
                    "keyword_hits": relevance["hits"],
                    "llm_latency_s": float(llm_latency),
                    "tts_ok": bool(tts_ok),
                    "tts_error": tts_error,
                    "tts_latency_s": float(tts_latency),
                    "vad_silence_s": float(vad_silence_s),
                    "response_start_s": response_start_s,
                    "turn_latency_s": turn_latency_s,
                    "e2e_latency_s": e2e_latency_s,
                    "turn_taking_ok": bool(
                        response_start_s <= float(max_response_start_s)
                        and bool(transcript.strip())
                    ),
                    "turn_ok_at_5s": bool(
                        response_start_s <= 5.0 and bool(transcript.strip())
                    ),
                    "turn_ok_at_max_latency": bool(
                        turn_latency_s <= float(max_turn_latency_s)
                        and bool(transcript.strip())
                    ),
                }
            )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
    if llm_error is not None and not turns:
        llm_summary: dict = {
            "available": False,
            "blocked": True,
            "error": llm_error,
            "model": str(llm_model),
            "num_turns": 0,
            "turns": [],
        }
    else:
        n_turns = len(turns)
        llm_latencies = [t["llm_latency_s"] for t in turns]
        response_starts = [t["response_start_s"] for t in turns]
        turn_latencies = [t["turn_latency_s"] for t in turns]
        e2e_latencies = [t["e2e_latency_s"] for t in turns]
        tts_latencies = [t["tts_latency_s"] for t in turns]
        llm_summary = {
            "available": True,
            "blocked": False,
            "error": llm_error,
            "model": str(llm_model),
            "num_turns": n_turns,
            "relevance_rate": (
                sum(1 for t in turns if t["relevant"]) / n_turns if n_turns else 0.0
            ),
            "mean_keyword_hits": (
                sum(len(t["keyword_hits"]) for t in turns) / n_turns
                if n_turns
                else 0.0
            ),
            "mean_llm_latency_s": (
                sum(llm_latencies) / n_turns if n_turns else 0.0
            ),
            "median_llm_latency_s": _percentile(llm_latencies, 50),
            "p95_llm_latency_s": _percentile(llm_latencies, 95),
            "mean_tts_latency_s": (
                sum(tts_latencies) / n_turns if n_turns else 0.0
            ),
            "mean_response_start_s": (
                sum(response_starts) / n_turns if n_turns else 0.0
            ),
            "median_response_start_s": _percentile(response_starts, 50),
            "mean_turn_latency_s": (
                sum(turn_latencies) / n_turns if n_turns else 0.0
            ),
            "median_turn_latency_s": _percentile(turn_latencies, 50),
            "p95_turn_latency_s": _percentile(turn_latencies, 95),
            "mean_e2e_latency_s": (
                sum(e2e_latencies) / n_turns if n_turns else 0.0
            ),
            "turn_taking_success_rate": (
                sum(1 for t in turns if t["turn_taking_ok"]) / n_turns
                if n_turns
                else 0.0
            ),
            "turn_taking_success_rate_at_5s": (
                sum(1 for t in turns if t["turn_ok_at_5s"]) / n_turns
                if n_turns
                else 0.0
            ),
            "turn_success_rate_at_max_latency": (
                sum(1 for t in turns if t["turn_ok_at_max_latency"]) / n_turns
                if n_turns
                else 0.0
            ),
            "turns": turns,
        }
    rule_baseline = {
        "num_turns": len(rule_responses),
        "relevance_rate": (
            sum(1 for r in rule_responses if r["relevant"]) / len(rule_responses)
            if rule_responses
            else 0.0
        ),
        "mean_latency_s": (
            sum(r["latency_s"] for r in rule_responses) / len(rule_responses)
            if rule_responses
            else 0.0
        ),
        "responses": rule_responses,
    }
    return {"llm": llm_summary, "rule_baseline": rule_baseline, "turns": turns}


def run_voice_evaluation(
    sentences: tuple[dict, ...] = DEFAULT_VOICE_SENTENCES,
    voices: list[dict] | None = None,
    rates: tuple[int, ...] = (0, 2, -2),
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    device: str = "cpu",
    compute_type: str = "int8",
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    seed: int = 1337,
    tts_fn=None,
    transcriber_factory=None,
    llm_fn=None,
    run_llm: bool = True,
    run_small_model: bool = False,
    voice_assignment: str = "cycle",
    vad_silence_s: float = 0.3,
    max_response_start_s: float = 2.0,
    max_turn_latency_s: float = 5.0,
) -> dict:
    """Synthesize speech with SAPI, transcribe with Whisper, respond with qwen3."""
    if not sentences:
        raise ValueError("sentences must not be empty")
    tts_engine = None
    if tts_fn is None:
        try:
            tts_engine = SapiTTS()
            tts_fn = tts_engine.synthesize
            if voices is None:
                voices = list(tts_engine.voices)
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"SAPI TTS unavailable: {type(exc).__name__}: {exc}",
                "tts": {
                    "available": False,
                    "blocked": True,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                "asr": {"available": False, "blocked": True, "reason": "TTS unavailable"},
                "llm": {"available": False, "blocked": True, "reason": "TTS unavailable"},
                "rule_baseline": {},
                "clips": [],
                "turns": [],
            }
    if voices is None:
        voices = [{"index": 0, "name": "voice0", "language": "", "gender": ""}]
    if not voices:
        raise ValueError("voices must not be empty")
    if not rates:
        raise ValueError("rates must not be empty")
    if voice_assignment not in ("cycle", "all"):
        raise ValueError(f"unknown voice_assignment: {voice_assignment!r}")
    clips: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="tiny_llm_real_voice_") as tmp:
        tmp_path = Path(tmp)
        for sentence_index, sentence in enumerate(sentences):
            text = str(sentence["text"])
            rate = int(rates[sentence_index % len(rates)])
            if voice_assignment == "all":
                sentence_voices = list(enumerate(voices))
            else:
                position = sentence_index % len(voices)
                sentence_voices = [(position, voices[position])]
            for voice_position, voice in sentence_voices:
                voice_index = int(voice.get("index", voice_position))
                wav_path = tmp_path / f"user_{sentence_index:02d}_v{voice_position}.wav"
                result = tts_fn(
                    text, wav_path, voice_index=voice_index, rate=rate
                )
                if not isinstance(result, dict):
                    result = {"ok": bool(result), "elapsed_s": 0.0, "error": None}
                ok = bool(result.get("ok")) and wav_path.exists()
                duration = wav_duration_s(wav_path) if ok else 0.0
                clips.append(
                    {
                        "clip_id": f"{sentence.get('id', sentence_index)}_v{voice_position}",
                        "sentence_id": str(sentence.get("id", sentence_index)),
                        "reference_text": text,
                        "voice_index": voice_index,
                        "voice_name": str(voice.get("name", f"voice{voice_index}")),
                        "voice_language": str(voice.get("language", "")),
                        "rate": rate,
                        "tts_ok": bool(ok),
                        "tts_error": result.get("error"),
                        "tts_latency_s": float(result.get("elapsed_s", 0.0)),
                        "audio_duration_s": float(duration),
                        "asr_ok": False,
                        "transcript": "",
                        "asr_latency_s": None,
                        "rtf": None,
                        "wer": None,
                        "exact_match": False,
                        "asr_error": None,
                        "_wav_path": str(wav_path),
                    }
                )
        tts_summary = {
            "available": True,
            "blocked": False,
            "backend": "sapi_win32com" if tts_engine is not None else "injected",
            "voices": [
                {
                    "index": int(v.get("index", i)),
                    "name": str(v.get("name", f"voice{i}")),
                    "language": str(v.get("language", "")),
                    "gender": str(v.get("gender", "")),
                }
                for i, v in enumerate(voices)
            ],
            "rates": [int(r) for r in rates],
            "num_clips": len(clips),
            "num_ok": sum(1 for c in clips if c["tts_ok"]),
            "mean_tts_latency_s": (
                sum(c["tts_latency_s"] for c in clips) / len(clips) if clips else 0.0
            ),
            "mean_audio_duration_s": (
                sum(c["audio_duration_s"] for c in clips if c["tts_ok"])
                / max(1, sum(1 for c in clips if c["tts_ok"]))
            ),
        }
        if tts_summary["num_ok"] == 0:
            errors = [c["tts_error"] for c in clips if c["tts_error"]]
            return {
                "available": False,
                "blocked": True,
                "error": f"all SAPI TTS clips failed: {errors[:3]}",
                "tts": tts_summary,
                "asr": {"available": False, "blocked": True, "reason": "TTS failed"},
                "llm": {"available": False, "blocked": True, "reason": "TTS failed"},
                "rule_baseline": {},
                "clips": clips,
                "turns": [],
            }
        factory = (
            transcriber_factory
            if transcriber_factory is not None
            else RealWhisperTranscriber
        )
        try:
            transcriber = factory(
                model_size=whisper_model,
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        except Exception as exc:
            return {
                "available": False,
                "blocked": True,
                "error": f"faster-whisper unavailable: {type(exc).__name__}: {exc}",
                "tts": tts_summary,
                "asr": {
                    "available": False,
                    "blocked": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "model_size": str(whisper_model),
                    "device": str(device),
                    "compute_type": str(compute_type),
                },
                "llm": {"available": False, "blocked": True, "reason": "ASR unavailable"},
                "rule_baseline": {},
                "clips": clips,
                "turns": [],
            }
        model_load_s = float(getattr(transcriber, "load_s", 0.0))
        model_path = getattr(transcriber, "model_path", None)
        for clip_index, clip in enumerate(clips):
            if not clip["tts_ok"]:
                continue
            _progress(
                f"Voice ASR clip {clip_index + 1}/{len(clips)}: {clip['clip_id']}"
            )
            wav_path = Path(clip["_wav_path"])
            try:
                result = transcriber.transcribe(str(wav_path))
                transcript = str(result.get("transcript", "") or "").strip()
                asr_latency = float(result.get("elapsed_s", 0.0))
                duration = float(
                    clip["audio_duration_s"] or result.get("duration_s") or 0.0
                )
                rtf = float(asr_latency / duration) if duration > 0 else None
                clip.update(
                    {
                        "asr_ok": True,
                        "transcript": transcript,
                        "asr_latency_s": asr_latency,
                        "rtf": rtf,
                        "wer": float(word_error_rate(clip["reference_text"], transcript)),
                        "exact_match": bool(
                            normalize_text(clip["reference_text"])
                            == normalize_text(transcript)
                        ),
                        "asr_error": None,
                    }
                )
            except Exception as exc:
                clip["asr_error"] = f"{type(exc).__name__}: {exc}"
        for clip in clips:
            clip.pop("_wav_path", None)
        asr_summary = {
            "available": True,
            "blocked": False,
            "error": None,
            "model_size": str(whisper_model),
            "model_path": model_path,
            "device": str(device),
            "compute_type": str(compute_type),
            "beam_size": int(getattr(transcriber, "beam_size", 0) or 0),
            "cpu_threads": int(getattr(transcriber, "cpu_threads", 0) or 0),
            "model_load_s": model_load_s,
            **_asr_metrics(clips),
        }
        if run_llm:
            stage = run_voice_llm_stage(
                clips=clips,
                sentences=sentences,
                tts_fn=tts_fn,
                llm_fn=llm_fn,
                llm_model=llm_model,
                ollama_url=ollama_url,
                seed=seed,
                vad_silence_s=vad_silence_s,
                max_response_start_s=max_response_start_s,
                max_turn_latency_s=max_turn_latency_s,
                tmp_path=tmp_path,
            )
            llm_summary = stage["llm"]
            rule_baseline = stage["rule_baseline"]
            turns = stage["turns"]
        else:
            turns = []
            llm_summary = {
                "available": False,
                "blocked": False,
                "skipped": True,
                "reason": "LLM stage disabled",
                "model": str(llm_model),
                "num_turns": 0,
                "turns": [],
            }
            rule_baseline = {
                "num_turns": 0,
                "relevance_rate": 0.0,
                "mean_latency_s": 0.0,
                "responses": [],
            }
        small_model: dict = {
            "available": False,
            "blocked": False,
            "skipped": True,
            "reason": "small model comparison disabled",
        }
        if run_small_model:
            del transcriber
            gc.collect()
            try:
                small = RealWhisperTranscriber(
                    model_size="small",
                    device=device,
                    compute_type=compute_type,
                    local_files_only=True,
                )
                subset = [
                    c for c in clips if c["tts_ok"] and c["voice_name"] == clips[0]["voice_name"]
                ][:4]
                small_clips = []
                for clip in subset:
                    wav_path = tmp_path / f"small_{len(small_clips)}.wav"
                    tts_fn(
                        clip["reference_text"],
                        wav_path,
                        voice_index=int(clip["voice_index"]),
                        rate=int(clip["rate"]),
                    )
                    result = small.transcribe(str(wav_path))
                    transcript = str(result.get("transcript", "") or "").strip()
                    duration = wav_duration_s(wav_path)
                    latency = float(result.get("elapsed_s", 0.0))
                    small_clips.append(
                        {
                            "sentence_id": clip["sentence_id"],
                            "reference_text": clip["reference_text"],
                            "transcript": transcript,
                            "wer": float(
                                word_error_rate(clip["reference_text"], transcript)
                            ),
                            "asr_latency_s": latency,
                            "rtf": float(latency / duration) if duration > 0 else None,
                        }
                    )
                small_model = {
                    "available": True,
                    "blocked": False,
                    "error": None,
                    "model_size": "small",
                    "model_path": small.model_path,
                    "model_load_s": float(small.load_s),
                    "num_clips": len(small_clips),
                    "mean_wer": (
                        sum(c["wer"] for c in small_clips) / len(small_clips)
                        if small_clips
                        else None
                    ),
                    "mean_rtf": (
                        sum(c["rtf"] for c in small_clips if c["rtf"] is not None)
                        / max(1, sum(1 for c in small_clips if c["rtf"] is not None))
                        if small_clips
                        else None
                    ),
                    "clips": small_clips,
                }
            except Exception as exc:
                small_model = {
                    "available": False,
                    "blocked": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "model_size": "small",
                }
        return {
            "available": True,
            "blocked": False,
            "error": None,
            "tts": tts_summary,
            "asr": asr_summary,
            "llm": llm_summary,
            "rule_baseline": rule_baseline,
            "small_model": small_model,
            "clips": clips,
            "turns": turns,
            "config": {
                "seed": int(seed),
                "whisper_model": str(whisper_model),
                "device": str(device),
                "compute_type": str(compute_type),
                "llm_model": str(llm_model),
                "ollama_url": str(ollama_url),
                "vad_silence_s": float(vad_silence_s),
                "max_response_start_s": float(max_response_start_s),
                "max_turn_latency_s": float(max_turn_latency_s),
                "num_sentences": len(sentences),
                "num_voices": len(voices),
                "voice_assignment": str(voice_assignment),
                "rates": [int(r) for r in rates],
            },
        }


# --- combined evaluation ---------------------------------------------------


def _skipped_section(reason: str) -> dict:
    return {
        "available": False,
        "blocked": False,
        "skipped": True,
        "reason": reason,
    }


def _checkpoint_path(checkpoint_dir: str | Path | None, name: str) -> Path | None:
    if checkpoint_dir is None:
        return None
    return Path(checkpoint_dir) / f"{name}.json"


def _load_checkpoint(checkpoint_dir: str | Path | None, name: str) -> dict | None:
    path = _checkpoint_path(checkpoint_dir, name)
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_checkpoint(
    checkpoint_dir: str | Path | None, name: str, data: dict
) -> None:
    path = _checkpoint_path(checkpoint_dir, name)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def run_multimodal_real_eval(
    results_path: str | Path = DEFAULT_RESULTS,
    seed: int = 1337,
    skip_ocr: bool = False,
    skip_ui: bool = False,
    skip_voice: bool = False,
    skip_llm: bool = False,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    small_model: bool = False,
    max_ocr_images: int | None = None,
    max_llm_queries: int = 16,
    fonts: tuple[tuple[str, str | None], ...] = DEFAULT_FONTS,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    perturbations: tuple[str, ...] = DEFAULT_PERTURBATIONS,
    phrases: tuple[str, ...] = OCR_PHRASES,
    digit_sizes: tuple[int, ...] = (18, 22, 26),
    digit_perturbations: tuple[str, ...] = ("clean", "noise"),
    digits: tuple[int, ...] = tuple(range(10)),
    pages: tuple[dict, ...] = UI_PAGES,
    viewports: tuple[tuple[str, int, int], ...] = DEFAULT_UI_VIEWPORTS,
    themes: tuple[str, ...] = DEFAULT_UI_THEMES,
    sentences: tuple[dict, ...] = DEFAULT_VOICE_SENTENCES,
    voices: list[dict] | None = None,
    rates: tuple[int, ...] = (0, 2, -2),
    voice_assignment: str = "cycle",
    font_dir: str | Path | None = None,
    chrome_path: str | None = None,
    ocr_fn=None,
    digit_ocr_fn=None,
    renderer_fn=None,
    ui_ocr_fn=None,
    llm_fn=None,
    tts_fn=None,
    transcriber_factory=None,
    voice_llm_fn=None,
    synthetic_baseline: dict | None = None,
    mlp=None,
    checkpoint_dir: str | Path | None = None,
    reuse_checkpoints: bool = False,
) -> dict:
    """Run real OCR, UI grounding, and voice evaluations and write results."""
    cached_ocr = (
        _load_checkpoint(checkpoint_dir, "ocr") if reuse_checkpoints else None
    )
    if skip_ocr:
        ocr_section = _skipped_section("disabled by --skip-ocr")
    elif cached_ocr is not None:
        _progress("Reusing OCR checkpoint")
        ocr_section = cached_ocr
    else:
        try:
            text_lines = run_real_ocr_evaluation(
                fonts=fonts,
                sizes=sizes,
                perturbations=perturbations,
                phrases=phrases,
                seed=seed,
                font_dir=font_dir,
                ocr_fn=ocr_fn,
                max_images=max_ocr_images,
            )
            digits_section = run_digit_comparison(
                fonts=fonts,
                sizes=digit_sizes,
                perturbations=digit_perturbations,
                digits=digits,
                seed=seed,
                font_dir=font_dir,
                ocr_fn=digit_ocr_fn,
                mlp=mlp,
            )
            ocr_section = {
                "available": bool(
                    text_lines.get("available") or digits_section.get("available")
                ),
                "blocked": bool(
                    text_lines.get("blocked") and digits_section.get("blocked")
                ),
                "error": text_lines.get("error") or digits_section.get("error"),
                "text_lines": text_lines,
                "digits": digits_section,
            }
            _save_checkpoint(checkpoint_dir, "ocr", ocr_section)
        except Exception as exc:
            ocr_section = {
                "available": False,
                "blocked": True,
                "error": f"OCR evaluation failed: {type(exc).__name__}: {exc}",
                "text_lines": {},
                "digits": {},
            }
    cached_ui = (
        _load_checkpoint(checkpoint_dir, "ui_grounding")
        if reuse_checkpoints
        else None
    )
    if skip_ui:
        ui_section = _skipped_section("disabled by --skip-ui")
    elif cached_ui is not None:
        _progress("Reusing UI grounding checkpoint")
        ui_section = cached_ui
    else:
        try:
            ui_section = run_ui_grounding_evaluation(
                pages=pages,
                viewports=viewports,
                themes=themes,
                seed=seed,
                chrome_path=chrome_path,
                renderer_fn=renderer_fn,
                ocr_fn=ui_ocr_fn,
                llm_fn=llm_fn,
                llm_model=llm_model,
                max_llm_queries=max_llm_queries,
                synthetic_baseline=synthetic_baseline,
                run_llm=not skip_llm,
            )
            _save_checkpoint(checkpoint_dir, "ui_grounding", ui_section)
        except Exception as exc:
            ui_section = {
                "available": False,
                "blocked": True,
                "error": f"UI grounding evaluation failed: {type(exc).__name__}: {exc}",
            }
    cached_voice = (
        _load_checkpoint(checkpoint_dir, "voice") if reuse_checkpoints else None
    )
    if skip_voice:
        voice_section = _skipped_section("disabled by --skip-voice")
    elif cached_voice is not None:
        _progress("Reusing voice checkpoint")
        voice_section = cached_voice
    else:
        try:
            voice_section = run_voice_evaluation(
                sentences=sentences,
                voices=voices,
                rates=rates,
                whisper_model=whisper_model,
                llm_model=llm_model,
                ollama_url=ollama_url,
                seed=seed,
                tts_fn=tts_fn,
                transcriber_factory=transcriber_factory,
                llm_fn=voice_llm_fn,
                run_llm=not skip_llm,
                run_small_model=small_model,
                voice_assignment=voice_assignment,
            )
            _save_checkpoint(checkpoint_dir, "voice", voice_section)
        except Exception as exc:
            voice_section = {
                "available": False,
                "blocked": True,
                "error": f"Voice evaluation failed: {type(exc).__name__}: {exc}",
            }
    summary: dict = {}
    if ocr_section.get("available"):
        text_lines = ocr_section.get("text_lines", {})
        digits = ocr_section.get("digits", {})
        if text_lines.get("available"):
            summary.update(
                {
                    "ocr_text_exact_match_rate": text_lines["overall"][
                        "exact_match_rate"
                    ],
                    "ocr_text_mean_cer": text_lines["overall"]["mean_cer"],
                    "ocr_text_mean_wer": text_lines["overall"]["mean_wer"],
                    "ocr_text_mean_latency_s": text_lines["overall"][
                        "mean_latency_s"
                    ],
                    "ocr_text_num_images": text_lines["num_images"],
                }
            )
        if digits.get("available"):
            summary.update(
                {
                    "ocr_digit_mlp_accuracy": digits["mlp"]["accuracy"],
                    "ocr_digit_rapidocr_accuracy": digits["rapidocr"]["accuracy"],
                    "ocr_digit_num_samples": digits["num_samples"],
                }
            )
    if ui_section.get("available"):
        summary.update(
            {
                "ui_hit_rate": ui_section["overall"]["hit_rate"],
                "ui_text_hit_rate": ui_section["overall"]["text_hit_rate"],
                "ui_text_query_hit_rate": ui_section["by_query_type"]
                .get("text", {})
                .get("hit_rate"),
                "ui_description_query_hit_rate": ui_section["by_query_type"]
                .get("description", {})
                .get("hit_rate"),
                "ui_mean_iou_element": ui_section["overall"]["mean_iou_element"],
                "ui_mean_iou_text": ui_section["overall"]["mean_iou_text"],
                "ui_num_screens": ui_section["num_screens"],
                "ui_num_queries": ui_section["num_queries"],
                "ui_synthetic_baseline_hit_rate": (
                    ui_section.get("synthetic_baseline") or {}
                ).get("iou_hit_rate"),
            }
        )
        llm_chooser = ui_section.get("llm_box_chooser", {})
        if llm_chooser.get("available"):
            summary.update(
                {
                    "ui_llm_box_chooser_hit_rate": llm_chooser["hit_rate"],
                    "ui_llm_box_chooser_label_match_rate": llm_chooser[
                        "label_match_rate"
                    ],
                    "ui_llm_box_chooser_mean_latency_s": llm_chooser[
                        "mean_latency_s"
                    ],
                    "ui_llm_box_chooser_num_queries": llm_chooser["num_queries"],
                }
            )
    if voice_section.get("available"):
        asr = voice_section.get("asr", {})
        llm = voice_section.get("llm", {})
        tts = voice_section.get("tts", {})
        rule = voice_section.get("rule_baseline", {})
        summary.update(
            {
                "voice_tts_backend": tts.get("backend"),
                "voice_num_clips": asr.get("n"),
                "voice_mean_wer": asr.get("mean_wer"),
                "voice_mean_rtf": asr.get("mean_rtf"),
                "voice_mean_asr_latency_s": asr.get("mean_asr_latency_s"),
                "voice_llm_model": llm.get("model"),
                "voice_llm_relevance_rate": llm.get("relevance_rate"),
                "voice_llm_mean_latency_s": llm.get("mean_llm_latency_s"),
                "voice_mean_response_start_s": llm.get("mean_response_start_s"),
                "voice_mean_turn_latency_s": llm.get("mean_turn_latency_s"),
                "voice_rule_relevance_rate": rule.get("relevance_rate"),
            }
        )
    verdict_parts: list[str] = []
    if ocr_section.get("available"):
        text_lines = ocr_section.get("text_lines", {})
        digits = ocr_section.get("digits", {})
        if text_lines.get("available"):
            overall = text_lines["overall"]
            by_pert = text_lines.get("by_perturbation", {})
            pert_text = ", ".join(
                f"{name} {by_pert[name]['exact_match_rate']:.1%}"
                for name in ("clean", "noise", "blur", "rotation")
                if name in by_pert
            )
            verdict_parts.append(
                f"Real OCR (RapidOCR): exact match "
                f"{overall['exact_match_rate']:.1%}, CER {overall['mean_cer']:.3f}, "
                f"WER {overall['mean_wer']:.3f} over {text_lines['num_images']} "
                f"real-font images ({pert_text})"
            )
        if digits.get("available"):
            verdict_parts.append(
                f"digit comparison MLP {digits['mlp']['accuracy']:.1%} vs "
                f"RapidOCR {digits['rapidocr']['accuracy']:.1%}"
            )
    elif ocr_section.get("skipped"):
        verdict_parts.append("OCR skipped")
    else:
        verdict_parts.append(f"OCR blocked ({ocr_section.get('error')})")
    if ui_section.get("available"):
        overall = ui_section["overall"]
        baseline = (ui_section.get("synthetic_baseline") or {}).get("iou_hit_rate")
        baseline_text = (
            f" vs {baseline:.1%} synthetic baseline"
            if isinstance(baseline, (int, float))
            else ""
        )
        llm_chooser = ui_section.get("llm_box_chooser", {})
        llm_text = (
            f"; qwen3 box chooser {llm_chooser['hit_rate']:.1%} hit"
            if llm_chooser.get("available")
            else ""
        )
        verdict_parts.append(
            f"Real UI grounding: {overall['hit_rate']:.1%} hit "
            f"(IoU>=0.5 or center-in-box), {overall['text_hit_rate']:.1%} text hit, "
            f"mean IoU {overall['mean_iou_element']:.3f} over "
            f"{ui_section['num_queries']} queries on {ui_section['num_screens']} "
            f"Playwright screenshots{baseline_text}{llm_text}"
        )
    elif ui_section.get("skipped"):
        verdict_parts.append("UI grounding skipped")
    else:
        verdict_parts.append(f"UI grounding blocked ({ui_section.get('error')})")
    if voice_section.get("available"):
        asr = voice_section.get("asr", {})
        llm = voice_section.get("llm", {})
        rule = voice_section.get("rule_baseline", {})
        asr_text = (
            f"SAPI {asr.get('n')} clips, Whisper {asr.get('model_size')} "
            f"WER {asr.get('mean_wer'):.3f}, RTF {asr.get('mean_rtf'):.2f}"
            if asr.get("mean_wer") is not None and asr.get("mean_rtf") is not None
            else f"SAPI {asr.get('n')} clips, Whisper metrics unavailable"
        )
        if llm.get("available"):
            llm_text = (
                f"; qwen3 relevance {llm['relevance_rate']:.1%} at "
                f"{llm['mean_llm_latency_s']:.2f}s mean LLM latency "
                f"(rule baseline {rule.get('relevance_rate', 0.0):.1%})"
            )
        else:
            llm_text = f"; LLM stage blocked ({llm.get('error')})"
        verdict_parts.append(f"Real voice: {asr_text}{llm_text}")
    elif voice_section.get("skipped"):
        verdict_parts.append("Voice skipped")
    else:
        verdict_parts.append(f"Voice blocked ({voice_section.get('error')})")
    verdict = "; ".join(verdict_parts) + "."
    caveats = [
        "OCR text lines use 12 synthetic phrases rendered with real Windows fonts (Arial, Calibri, Segoe UI, Georgia, Courier New, Times New Roman) at sizes 14, 22, and 32; perturbations are synthetic (Gaussian noise sigma=0.12, Gaussian blur radius 1.5, rotation +/-10 degrees), not natural scene text or handwriting.",
        "RapidOCR (PP-OCRv3 ONNX) runs on CPU; latency was measured on a shared machine under heavy CPU load from other agents, so latency numbers are noisy and should be read as upper bounds.",
        "RapidOCR's text detector does not detect isolated single digits, so the digit comparison uses recognition-only mode on padded digit crops; the Phase 10 MLP was trained on single-font synthetic 28x28 digits and is evaluated on real-font 28x28 crops.",
        "UI grounding uses local HTML pages rendered by system Chrome via Playwright, not real websites; DOM bounding boxes are ground truth. OCR boxes cover text only while DOM element boxes include padding/controls, so element-level IoU is structurally lower than text-level IoU; the primary hit criterion is IoU>=0.5 or center-in-box.",
        "UI description queries include paraphrases without shared vocabulary; the heuristic matcher uses token overlap/stemming and fails on paraphrases, while the qwen3:1.7b box chooser is evaluated on a subset of queries with temperature 0 and seed 42. The box-chooser prompt was changed from a 'Labels/Index' completion format (31.2% hit) to an explicit 'Options/Which option number' format (81.2% hit) after the first pass; the report records the final prompt.",
        "Ollama qwen3:1.7b cold model load took ~119s under shared CPU load and exceeded the initial 120s client timeout; the voice LLM stage was re-run over the saved ASR transcripts with a 300s timeout, so voice end-to-end latency combines the original ASR timings with the re-run LLM/TTS timings.",
        "Voice uses Windows SAPI synthetic voices (Microsoft Hazel en-GB, Microsoft Zira en-US), 12 sentences, and rates -2/0/+2; it is not human speech or accented speech. Whisper base runs on CPU int8 with greedy decoding (beam_size=1, cpu_threads=4) to bound memory/CPU under shared load; latency is affected by shared CPU load.",
        "The voice assistant stage uses qwen3:1.7b via Ollama with temperature 0 and seed 42; relevance is a keyword check, not human judgment, and responses may be generic.",
        "Sample sizes are small (144 OCR images, 360 digit crops, 12 UI screenshots / 216 queries, 12 voice clips, 12 LLM turns); results are a single deterministic-seed run without confidence intervals.",
    ]
    for name, section in (
        ("OCR", ocr_section),
        ("UI grounding", ui_section),
        ("Voice", voice_section),
    ):
        if section.get("blocked") and section.get("error"):
            caveats.append(f"{name} blocked: {section['error']}")
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "seed": int(seed),
            "skip_ocr": bool(skip_ocr),
            "skip_ui": bool(skip_ui),
            "skip_voice": bool(skip_voice),
            "skip_llm": bool(skip_llm),
            "whisper_model": str(whisper_model),
            "llm_model": str(llm_model),
            "ollama_url": str(ollama_url),
            "small_model": bool(small_model),
            "max_ocr_images": max_ocr_images,
            "max_llm_queries": int(max_llm_queries),
        },
        "ocr": ocr_section,
        "ui_grounding": ui_section,
        "voice": voice_section,
        "caveats": caveats,
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 11 real multimodal evaluation: real-font OCR, "
            "Playwright UI grounding, and SAPI/Whisper/qwen3 voice."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-ui", action="store_true")
    parser.add_argument("--skip-voice", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--small-model", action="store_true")
    parser.add_argument("--max-ocr-images", type=int, default=None)
    parser.add_argument("--max-llm-queries", type=int, default=16)
    parser.add_argument("--ocr-sizes", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--reuse-checkpoints", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    sizes = DEFAULT_SIZES
    if args.ocr_sizes:
        sizes = tuple(
            int(part.strip())
            for part in str(args.ocr_sizes).split(",")
            if part.strip()
        )
    try:
        results = run_multimodal_real_eval(
            results_path=args.results,
            seed=args.seed,
            skip_ocr=args.skip_ocr,
            skip_ui=args.skip_ui,
            skip_voice=args.skip_voice,
            skip_llm=args.skip_llm,
            whisper_model=args.whisper_model,
            llm_model=args.llm_model,
            ollama_url=args.ollama_url,
            small_model=args.small_model,
            max_ocr_images=args.max_ocr_images,
            max_llm_queries=args.max_llm_queries,
            sizes=sizes,
            checkpoint_dir=args.checkpoint_dir,
            reuse_checkpoints=args.reuse_checkpoints,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(results["verdict"])
    summary = results.get("summary", {})
    if "ocr_text_exact_match_rate" in summary:
        print(
            f"OCR text: exact {summary['ocr_text_exact_match_rate']:.1%}, "
            f"CER {summary['ocr_text_mean_cer']:.3f}, "
            f"WER {summary['ocr_text_mean_wer']:.3f}, "
            f"latency {summary['ocr_text_mean_latency_s']:.2f}s"
        )
    if "ui_hit_rate" in summary:
        print(
            f"UI grounding: hit {summary['ui_hit_rate']:.1%}, "
            f"text hit {summary['ui_text_hit_rate']:.1%}, "
            f"mean IoU {summary['ui_mean_iou_element']:.3f}"
        )
    if "voice_mean_wer" in summary:
        print(
            f"Voice: WER {summary['voice_mean_wer']:.3f}, "
            f"RTF {summary['voice_mean_rtf']:.2f}, "
            f"LLM relevance {summary.get('voice_llm_relevance_rate')}"
        )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
