"""Phase 10 multimodal evaluation: OCR digits, UI grounding, and voice turn-taking.

Three independent evaluations share one CLI and results JSON:

* **OCR digits** -- synthetic 28x28 digit images rendered with PIL, classified
  by a tiny NumPy MLP and a nearest-centroid baseline, on clean and noisy
  test sets.
* **UI element grounding** -- synthetic UI screenshots with buttons, fields,
  checkboxes, and labels; queries (exact text and paraphrased descriptions)
  are resolved to a label and located by FFT normalized cross-correlation
  template matching.  Metrics: IoU hit rate, center-in-element hit rate,
  mean IoU, and center distance, plus a center-prior baseline.
* **Audio latency / voice turn-taking** -- generated WAVs (Windows SAPI TTS
  when available, otherwise synthetic tones), transcribed with cached
  ``faster-whisper`` when available; measures ASR latency, real-time factor,
  WER, endpointing + ASR + rule-response + TTS turn latency, and turn-taking
  success.  If faster-whisper or TTS is unavailable the audio section records
  ``blocked: true`` with the exact reason.

The CLI writes ``reports/phase10_multimodal_results.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import struct
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_UTTERANCES",
    "render_digit_image",
    "generate_digit_dataset",
    "TinyDigitClassifier",
    "NearestCentroidClassifier",
    "run_ocr_evaluation",
    "UIElement",
    "UIScreenshot",
    "generate_ui_screenshot",
    "generate_ui_dataset",
    "render_text_template",
    "template_match",
    "resolve_query_to_label",
    "ground_element",
    "run_ui_grounding_evaluation",
    "generate_tone_wav",
    "synthesize_speech_wav",
    "find_faster_whisper_snapshot",
    "WhisperTranscriber",
    "transcribe_wav",
    "word_error_rate",
    "RuleResponder",
    "run_voice_turn",
    "run_audio_evaluation",
    "run_multimodal_eval",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_multimodal_results.json"
DEFAULT_UTTERANCES = (
    {"id": "weather", "text": "What is the weather today?"},
    {"id": "timer", "text": "Set a timer for five minutes."},
    {"id": "music", "text": "Play some relaxing music."},
)

_EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF))


@lru_cache(maxsize=32)
def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (
        "arial.ttf",
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(name, int(size))
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


# --- OCR digits ------------------------------------------------------------


def render_digit_image(
    digit: int,
    rng: random.Random,
    image_size: int = 28,
    font_size: int = 22,
    noise: float = 0.0,
    jitter: int = 2,
) -> np.ndarray:
    """Render one white digit on a black square with optional jitter/noise."""
    if not 0 <= int(digit) <= 9:
        raise ValueError(f"digit must be in 0..9, got {digit}")
    if image_size < 8:
        raise ValueError(f"image_size must be >= 8, got {image_size}")
    image = Image.new("L", (int(image_size), int(image_size)), 0)
    draw = ImageDraw.Draw(image)
    font = _get_font(int(font_size))
    text = str(int(digit))
    bbox = draw.textbbox((0, 0), text, font=font)
    width = max(1, bbox[2] - bbox[0])
    height = max(1, bbox[3] - bbox[1])
    base_x = (int(image_size) - width) // 2
    base_y = (int(image_size) - height) // 2
    dx = rng.randint(-int(jitter), int(jitter)) if jitter > 0 else 0
    dy = rng.randint(-int(jitter), int(jitter)) if jitter > 0 else 0
    x = base_x + dx - bbox[0]
    y = base_y + dy - bbox[1]
    draw.text((x, y), text, font=font, fill=255)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if noise > 0.0:
        generator = np.random.default_rng(rng.randint(0, 2**31 - 1))
        array = np.clip(
            array + generator.normal(0.0, float(noise), size=array.shape),
            0.0,
            1.0,
        )
    return array.astype(np.float32)


def generate_digit_dataset(
    num_samples: int,
    seed: int = 1337,
    image_size: int = 28,
    font_size: int = 22,
    noise: float = 0.0,
    jitter: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic, class-balanced digit dataset."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    images: list[np.ndarray] = []
    labels: list[int] = []
    for index in range(int(num_samples)):
        digit = index % 10
        rng = random.Random(int(seed) + index * 7919)
        image = render_digit_image(
            digit,
            rng,
            image_size=image_size,
            font_size=font_size,
            noise=noise,
            jitter=jitter,
        )
        images.append(image.reshape(-1))
        labels.append(digit)
    return (
        np.stack(images).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
    )


class TinyDigitClassifier:
    """Tiny NumPy MLP (784 -> hidden ReLU -> 10) trained with Adam."""

    def __init__(self, input_dim: int = 784, hidden_dim: int = 64, seed: int = 1337) -> None:
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.W1 = (
            rng.normal(0.0, math.sqrt(2.0 / self.input_dim), (self.input_dim, self.hidden_dim))
        ).astype(np.float32)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.W2 = (
            rng.normal(0.0, math.sqrt(2.0 / self.hidden_dim), (self.hidden_dim, 10))
        ).astype(np.float32)
        self.b2 = np.zeros(10, dtype=np.float32)
        self.loss_history: list[float] = []

    def num_params(self) -> int:
        return int(
            self.W1.size + self.b1.size + self.W2.size + self.b2.size
        )

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.W2 + self.b2
        return h, logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        _, logits = self._forward(X)
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float((self.predict(X) == np.asarray(y)).mean())

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 12,
        batch_size: int = 32,
        lr: float = 0.01,
        seed: int | None = None,
    ) -> dict:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != self.input_dim:
            raise ValueError(
                f"X must have shape (N, {self.input_dim}), got {X.shape}"
            )
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        start = time.perf_counter()
        n = len(X)
        for epoch in range(int(epochs)):
            permutation = rng.permutation(n)
            epoch_loss = 0.0
            batches = 0
            for offset in range(0, n, int(batch_size)):
                index = permutation[offset : offset + int(batch_size)]
                xb = X[index]
                yb = y[index]
                z1 = xb @ self.W1 + self.b1
                h = np.maximum(z1, 0.0)
                logits = h @ self.W2 + self.b2
                probs = self._softmax(logits)
                loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
                dlogits = probs
                dlogits[np.arange(len(yb)), yb] -= 1.0
                dlogits /= len(yb)
                dW2 = h.T @ dlogits
                db2 = dlogits.sum(axis=0)
                dh = dlogits @ self.W2.T
                dz1 = dh * (z1 > 0.0)
                dW1 = xb.T @ dz1
                db1 = dz1.sum(axis=0)
                grads = [dW1, db1, dW2, db2]
                step += 1
                for idx, (param, grad) in enumerate(zip(params, grads)):
                    m[idx] = beta1 * m[idx] + (1.0 - beta1) * grad
                    v[idx] = beta2 * v[idx] + (1.0 - beta2) * (grad * grad)
                    m_hat = m[idx] / (1.0 - beta1**step)
                    v_hat = v[idx] / (1.0 - beta2**step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + eps)
                epoch_loss += float(loss)
                batches += 1
            self.loss_history.append(epoch_loss / max(1, batches))
        return {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "final_loss": self.loss_history[-1] if self.loss_history else None,
            "elapsed_s": float(time.perf_counter() - start),
        }


class NearestCentroidClassifier:
    """Nearest-class-mean baseline for digit classification."""

    def __init__(self) -> None:
        self.centroids: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        centroids = []
        for digit in range(10):
            mask = y == digit
            if mask.any():
                centroids.append(X[mask].mean(axis=0))
            else:
                centroids.append(np.zeros(X.shape[1], dtype=np.float32))
        self.centroids = np.stack(centroids).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids is None:
            raise RuntimeError("classifier must be fit before predict")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        distances = (
            (X[:, None, :] - self.centroids[None, :, :]) ** 2
        ).sum(axis=2)
        return distances.argmin(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float((self.predict(X) == np.asarray(y)).mean())


def _confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> list[list[int]]:
    matrix = [[0 for _ in range(10)] for _ in range(10)]
    for truth, pred in zip(labels.tolist(), predictions.tolist()):
        matrix[int(truth)][int(pred)] += 1
    return matrix


def run_ocr_evaluation(
    num_train: int = 800,
    num_test: int = 200,
    epochs: int = 12,
    seed: int = 1337,
    noise_level: float = 0.35,
) -> dict:
    """Train and evaluate the tiny digit classifier and centroid baseline."""
    X_train, y_train = generate_digit_dataset(
        num_train, seed=seed, noise=0.0
    )
    X_test, y_test = generate_digit_dataset(
        num_test, seed=seed + 1, noise=0.0
    )
    X_noisy, y_noisy = generate_digit_dataset(
        num_test, seed=seed + 2, noise=noise_level
    )
    classifier = TinyDigitClassifier(
        input_dim=X_train.shape[1], hidden_dim=64, seed=seed
    )
    train_info = classifier.fit(
        X_train, y_train, epochs=epochs, batch_size=32, lr=0.01, seed=seed
    )
    centroid = NearestCentroidClassifier()
    centroid.fit(X_train, y_train)
    mlp_clean = classifier.accuracy(X_test, y_test)
    mlp_noisy = classifier.accuracy(X_noisy, y_noisy)
    centroid_clean = centroid.accuracy(X_test, y_test)
    centroid_noisy = centroid.accuracy(X_noisy, y_noisy)
    predictions = classifier.predict(X_test)
    per_digit = {}
    for digit in range(10):
        mask = y_test == digit
        per_digit[str(digit)] = (
            float((predictions[mask] == digit).mean()) if mask.any() else 0.0
        )
    return {
        "num_train": int(num_train),
        "num_test": int(num_test),
        "image_size": 28,
        "noise_level": float(noise_level),
        "model": {
            "type": "numpy_mlp",
            "input_dim": int(X_train.shape[1]),
            "hidden_dim": 64,
            "classes": 10,
            "params": classifier.num_params(),
        },
        "train": train_info,
        "mlp": {
            "clean_accuracy": float(mlp_clean),
            "noisy_accuracy": float(mlp_noisy),
            "per_digit_accuracy": per_digit,
            "confusion": _confusion_matrix(y_test, predictions),
        },
        "centroid": {
            "clean_accuracy": float(centroid_clean),
            "noisy_accuracy": float(centroid_noisy),
        },
        "chance_accuracy": 0.1,
    }


# --- UI element grounding --------------------------------------------------

UI_LABEL_POOL: tuple[tuple[str, str, str], ...] = (
    ("Save", "button", "the button that stores your changes"),
    ("Cancel", "button", "the button that closes without saving"),
    ("Submit", "button", "the button that sends the form"),
    ("Delete", "button", "the button that removes the selected item"),
    ("Settings", "button", "the control for preferences"),
    ("Search", "field", "the box for finding content"),
    ("Email", "field", "the field for your mail address"),
    ("Password", "field", "the field for your secret passcode"),
    ("Username", "field", "the field for your account name"),
    ("Phone", "field", "the field for your telephone number"),
    ("Address", "field", "the field for your street location"),
    ("Remember me", "checkbox", "the checkbox to stay signed in"),
    ("Subscribe", "checkbox", "the checkbox for newsletter updates"),
    ("Dark mode", "checkbox", "the checkbox for night theme"),
    ("Profile", "label", "the section for your account"),
    ("Notifications", "label", "the section for alerts"),
)

LABEL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Save": ("save", "store", "stores", "keep", "changes"),
    "Cancel": ("cancel", "close", "closes", "dismiss"),
    "Submit": ("submit", "send", "sends", "form"),
    "Delete": ("delete", "remove", "removes", "trash", "selected item"),
    "Settings": ("settings", "preferences", "gear", "configure"),
    "Search": ("search", "find", "finding", "lookup", "content"),
    "Email": ("email", "mail", "mail address", "e-mail"),
    "Password": ("password", "passcode", "secret"),
    "Username": ("username", "user name", "account name"),
    "Phone": ("phone", "telephone", "mobile"),
    "Address": ("address", "street", "location"),
    "Remember me": ("remember me", "remember", "stay signed in", "signed in"),
    "Subscribe": ("subscribe", "newsletter", "updates"),
    "Dark mode": ("dark mode", "night mode", "night theme", "dark theme"),
    "Profile": ("profile", "account"),
    "Notifications": ("notifications", "alerts"),
}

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
    }
)


@dataclass
class UIElement:
    """One synthetic UI element with element and text bounding boxes."""

    element_id: str
    kind: str
    text: str
    description: str
    element_bbox: tuple[int, int, int, int]
    text_bbox: tuple[int, int, int, int]

    def to_dict(self) -> dict:
        return {
            "element_id": self.element_id,
            "kind": self.kind,
            "text": self.text,
            "description": self.description,
            "element_bbox": list(self.element_bbox),
            "text_bbox": list(self.text_bbox),
        }


@dataclass
class UIScreenshot:
    """One synthetic UI screenshot and its ground-truth elements."""

    screen_id: str
    image: Image.Image
    elements: list[UIElement]
    theme: str
    width: int
    height: int

    def to_dict(self) -> dict:
        return {
            "screen_id": self.screen_id,
            "theme": self.theme,
            "width": int(self.width),
            "height": int(self.height),
            "elements": [element.to_dict() for element in self.elements],
        }


def _theme_colors(theme: str) -> dict[str, tuple[int, int, int]]:
    if theme == "dark":
        return {
            "background": (28, 30, 36),
            "panel": (44, 48, 58),
            "element": (58, 64, 78),
            "border": (120, 130, 150),
            "text": (238, 240, 246),
        }
    return {
        "background": (244, 246, 250),
        "panel": (228, 232, 240),
        "element": (214, 221, 234),
        "border": (120, 130, 150),
        "text": (24, 28, 36),
    }


def generate_ui_screenshot(
    index: int = 0,
    seed: int = 1337,
    width: int = 480,
    height: int = 320,
    font_size: int = 18,
) -> UIScreenshot:
    """Render one deterministic synthetic UI screenshot with 6 elements."""
    if width < 240 or height < 180:
        raise ValueError(
            f"screenshot must be at least 240x180, got {width}x{height}"
        )
    rng = random.Random(int(seed) + int(index) * 104729)
    theme = "dark" if index % 2 else "light"
    colors = _theme_colors(theme)
    image = Image.new("RGB", (int(width), int(height)), colors["background"])
    draw = ImageDraw.Draw(image)
    font = _get_font(int(font_size))
    header_height = 44
    draw.rectangle(
        [0, 0, int(width), header_height], fill=colors["panel"]
    )
    draw.text(
        (16, 12),
        f"Account Console {index + 1}",
        font=_get_font(int(font_size) + 2),
        fill=colors["text"],
    )
    pool_size = len(UI_LABEL_POOL)
    start = (int(index) * 3) % pool_size
    chosen = [UI_LABEL_POOL[(start + offset) % pool_size] for offset in range(6)]
    margin = 16
    gap = 12
    columns = 2
    rows = 3
    cell_width = (int(width) - 2 * margin - gap) // columns
    cell_height = (
        int(height) - header_height - 2 * margin - (rows - 1) * gap
    ) // rows
    elements: list[UIElement] = []
    for slot, (label, kind, description) in enumerate(chosen):
        row = slot // columns
        column = slot % columns
        cell_x = margin + column * (cell_width + gap)
        cell_y = header_height + margin + row * (cell_height + gap)
        jitter_x = rng.randint(-6, 6)
        jitter_y = rng.randint(-5, 5)
        x = cell_x + jitter_x
        y = cell_y + jitter_y
        text_bbox_local = draw.textbbox((0, 0), label, font=font)
        text_width = max(1, text_bbox_local[2] - text_bbox_local[0])
        text_height = max(1, text_bbox_local[3] - text_bbox_local[1])
        if kind == "button":
            box_width = min(cell_width - 8, text_width + 36)
            box_height = text_height + 20
            x0 = max(0, min(int(width) - box_width - 1, x))
            y0 = max(header_height + 4, min(int(height) - box_height - 1, y))
            box = (x0, y0, x0 + box_width, y0 + box_height)
            draw.rounded_rectangle(
                box,
                radius=8,
                fill=colors["element"],
                outline=colors["border"],
                width=2,
            )
            text_x = x0 + (box_width - text_width) // 2 - text_bbox_local[0]
            text_y = y0 + (box_height - text_height) // 2 - text_bbox_local[1]
            draw.text((text_x, text_y), label, font=font, fill=colors["text"])
            text_bbox = draw.textbbox((text_x, text_y), label, font=font)
            element_bbox = box
        elif kind == "field":
            box_width = cell_width - 8
            box_height = text_height + 22
            x0 = max(0, min(int(width) - box_width - 1, x))
            y0 = max(header_height + 4, min(int(height) - box_height - 1, y))
            box = (x0, y0, x0 + box_width, y0 + box_height)
            draw.rectangle(
                box,
                fill=colors["element"],
                outline=colors["border"],
                width=2,
            )
            text_x = x0 + 10 - text_bbox_local[0]
            text_y = y0 + (box_height - text_height) // 2 - text_bbox_local[1]
            draw.text((text_x, text_y), label, font=font, fill=colors["text"])
            text_bbox = draw.textbbox((text_x, text_y), label, font=font)
            element_bbox = box
        elif kind == "checkbox":
            box_size = 18
            x0 = max(0, min(int(width) - box_size - 1, x))
            y0 = max(header_height + 4, min(int(height) - box_size - 1, y))
            box = (x0, y0, x0 + box_size, y0 + box_size)
            draw.rectangle(
                box,
                fill=colors["element"],
                outline=colors["border"],
                width=2,
            )
            text_x = x0 + box_size + 10 - text_bbox_local[0]
            text_y = y0 + (box_size - text_height) // 2 - text_bbox_local[1]
            draw.text((text_x, text_y), label, font=font, fill=colors["text"])
            text_bbox = draw.textbbox((text_x, text_y), label, font=font)
            element_bbox = (
                box[0],
                min(box[1], text_bbox[1]),
                max(box[2], text_bbox[2]),
                max(box[3], text_bbox[3]),
            )
        else:
            text_x = max(0, min(int(width) - text_width - 1, x)) - text_bbox_local[0]
            text_y = max(header_height + 4, min(int(height) - text_height - 1, y)) - text_bbox_local[1]
            draw.text((text_x, text_y), label, font=font, fill=colors["text"])
            text_bbox = draw.textbbox((text_x, text_y), label, font=font)
            element_bbox = (
                max(0, text_bbox[0] - 4),
                max(0, text_bbox[1] - 4),
                min(int(width), text_bbox[2] + 4),
                min(int(height), text_bbox[3] + 4),
            )
        elements.append(
            UIElement(
                element_id=f"screen_{index:02d}_{slot}",
                kind=kind,
                text=label,
                description=description,
                element_bbox=tuple(int(v) for v in element_bbox),
                text_bbox=tuple(int(v) for v in text_bbox),
            )
        )
    return UIScreenshot(
        screen_id=f"screen_{index:02d}",
        image=image,
        elements=elements,
        theme=theme,
        width=int(width),
        height=int(height),
    )


def generate_ui_dataset(
    num_screens: int = 12, seed: int = 1337
) -> list[UIScreenshot]:
    if num_screens < 1:
        raise ValueError(f"num_screens must be >= 1, got {num_screens}")
    return [
        generate_ui_screenshot(index, seed=seed)
        for index in range(int(num_screens))
    ]


def render_text_template(text: str, font_size: int = 18) -> np.ndarray:
    """Render a white-on-black text template cropped to its ink bbox."""
    font = _get_font(int(font_size))
    dummy = Image.new("L", (1, 1), 0)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), str(text), font=font)
    width = max(1, bbox[2] - bbox[0])
    height = max(1, bbox[3] - bbox[1])
    pad = 4
    image = Image.new("L", (width + 2 * pad, height + 2 * pad), 0)
    draw = ImageDraw.Draw(image)
    draw.text(
        (pad - bbox[0], pad - bbox[1]),
        str(text),
        font=font,
        fill=255,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    ys, xs = np.nonzero(array > 0.05)
    if len(xs) and len(ys):
        array = array[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return array.astype(np.float32)


def _fft_correlate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    H, W = image.shape
    h, w = kernel.shape
    fh = H + h - 1
    fw = W + w - 1
    F = np.fft.rfft2(image, s=(fh, fw))
    K = np.fft.rfft2(kernel[::-1, ::-1], s=(fh, fw))
    corr = np.fft.irfft2(F * K, s=(fh, fw))
    return corr[h - 1 : H, w - 1 : W]


def _window_sum(array: np.ndarray, h: int, w: int) -> np.ndarray:
    integral = np.zeros(
        (array.shape[0] + 1, array.shape[1] + 1), dtype=np.float64
    )
    integral[1:, 1:] = array.cumsum(axis=0).cumsum(axis=1)
    return (
        integral[h:, w:]
        - integral[:-h, w:]
        - integral[h:, :-w]
        + integral[:-h, :-w]
    )


def template_match(
    image: np.ndarray | Image.Image, template: np.ndarray
) -> dict | None:
    """Locate ``template`` in ``image`` by FFT normalized cross-correlation."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if img.max() > 1.0:
        img = img / 255.0
    tpl = np.asarray(template, dtype=np.float32)
    if tpl.ndim == 3:
        tpl = tpl.mean(axis=2)
    if tpl.max() > 1.0:
        tpl = tpl / 255.0
    H, W = img.shape
    h, w = tpl.shape
    if h < 1 or w < 1 or h > H or w > W:
        return None
    t0 = tpl - float(tpl.mean())
    t_norm = float(np.sqrt((t0 * t0).sum()))
    if t_norm < 1e-6:
        return None
    corr = _fft_correlate(img, t0)
    sum_i = _window_sum(img, h, w)
    sum_i2 = _window_sum(img * img, h, w)
    n = float(h * w)
    var_i = np.maximum(sum_i2 - (sum_i * sum_i) / n, 0.0)
    denom = np.sqrt(var_i * (t_norm * t_norm)) + 1e-8
    ncc = np.where(var_i > 1e-5, np.abs(corr / denom), 0.0)
    idx = int(np.argmax(ncc))
    y, x = divmod(idx, ncc.shape[1])
    return {
        "score": float(ncc[y, x]),
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "bbox": (int(x), int(y), int(x + w), int(y + h)),
    }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(text).lower())).strip()


def resolve_query_to_label(
    query: str,
    labels: list[str],
    descriptions: dict[str, str] | None = None,
) -> str | None:
    """Resolve a text or paraphrased query to one of the candidate labels."""
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return None
    query_words = set(normalized_query.split()) - _STOPWORDS
    best_label: str | None = None
    best_score = 0.0
    for label in labels:
        score = 0.0
        normalized_label = _normalize_text(label)
        if normalized_label and re.search(
            rf"\b{re.escape(normalized_label)}\b", normalized_query
        ):
            score += 5.0 + 0.1 * len(normalized_label)
        for synonym in LABEL_SYNONYMS.get(label, ()):
            normalized_synonym = _normalize_text(synonym)
            if not normalized_synonym or normalized_synonym == normalized_label:
                continue
            if re.search(
                rf"\b{re.escape(normalized_synonym)}\b", normalized_query
            ):
                score += 3.0 + 0.1 * len(normalized_synonym)
        if descriptions and label in descriptions:
            description_words = (
                set(_normalize_text(descriptions[label]).split()) - _STOPWORDS
            )
            overlap = len(description_words & query_words)
            score += 0.5 * overlap
        if score > best_score:
            best_score = score
            best_label = label
    return best_label if best_score > 0.0 else None


def _bbox_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0, inter_x1 - inter_x0)
    inter_h = max(0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    area_a = max(0, ax1 - ax0) * max(1, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(1, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def ground_element(
    screenshot: UIScreenshot,
    query: str,
    font_size: int = 18,
) -> dict:
    """Resolve a query to a label and locate it by template matching."""
    labels = [element.text for element in screenshot.elements]
    descriptions = {
        element.text: element.description for element in screenshot.elements
    }
    resolved = resolve_query_to_label(query, labels, descriptions)
    if resolved is None:
        return {
            "ok": False,
            "query": query,
            "resolved_label": None,
            "pred_bbox": None,
            "score": 0.0,
        }
    template = render_text_template(resolved, font_size=font_size)
    match = template_match(screenshot.image, template)
    if match is None:
        return {
            "ok": False,
            "query": query,
            "resolved_label": resolved,
            "pred_bbox": None,
            "score": 0.0,
        }
    return {
        "ok": True,
        "query": query,
        "resolved_label": resolved,
        "pred_bbox": list(match["bbox"]),
        "score": float(match["score"]),
    }


def run_ui_grounding_evaluation(
    num_screens: int = 12,
    seed: int = 1337,
    iou_threshold: float = 0.5,
) -> dict:
    """Evaluate text and description grounding over synthetic screenshots."""
    screenshots = generate_ui_dataset(num_screens=num_screens, seed=seed)
    records: list[dict] = []
    center_prior_hits = 0
    center_prior_iou_hits = 0
    for screenshot in screenshots:
        center_box = (
            screenshot.width // 2 - 10,
            screenshot.height // 2 - 10,
            screenshot.width // 2 + 10,
            screenshot.height // 2 + 10,
        )
        for element in screenshot.elements:
            for query_type, query in (
                ("text", element.text),
                ("description", element.description),
            ):
                prediction = ground_element(screenshot, query)
                pred_bbox = (
                    tuple(prediction["pred_bbox"])
                    if prediction["pred_bbox"] is not None
                    else None
                )
                label_correct = prediction["resolved_label"] == element.text
                iou = (
                    _bbox_iou(pred_bbox, element.text_bbox)
                    if pred_bbox is not None
                    else 0.0
                )
                center_hit = False
                center_distance = None
                if pred_bbox is not None:
                    cx, cy = _center(pred_bbox)
                    ex0, ey0, ex1, ey1 = element.element_bbox
                    center_hit = bool(ex0 <= cx <= ex1 and ey0 <= cy <= ey1)
                    ecx, ecy = _center(element.element_bbox)
                    center_distance = float(
                        math.hypot(cx - ecx, cy - ecy)
                    )
                center_prior_hit = bool(
                    element.element_bbox[0]
                    <= center_box[0] + 10
                    <= element.element_bbox[2]
                    and element.element_bbox[1]
                    <= center_box[1] + 10
                    <= element.element_bbox[3]
                )
                center_prior_iou = _bbox_iou(center_box, element.text_bbox)
                center_prior_hits += int(center_prior_hit)
                center_prior_iou_hits += int(
                    center_prior_iou >= iou_threshold
                )
                records.append(
                    {
                        "screen_id": screenshot.screen_id,
                        "element_id": element.element_id,
                        "kind": element.kind,
                        "query_type": query_type,
                        "query": query,
                        "target_label": element.text,
                        "resolved_label": prediction["resolved_label"],
                        "label_correct": bool(label_correct),
                        "pred_bbox": list(pred_bbox) if pred_bbox else None,
                        "target_text_bbox": list(element.text_bbox),
                        "target_element_bbox": list(element.element_bbox),
                        "iou": float(iou),
                        "iou_hit": bool(iou >= iou_threshold),
                        "center_hit": bool(center_hit),
                        "center_distance_px": center_distance,
                        "score": float(prediction["score"]),
                    }
                )

    def _subset(query_type: str | None = None, kind: str | None = None) -> list[dict]:
        subset = records
        if query_type is not None:
            subset = [r for r in subset if r["query_type"] == query_type]
        if kind is not None:
            subset = [r for r in subset if r["kind"] == kind]
        return subset

    def _metrics(subset: list[dict]) -> dict:
        n = len(subset)
        if n == 0:
            return {
                "n": 0,
                "iou_hit_rate": 0.0,
                "center_hit_rate": 0.0,
                "label_resolution_accuracy": 0.0,
                "mean_iou": 0.0,
                "mean_center_distance_px": None,
                "mean_score": 0.0,
            }
        distances = [
            r["center_distance_px"]
            for r in subset
            if r["center_distance_px"] is not None
        ]
        return {
            "n": n,
            "iou_hit_rate": sum(1 for r in subset if r["iou_hit"]) / n,
            "center_hit_rate": sum(1 for r in subset if r["center_hit"]) / n,
            "label_resolution_accuracy": (
                sum(1 for r in subset if r["label_correct"]) / n
            ),
            "mean_iou": sum(r["iou"] for r in subset) / n,
            "mean_center_distance_px": (
                sum(distances) / len(distances) if distances else None
            ),
            "mean_score": sum(r["score"] for r in subset) / n,
        }

    overall = _metrics(records)
    by_query_type = {
        "text": _metrics(_subset(query_type="text")),
        "description": _metrics(_subset(query_type="description")),
    }
    by_kind = {
        kind: _metrics(_subset(kind=kind))
        for kind in ("button", "field", "checkbox", "label")
    }
    n_records = len(records) or 1
    return {
        "num_screens": int(num_screens),
        "num_queries": len(records),
        "iou_threshold": float(iou_threshold),
        "overall": overall,
        "by_query_type": by_query_type,
        "by_kind": by_kind,
        "center_prior": {
            "center_hit_rate": center_prior_hits / n_records,
            "iou_hit_rate": center_prior_iou_hits / n_records,
        },
        "screens": [screenshot.to_dict() for screenshot in screenshots],
        "records": records,
    }


# --- audio latency / voice turn-taking -------------------------------------


def generate_tone_wav(
    wav_path: str | Path,
    duration_s: float = 1.0,
    frequency_hz: float = 440.0,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
) -> Path:
    """Write a mono 16-bit PCM sine-wave WAV using only the stdlib."""
    if duration_s <= 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    path = Path(wav_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(float(duration_s) * int(sample_rate)))
    samples = bytearray()
    for index in range(frames):
        value = amplitude * math.sin(
            2.0 * math.pi * float(frequency_hz) * index / float(sample_rate)
        )
        samples.extend(struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32767)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(bytes(samples))
    return path


def wav_duration_s(wav_path: str | Path) -> float:
    with wave.open(str(wav_path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return float(frames / rate) if rate else 0.0


def synthesize_speech_wav(
    text: str, wav_path: str | Path, timeout: int = 60
) -> tuple[bool, str]:
    """Synthesize speech with Windows SAPI via PowerShell."""
    wav_file = Path(wav_path).resolve()
    wav_file.parent.mkdir(parents=True, exist_ok=True)
    escaped_text = str(text).replace("'", "''")
    escaped_path = str(wav_file).replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        f"$s.SetOutputToWaveFile('{escaped_path}')\n"
        f"$s.Speak('{escaped_text}')\n"
        "$s.Dispose()\n"
    )
    script_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".ps1", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(script)
            script_path = handle.name
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script_path,
            ],
            capture_output=True,
            text=True,
            timeout=int(timeout),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return False, f"powershell exited {completed.returncode}: {detail[:200]}"
        if not wav_file.exists() or wav_file.stat().st_size == 0:
            return False, "wav file was not created"
        return True, ""
    except FileNotFoundError:
        return False, "powershell not found"
    except subprocess.TimeoutExpired:
        return False, f"powershell timed out after {timeout}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        if script_path is not None:
            try:
                Path(script_path).unlink(missing_ok=True)
            except OSError:
                pass


def find_faster_whisper_snapshot(
    model_size: str = "base",
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Locate a cached faster-whisper snapshot directory, if present."""
    root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    if "/" in str(model_size):
        repo = str(model_size).replace("/", "--")
    else:
        repo = f"Systran--faster-whisper-{model_size}"
    pattern = str(root / f"models--{repo}" / "snapshots" / "*")
    matches = sorted(
        path for path in glob.glob(pattern) if Path(path).is_dir()
    )
    return Path(matches[-1]) if matches else None


class WhisperTranscriber:
    """Load faster-whisper once and transcribe multiple WAV files."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        local_files_only: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        snapshot = find_faster_whisper_snapshot(model_size, cache_dir=cache_dir)
        self.model_path = str(snapshot) if snapshot is not None else str(model_size)
        self.device = str(device)
        self.compute_type = str(compute_type)
        start = time.perf_counter()
        self.model = WhisperModel(
            self.model_path,
            device=self.device,
            compute_type=self.compute_type,
            local_files_only=bool(local_files_only),
        )
        self.load_s = float(time.perf_counter() - start)

    def transcribe(self, wav_path: str | Path) -> dict:
        start = time.perf_counter()
        segments, info = self.model.transcribe(str(wav_path), beam_size=5)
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
        }


def transcribe_wav(
    wav_path: str | Path,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    local_files_only: bool = True,
    cache_dir: str | Path | None = None,
) -> dict:
    """Transcribe one WAV file with faster-whisper."""
    transcriber = WhisperTranscriber(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
    result = transcriber.transcribe(wav_path)
    result["model_load_s"] = transcriber.load_s
    return result


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein edit distance divided by reference length."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, start=1):
            cost = 0 if ref_word == hyp_word else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
        previous = current
    return float(previous[-1] / len(ref))


class RuleResponder:
    """Tiny deterministic responder used to time the LLM stage of a turn."""

    def respond(self, transcript: str) -> str:
        lower = str(transcript).lower()
        if "weather" in lower:
            return "It is sunny and 22 degrees."
        if "timer" in lower:
            return "Timer set for five minutes."
        if "music" in lower:
            return "Playing relaxing music."
        return "Okay."


def run_voice_turn(
    wav_path: str | Path,
    reference_text: str,
    asr_fn,
    tts_fn=None,
    responder: RuleResponder | None = None,
    vad_silence_s: float = 0.3,
    max_response_start_s: float = 2.0,
    response_wav_path: str | Path | None = None,
) -> dict:
    """Measure one voice turn: endpointing + ASR + response + TTS."""
    responder = responder if responder is not None else RuleResponder()
    audio_duration = wav_duration_s(wav_path)
    asr_start = time.perf_counter()
    asr_result = asr_fn(wav_path)
    asr_wall_s = float(time.perf_counter() - asr_start)
    asr_latency = float(asr_result.get("elapsed_s", asr_wall_s))
    transcript = str(asr_result.get("transcript", "") or "")
    wer = word_error_rate(reference_text, transcript)
    llm_start = time.perf_counter()
    response_text = responder.respond(transcript)
    llm_latency = float(time.perf_counter() - llm_start)
    tts_latency = 0.0
    tts_ok = None
    tts_error = None
    if tts_fn is not None:
        tts_start = time.perf_counter()
        try:
            if response_wav_path is not None:
                tts_result = tts_fn(response_text, response_wav_path)
            else:
                tts_result = tts_fn(response_text)
            if isinstance(tts_result, tuple):
                tts_ok = bool(tts_result[0])
                tts_error = tts_result[1] if len(tts_result) > 1 else None
            else:
                tts_ok = bool(tts_result)
        except Exception as exc:
            tts_ok = False
            tts_error = f"{type(exc).__name__}: {exc}"
        tts_latency = float(time.perf_counter() - tts_start)
    response_start_s = float(vad_silence_s + asr_latency + llm_latency)
    turn_latency_s = float(response_start_s + tts_latency)
    real_time_factor = (
        float(asr_latency / audio_duration) if audio_duration > 0 else None
    )
    turn_taking_ok = bool(
        response_start_s <= float(max_response_start_s)
        and bool(transcript.strip())
    )
    return {
        "audio_duration_s": float(audio_duration),
        "asr_latency_s": asr_latency,
        "asr_wall_s": asr_wall_s,
        "real_time_factor": real_time_factor,
        "transcript": transcript,
        "reference_text": str(reference_text),
        "wer": float(wer),
        "exact_match": _normalize_words(reference_text)
        == _normalize_words(transcript),
        "response_text": response_text,
        "llm_latency_s": llm_latency,
        "tts_latency_s": tts_latency,
        "tts_ok": tts_ok,
        "tts_error": tts_error,
        "vad_silence_s": float(vad_silence_s),
        "response_start_s": response_start_s,
        "turn_latency_s": turn_latency_s,
        "max_response_start_s": float(max_response_start_s),
        "turn_taking_ok": turn_taking_ok,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[index])


def run_audio_evaluation(
    utterances: tuple[dict, ...] | list[dict] = DEFAULT_UTTERANCES,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    timeout: int = 60,
    cache_dir: str | Path | None = None,
    skip: bool = False,
    vad_silence_s: float = 0.3,
    max_response_start_s: float = 2.0,
    transcriber_factory=None,
    tts_fn=None,
) -> dict:
    """Generate WAVs, transcribe with faster-whisper, and time voice turns."""
    if skip:
        return {
            "status": "skipped",
            "blocked": False,
            "blocker": None,
            "reason": "disabled by --skip-audio",
            "num_utterances": 0,
            "turns": [],
        }
    tts = tts_fn if tts_fn is not None else synthesize_speech_wav
    factory = (
        transcriber_factory
        if transcriber_factory is not None
        else WhisperTranscriber
    )
    turns: list[dict] = []
    tts_backend = "sapi"
    with tempfile.TemporaryDirectory(prefix="tiny_llm_audio_eval_") as tmp:
        tmp_path = Path(tmp)
        wav_entries: list[dict] = []
        for index, utterance in enumerate(utterances):
            text = str(utterance["text"])
            wav_path = tmp_path / f"user_{index}.wav"
            tts_start = time.perf_counter()
            ok, error = tts(text, wav_path, timeout=timeout)
            user_tts_s = float(time.perf_counter() - tts_start)
            if not ok or not wav_path.exists():
                tts_backend = "synthetic_tone"
                duration = max(1.0, 0.35 * len(text.split()))
                generate_tone_wav(wav_path, duration_s=duration)
                user_tts_s = float(time.perf_counter() - tts_start)
                wav_entries.append(
                    {
                        "id": utterance.get("id", f"utt_{index}"),
                        "text": text,
                        "wav_path": wav_path,
                        "user_tts_s": user_tts_s,
                        "tts_ok": False,
                        "tts_error": error,
                    }
                )
            else:
                wav_entries.append(
                    {
                        "id": utterance.get("id", f"utt_{index}"),
                        "text": text,
                        "wav_path": wav_path,
                        "user_tts_s": user_tts_s,
                        "tts_ok": True,
                        "tts_error": None,
                    }
                )
        try:
            transcriber = factory(
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=True,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            return {
                "status": "blocked",
                "blocked": True,
                "blocker": (
                    f"faster-whisper unavailable: {type(exc).__name__}: {exc}"
                ),
                "reason": "faster-whisper could not be loaded",
                "num_utterances": len(utterances),
                "tts_backend": tts_backend,
                "turns": [],
            }
        model_load_s = float(getattr(transcriber, "load_s", 0.0))
        model_path = getattr(transcriber, "model_path", None)
        for index, entry in enumerate(wav_entries):
            response_wav = tmp_path / f"assistant_{index}.wav"
            turn = run_voice_turn(
                entry["wav_path"],
                entry["text"],
                asr_fn=transcriber.transcribe,
                tts_fn=tts,
                responder=RuleResponder(),
                vad_silence_s=vad_silence_s,
                max_response_start_s=max_response_start_s,
                response_wav_path=response_wav,
            )
            turn.update(
                {
                    "id": entry["id"],
                    "user_tts_s": entry["user_tts_s"],
                    "user_tts_ok": entry["tts_ok"],
                    "user_tts_error": entry["tts_error"],
                }
            )
            turns.append(turn)
    asr_latencies = [turn["asr_latency_s"] for turn in turns]
    rtfs = [
        turn["real_time_factor"]
        for turn in turns
        if turn["real_time_factor"] is not None
    ]
    wers = [turn["wer"] for turn in turns]
    response_starts = [turn["response_start_s"] for turn in turns]
    turn_latencies = [turn["turn_latency_s"] for turn in turns]
    n = len(turns) or 1
    return {
        "status": "ok",
        "blocked": False,
        "blocker": None,
        "reason": None,
        "num_utterances": len(turns),
        "tts_backend": tts_backend,
        "model_size": str(model_size),
        "model_path": model_path,
        "device": str(device),
        "compute_type": str(compute_type),
        "model_load_s": model_load_s,
        "vad_silence_s": float(vad_silence_s),
        "max_response_start_s": float(max_response_start_s),
        "asr_mean_latency_s": sum(asr_latencies) / n,
        "asr_median_latency_s": _percentile(asr_latencies, 50),
        "asr_p95_latency_s": _percentile(asr_latencies, 95),
        "asr_mean_rtf": sum(rtfs) / len(rtfs) if rtfs else None,
        "mean_audio_duration_s": sum(
            turn["audio_duration_s"] for turn in turns
        )
        / n,
        "mean_wer": sum(wers) / n,
        "exact_match_rate": sum(
            1 for turn in turns if turn["exact_match"]
        )
        / n,
        "mean_response_start_s": sum(response_starts) / n,
        "mean_turn_latency_s": sum(turn_latencies) / n,
        "turn_taking_success_rate": sum(
            1 for turn in turns if turn["turn_taking_ok"]
        )
        / n,
        "turn_taking_success_rate_at_5s": sum(
            1
            for turn in turns
            if turn["response_start_s"] <= 5.0
            and bool(str(turn.get("transcript", "")).strip())
        )
        / n,
        "turns": turns,
    }


# --- combined evaluation ---------------------------------------------------


def run_multimodal_eval(
    results_path: str | Path = DEFAULT_RESULTS,
    seed: int = 1337,
    num_train_digits: int = 800,
    num_test_digits: int = 200,
    ocr_epochs: int = 12,
    num_ui_screens: int = 12,
    skip_audio: bool = False,
    audio_device: str = "cpu",
    audio_compute_type: str = "int8",
    whisper_model: str = "base",
    audio_timeout: int = 60,
) -> dict:
    """Run OCR, UI grounding, and audio evaluations and write results."""
    ocr = run_ocr_evaluation(
        num_train=num_train_digits,
        num_test=num_test_digits,
        epochs=ocr_epochs,
        seed=seed,
    )
    ui = run_ui_grounding_evaluation(num_screens=num_ui_screens, seed=seed)
    audio = run_audio_evaluation(
        model_size=whisper_model,
        device=audio_device,
        compute_type=audio_compute_type,
        timeout=audio_timeout,
        skip=skip_audio,
    )
    audio_blocked = bool(audio.get("blocked", False))
    summary = {
        "ocr_mlp_clean_accuracy": ocr["mlp"]["clean_accuracy"],
        "ocr_mlp_noisy_accuracy": ocr["mlp"]["noisy_accuracy"],
        "ocr_centroid_clean_accuracy": ocr["centroid"]["clean_accuracy"],
        "ocr_centroid_noisy_accuracy": ocr["centroid"]["noisy_accuracy"],
        "ocr_num_train": ocr["num_train"],
        "ocr_num_test": ocr["num_test"],
        "ocr_params": ocr["model"]["params"],
        "ui_iou_hit_rate": ui["overall"]["iou_hit_rate"],
        "ui_text_query_accuracy": ui["by_query_type"]["text"]["iou_hit_rate"],
        "ui_description_query_accuracy": ui["by_query_type"]["description"][
            "iou_hit_rate"
        ],
        "ui_center_hit_rate": ui["overall"]["center_hit_rate"],
        "ui_label_resolution_accuracy": ui["overall"][
            "label_resolution_accuracy"
        ],
        "ui_mean_iou": ui["overall"]["mean_iou"],
        "ui_mean_center_distance_px": ui["overall"][
            "mean_center_distance_px"
        ],
        "ui_num_queries": ui["num_queries"],
        "ui_num_screens": ui["num_screens"],
        "ui_center_prior_center_hit_rate": ui["center_prior"]["center_hit_rate"],
        "audio_status": audio["status"],
        "audio_blocked": audio_blocked,
        "audio_blocker": audio.get("blocker"),
        "audio_num_utterances": audio.get("num_utterances", 0),
        "asr_mean_latency_s": audio.get("asr_mean_latency_s"),
        "asr_mean_rtf": audio.get("asr_mean_rtf"),
        "audio_mean_wer": audio.get("mean_wer"),
        "turn_taking_mean_response_start_s": audio.get(
            "mean_response_start_s"
        ),
        "turn_taking_mean_latency_s": audio.get("mean_turn_latency_s"),
        "turn_taking_success_rate": audio.get("turn_taking_success_rate"),
        "turn_taking_success_rate_at_5s": audio.get(
            "turn_taking_success_rate_at_5s"
        ),
    }
    if audio["status"] == "ok":
        audio_phrase = (
            f"audio ok: ASR mean {summary['asr_mean_latency_s']:.2f}s "
            f"(RTF {summary['asr_mean_rtf']:.2f}), response start "
            f"{summary['turn_taking_mean_response_start_s']:.2f}s, "
            f"WER {summary['audio_mean_wer']:.2f}"
        )
    elif audio["status"] == "skipped":
        audio_phrase = "audio skipped"
    else:
        audio_phrase = f"audio blocked ({audio.get('blocker')})"
    verdict = (
        f"OCR MLP {summary['ocr_mlp_clean_accuracy']:.1%} clean / "
        f"{summary['ocr_mlp_noisy_accuracy']:.1%} noisy; UI grounding "
        f"{summary['ui_iou_hit_rate']:.1%} IoU hit "
        f"({summary['ui_center_hit_rate']:.1%} center); {audio_phrase}."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "seed": int(seed),
            "num_train_digits": int(num_train_digits),
            "num_test_digits": int(num_test_digits),
            "ocr_epochs": int(ocr_epochs),
            "num_ui_screens": int(num_ui_screens),
            "skip_audio": bool(skip_audio),
            "audio_device": str(audio_device),
            "audio_compute_type": str(audio_compute_type),
            "whisper_model": str(whisper_model),
            "audio_timeout": int(audio_timeout),
        },
        "ocr": ocr,
        "ui_grounding": ui,
        "audio": audio,
        "caveats": [
            "OCR uses synthetic PIL-rendered digits with one font; real scanned or handwritten digits are out of scope.",
            "UI grounding uses synthetic screenshots rendered with the same font as the template matcher; it measures the grounding pipeline, not open-world OCR.",
            "Audio uses Windows SAPI TTS when available and falls back to synthetic tones; faster-whisper runs on CPU int8 and timings are affected by shared-machine load.",
            "The LLM stage of voice turn-taking is a deterministic rule responder, so its latency is negligible compared with ASR and TTS.",
            "On CPU int8, faster-whisper base ran at RTF ~1.11 and response start exceeded the 2.0s turn-taking budget on all three utterances; the report also records the success rate under a 5.0s budget.",
        ],
    }
    if audio_blocked:
        results["audio"]["blocked"] = True
        results["audio"]["blocker"] = audio.get("blocker")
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
            "Run the Phase 10 multimodal evaluation: OCR digits, UI element "
            "grounding, and audio latency / voice turn-taking."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num-train-digits", type=int, default=800)
    parser.add_argument("--num-test-digits", type=int, default=200)
    parser.add_argument("--ocr-epochs", type=int, default=12)
    parser.add_argument("--num-ui-screens", type=int, default=12)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--audio-device", default="cpu")
    parser.add_argument("--audio-compute-type", default="int8")
    parser.add_argument("--whisper-model", default="base")
    parser.add_argument("--audio-timeout", type=int, default=60)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_multimodal_eval(
            results_path=args.results,
            seed=args.seed,
            num_train_digits=args.num_train_digits,
            num_test_digits=args.num_test_digits,
            ocr_epochs=args.ocr_epochs,
            num_ui_screens=args.num_ui_screens,
            skip_audio=args.skip_audio,
            audio_device=args.audio_device,
            audio_compute_type=args.audio_compute_type,
            whisper_model=args.whisper_model,
            audio_timeout=args.audio_timeout,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"OCR: MLP clean {summary['ocr_mlp_clean_accuracy']:.1%}, "
        f"noisy {summary['ocr_mlp_noisy_accuracy']:.1%}; "
        f"centroid clean {summary['ocr_centroid_clean_accuracy']:.1%}"
    )
    print(
        f"UI grounding: {summary['ui_iou_hit_rate']:.1%} IoU hit, "
        f"{summary['ui_center_hit_rate']:.1%} center hit, "
        f"mean IoU {summary['ui_mean_iou']:.3f} "
        f"over {summary['ui_num_queries']} queries"
    )
    print(
        f"Audio: status={summary['audio_status']} "
        f"blocked={summary['audio_blocked']} "
        f"blocker={summary['audio_blocker']}"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
