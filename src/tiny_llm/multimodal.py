"""Phase 9: toy vision-language model on synthetic shapes and colors.

Generates synthetic 32x32 images with PIL containing one shape (circle,
square, triangle) in one color (red, blue, green) at a random position and
size, with questions "What shape is this?" and "What color is this?". A tiny
vision transformer patchifies the image into 4x4 patches, projects each patch
linearly, adds a learned question embedding to every patch token, runs a small
transformer encoder, mean-pools the patch outputs, and classifies the answer
(3 shape or 3 color classes).

Also includes an optional speech demo: Windows SAPI TTS via PowerShell writes
a WAV file and faster-whisper (cached ``Systran/faster-whisper-base``)
transcribes it, with honest skip reporting when either is unavailable.

The CLI writes ``reports/phase9_multimodal_results.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .utils import resolve_device, set_seed

__all__ = [
    "DEFAULT_RESULTS",
    "SHAPES",
    "COLOR_NAMES",
    "COLORS",
    "QUESTIONS",
    "SyntheticImage",
    "QAExample",
    "generate_image",
    "generate_dataset",
    "build_qa_examples",
    "patchify",
    "PatchEmbedding",
    "EncoderBlock",
    "TinyVLM",
    "train_vlm",
    "evaluate_vlm",
    "word_error_rate",
    "synthesize_speech_wav",
    "find_faster_whisper_snapshot",
    "transcribe_wav",
    "run_speech_demo",
    "run_multimodal_experiment",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase9_multimodal_results.json"
SHAPES = ("circle", "square", "triangle")
COLOR_NAMES = ("red", "blue", "green")
COLORS = {
    "red": (220, 40, 40),
    "blue": (40, 80, 220),
    "green": (40, 180, 70),
}
QUESTION_TYPES = ("shape", "color")
QUESTIONS = {
    "shape": "What shape is this?",
    "color": "What color is this?",
}
DEFAULT_SPEECH_TEXT = "The red circle is next to the blue square."


@dataclass
class SyntheticImage:
    """One generated image with its ground-truth shape and color."""

    image: Image.Image
    shape: str
    color: str

    def to_tensor(self) -> torch.Tensor:
        array = np.asarray(self.image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()


@dataclass
class QAExample:
    """One question/answer pair over a synthetic image."""

    image: torch.Tensor
    question_type: str
    question: str
    answer: str
    label: int


def generate_image(
    shape: str,
    color: str,
    rng: random.Random,
    image_size: int = 32,
) -> Image.Image:
    """Draw one shape in one color at a random position and size."""
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")
    if color not in COLORS:
        raise ValueError(f"unknown color {color!r}; expected one of {COLOR_NAMES}")
    if image_size < 8:
        raise ValueError(f"image_size must be >= 8, got {image_size}")
    background = tuple(rng.randint(235, 255) for _ in range(3))
    image = Image.new("RGB", (image_size, image_size), background)
    draw = ImageDraw.Draw(image)
    base = COLORS[color]
    fill = tuple(
        max(0, min(255, channel + rng.randint(-15, 15))) for channel in base
    )
    margin = max(2, image_size // 8)
    min_half = max(2, image_size // 5)
    max_half = max(min_half, image_size // 3)
    half = rng.randint(min_half, max_half)
    low = margin + half
    high = image_size - margin - half
    if high < low:
        low = high = image_size // 2
    cx = rng.randint(low, high)
    cy = rng.randint(low, high)
    if shape == "circle":
        draw.ellipse(
            [cx - half, cy - half, cx + half, cy + half], fill=fill
        )
    elif shape == "square":
        draw.rectangle(
            [cx - half, cy - half, cx + half, cy + half], fill=fill
        )
    else:
        draw.polygon(
            [(cx, cy - half), (cx - half, cy + half), (cx + half, cy + half)],
            fill=fill,
        )
    return image


def generate_dataset(
    num_images: int,
    seed: int = 1337,
    image_size: int = 32,
) -> list[SyntheticImage]:
    """Generate a deterministic, class-balanced synthetic image dataset."""
    if num_images < 1:
        raise ValueError(f"num_images must be >= 1, got {num_images}")
    combos = [
        (shape, color) for shape in SHAPES for color in COLOR_NAMES
    ]
    rng = random.Random(int(seed))
    images: list[SyntheticImage] = []
    for index in range(int(num_images)):
        shape, color = combos[index % len(combos)]
        images.append(
            SyntheticImage(
                image=generate_image(shape, color, rng, image_size=image_size),
                shape=shape,
                color=color,
            )
        )
    return images


def build_qa_examples(
    images: list[SyntheticImage],
    question_types: tuple[str, ...] = QUESTION_TYPES,
) -> list[QAExample]:
    """Create shape and color QA examples for each image."""
    examples: list[QAExample] = []
    for item in images:
        tensor = item.to_tensor()
        for question_type in question_types:
            if question_type == "shape":
                answer = item.shape
                label = SHAPES.index(answer)
            elif question_type == "color":
                answer = item.color
                label = COLOR_NAMES.index(answer)
            else:
                raise ValueError(f"unknown question type: {question_type}")
            examples.append(
                QAExample(
                    image=tensor,
                    question_type=question_type,
                    question=QUESTIONS[question_type],
                    answer=answer,
                    label=label,
                )
            )
    return examples


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split ``(B, C, H, W)`` images into ``(B, N, C*p*p)`` patches."""
    if images.dim() != 4:
        raise ValueError(
            f"images must have shape (B, C, H, W), got {tuple(images.shape)}"
        )
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")
    _, channels, height, width = images.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"image size {(height, width)} must be divisible by patch_size "
            f"{patch_size}"
        )
    patches = images.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    batch, grid_h, grid_w, channels, p1, p2 = patches.shape
    return patches.reshape(batch, grid_h * grid_w, channels * p1 * p2)


class PatchEmbedding(nn.Module):
    """Linear patch projection plus learned position and question embeddings."""

    def __init__(
        self,
        image_size: int,
        patch_size: int,
        d_model: int,
        n_questions: int = len(QUESTION_TYPES),
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size {image_size} must be divisible by patch_size "
                f"{patch_size}"
            )
        self.patch_size = int(patch_size)
        self.n_patches = (image_size // patch_size) ** 2
        self.proj = nn.Linear(3 * patch_size * patch_size, d_model)
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        self.question_embedding = nn.Embedding(n_questions, d_model)
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.question_embedding.weight, mean=0.0, std=0.02)

    def forward(
        self, patches: torch.Tensor, question_ids: torch.Tensor
    ) -> torch.Tensor:
        x = self.proj(patches) + self.pos_embedding
        question = self.question_embedding(question_ids).unsqueeze(1)
        return x + question


class EncoderBlock(nn.Module):
    """Pre-norm transformer encoder block with full self-attention."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_head ({n_head})"
            )
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_dropout(self.proj(y))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyVLM(nn.Module):
    """Patchify + linear projection + tiny transformer classifier."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        d_model: int = 64,
        n_head: int = 2,
        n_layer: int = 2,
        mlp_dim: int = 128,
        n_questions: int = len(QUESTION_TYPES),
        n_classes: int = len(SHAPES),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layer < 1:
            raise ValueError(f"n_layer must be >= 1, got {n_layer}")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.n_layer = int(n_layer)
        self.mlp_dim = int(mlp_dim)
        self.n_questions = int(n_questions)
        self.n_classes = int(n_classes)
        self.patch_embed = PatchEmbedding(
            image_size, patch_size, d_model, n_questions
        )
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(d_model, n_head, mlp_dim, dropout)
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * n_layer)
        for block in self.blocks:
            nn.init.normal_(block.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp[2].weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, images: torch.Tensor, question_ids: torch.Tensor
    ) -> torch.Tensor:
        patches = patchify(images, self.patch_size)
        x = self.patch_embed(patches, question_ids)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x.mean(dim=1))
        return self.head(x)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _stack_examples(
    examples: list[QAExample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = torch.stack([example.image for example in examples], dim=0)
    question_ids = torch.tensor(
        [0 if example.question_type == "shape" else 1 for example in examples],
        dtype=torch.long,
    )
    labels = torch.tensor(
        [example.label for example in examples], dtype=torch.long
    )
    return images, question_ids, labels


def train_vlm(
    model: TinyVLM,
    train_examples: list[QAExample],
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 1337,
    device: str | torch.device = "cpu",
    log_interval: int = 5,
) -> dict:
    """Train the toy VLM with AdamW and cross-entropy loss."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not train_examples:
        raise ValueError("train_examples must not be empty")
    torch_device = torch.device(device)
    set_seed(int(seed))
    model.to(torch_device)
    images, question_ids, labels = _stack_examples(train_examples)
    n = images.shape[0]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    loss_curve: list[dict] = []
    t0 = time.perf_counter()
    for epoch in range(int(epochs)):
        model.train()
        generator = torch.Generator().manual_seed(int(seed) + epoch)
        permutation = torch.randperm(n, generator=generator)
        total_loss = 0.0
        total_count = 0
        for start in range(0, n, int(batch_size)):
            index = permutation[start : start + int(batch_size)]
            xb = images[index].to(torch_device)
            qb = question_ids[index].to(torch_device)
            yb = labels[index].to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, qb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(index)
            total_count += len(index)
        epoch_loss = total_loss / max(1, total_count)
        loss_curve.append({"epoch": epoch + 1, "loss": epoch_loss})
        if log_interval > 0 and (
            (epoch + 1) % int(log_interval) == 0 or epoch + 1 == int(epochs)
        ):
            print(f"epoch {epoch + 1:3d}/{int(epochs)} | loss {epoch_loss:.4f}")
    elapsed = time.perf_counter() - t0
    return {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "loss_curve": loss_curve,
        "elapsed_s": float(elapsed),
    }


def _confusion_matrix(
    labels: list[int], predictions: list[int], n_classes: int
) -> list[list[int]]:
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for truth, pred in zip(labels, predictions):
        matrix[int(truth)][int(pred)] += 1
    return matrix


def evaluate_vlm(
    model: TinyVLM,
    examples: list[QAExample],
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict:
    """Evaluate accuracy overall, by question type, and per class."""
    if not examples:
        raise ValueError("examples must not be empty")
    torch_device = torch.device(device)
    model.eval()
    images, question_ids, labels = _stack_examples(examples)
    predictions: list[int] = []
    with torch.no_grad():
        for start in range(0, images.shape[0], int(batch_size)):
            xb = images[start : start + int(batch_size)].to(torch_device)
            qb = question_ids[start : start + int(batch_size)].to(torch_device)
            logits = model(xb, qb)
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    truth = labels.tolist()
    correct = [
        int(pred == label) for pred, label in zip(predictions, truth)
    ]
    overall = sum(correct) / len(correct)
    shape_indices = [
        i for i, example in enumerate(examples) if example.question_type == "shape"
    ]
    color_indices = [
        i for i, example in enumerate(examples) if example.question_type == "color"
    ]

    def _subset_accuracy(indices: list[int]) -> float:
        if not indices:
            return 0.0
        return sum(correct[i] for i in indices) / len(indices)

    shape_labels = [truth[i] for i in shape_indices]
    shape_preds = [predictions[i] for i in shape_indices]
    color_labels = [truth[i] for i in color_indices]
    color_preds = [predictions[i] for i in color_indices]
    shape_confusion = _confusion_matrix(
        shape_labels, shape_preds, len(SHAPES)
    )
    color_confusion = _confusion_matrix(
        color_labels, color_preds, len(COLOR_NAMES)
    )

    def _per_class(
        matrix: list[list[int]], names: tuple[str, ...]
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for index, name in enumerate(names):
            total = sum(matrix[index])
            result[name] = (
                matrix[index][index] / total if total else 0.0
            )
        return result

    return {
        "n": len(examples),
        "n_shape": len(shape_indices),
        "n_color": len(color_indices),
        "accuracy": float(overall),
        "shape_accuracy": float(_subset_accuracy(shape_indices)),
        "color_accuracy": float(_subset_accuracy(color_indices)),
        "confusion": {
            "shape": shape_confusion,
            "color": color_confusion,
        },
        "per_class": {
            "shape": _per_class(shape_confusion, SHAPES),
            "color": _per_class(color_confusion, COLOR_NAMES),
        },
        "predictions": predictions,
    }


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


def synthesize_speech_wav(
    text: str, wav_path: str | Path, timeout: int = 60
) -> tuple[bool, str]:
    """Synthesize ``text`` to a WAV file with Windows SAPI via PowerShell."""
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


def transcribe_wav(
    wav_path: str | Path,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    local_files_only: bool = True,
    cache_dir: str | Path | None = None,
) -> dict:
    """Transcribe a WAV file with faster-whisper."""
    from faster_whisper import WhisperModel

    snapshot = find_faster_whisper_snapshot(model_size, cache_dir=cache_dir)
    model_path = str(snapshot) if snapshot is not None else str(model_size)
    model = WhisperModel(
        model_path,
        device=str(device),
        compute_type=str(compute_type),
        local_files_only=bool(local_files_only),
    )
    t0 = time.perf_counter()
    segments, info = model.transcribe(str(wav_path), beam_size=5)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    elapsed = time.perf_counter() - t0
    return {
        "transcript": transcript,
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration_s": getattr(info, "duration", None),
        "elapsed_s": float(elapsed),
        "model_path": model_path,
        "device": str(device),
        "compute_type": str(compute_type),
    }


def run_speech_demo(
    text: str = DEFAULT_SPEECH_TEXT,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    timeout: int = 60,
    cache_dir: str | Path | None = None,
    skip: bool = False,
) -> dict:
    """Run TTS -> WAV -> faster-whisper, recording honest skips."""
    if skip:
        return {
            "status": "skipped",
            "reason": "disabled by --skip-speech",
            "spoken_text": str(text),
            "transcript": None,
            "wer": None,
            "exact_match": None,
            "latency_s": 0.0,
        }
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "speech.wav"
        ok, error = synthesize_speech_wav(text, wav_path, timeout=timeout)
        if not ok:
            return {
                "status": "skipped",
                "reason": f"TTS unavailable: {error}",
                "spoken_text": str(text),
                "transcript": None,
                "wer": None,
                "exact_match": None,
                "latency_s": float(time.perf_counter() - t0),
            }
        try:
            transcription = transcribe_wav(
                wav_path,
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=True,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            return {
                "status": "skipped",
                "reason": (
                    "faster-whisper unavailable: "
                    f"{type(exc).__name__}: {exc}"
                ),
                "spoken_text": str(text),
                "transcript": None,
                "wer": None,
                "exact_match": None,
                "latency_s": float(time.perf_counter() - t0),
            }
    transcript = str(transcription.get("transcript", ""))
    wer = word_error_rate(text, transcript)
    exact = _normalize_words(text) == _normalize_words(transcript)
    return {
        "status": "ok",
        "reason": None,
        "spoken_text": str(text),
        "transcript": transcript,
        "wer": float(wer),
        "exact_match": bool(exact),
        "latency_s": float(time.perf_counter() - t0),
        "transcription_elapsed_s": float(
            transcription.get("elapsed_s", 0.0)
        ),
        "model": str(model_size),
        "model_path": transcription.get("model_path"),
        "language": transcription.get("language"),
        "language_probability": transcription.get("language_probability"),
        "duration_s": transcription.get("duration_s"),
    }


def run_multimodal_experiment(
    results_path: str | Path = DEFAULT_RESULTS,
    num_train_images: int = 900,
    num_test_images: int = 120,
    image_size: int = 32,
    patch_size: int = 4,
    d_model: int = 64,
    n_head: int = 2,
    n_layer: int = 2,
    mlp_dim: int = 128,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    seed: int = 1337,
    device: str = "auto",
    skip_speech: bool = False,
    speech_text: str = DEFAULT_SPEECH_TEXT,
    speech_model: str = "base",
    speech_device: str = "cpu",
    speech_compute_type: str = "int8",
    speech_timeout: int = 60,
) -> dict:
    """Train the toy VLM, evaluate on held-out images, and run speech demo."""
    results_file = Path(results_path)
    if num_train_images < 1:
        raise ValueError(
            f"num_train_images must be >= 1, got {num_train_images}"
        )
    if num_test_images < 1:
        raise ValueError(
            f"num_test_images must be >= 1, got {num_test_images}"
        )
    torch_device = resolve_device(device)
    set_seed(int(seed))
    train_images = generate_dataset(
        num_train_images, seed=int(seed), image_size=int(image_size)
    )
    test_images = generate_dataset(
        num_test_images, seed=int(seed) + 1, image_size=int(image_size)
    )
    train_examples = build_qa_examples(train_images)
    test_examples = build_qa_examples(test_images)
    model = TinyVLM(
        image_size=int(image_size),
        patch_size=int(patch_size),
        d_model=int(d_model),
        n_head=int(n_head),
        n_layer=int(n_layer),
        mlp_dim=int(mlp_dim),
        n_questions=len(QUESTION_TYPES),
        n_classes=len(SHAPES),
    )
    model_params = int(model.num_params())
    print(
        f"toy VLM params={model_params:,} train_images={num_train_images} "
        f"test_images={num_test_images} device={torch_device}"
    )
    train_info = train_vlm(
        model,
        train_examples,
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        weight_decay=float(weight_decay),
        seed=int(seed),
        device=torch_device,
        log_interval=max(1, int(epochs) // 5),
    )
    train_eval = evaluate_vlm(
        model, train_examples, batch_size=int(batch_size), device=torch_device
    )
    test_eval = evaluate_vlm(
        model, test_examples, batch_size=int(batch_size), device=torch_device
    )
    predictions = test_eval.pop("predictions")
    samples: list[dict] = []
    for example, prediction in list(zip(test_examples, predictions))[:8]:
        names = SHAPES if example.question_type == "shape" else COLOR_NAMES
        samples.append(
            {
                "question": example.question,
                "answer": example.answer,
                "prediction": names[int(prediction)],
                "correct": bool(names[int(prediction)] == example.answer),
            }
        )
    speech = run_speech_demo(
        text=speech_text,
        model_size=speech_model,
        device=speech_device,
        compute_type=speech_compute_type,
        timeout=speech_timeout,
        skip=bool(skip_speech),
    )
    summary = {
        "test_accuracy": float(test_eval["accuracy"]),
        "shape_accuracy": float(test_eval["shape_accuracy"]),
        "color_accuracy": float(test_eval["color_accuracy"]),
        "train_accuracy": float(train_eval["accuracy"]),
        "num_train_images": int(num_train_images),
        "num_test_images": int(num_test_images),
        "num_train_examples": len(train_examples),
        "num_test_examples": len(test_examples),
        "model_params": model_params,
        "speech_status": speech["status"],
        "speech_transcript": speech.get("transcript"),
        "speech_wer": speech.get("wer"),
    }
    verdict = (
        f"Toy VLM on {num_test_images} held-out synthetic images: "
        f"{test_eval['accuracy']:.1%} overall "
        f"({test_eval['shape_accuracy']:.1%} shape, "
        f"{test_eval['color_accuracy']:.1%} color); speech demo "
        f"{speech['status']}."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "num_train_images": int(num_train_images),
            "num_test_images": int(num_test_images),
            "image_size": int(image_size),
            "patch_size": int(patch_size),
            "d_model": int(d_model),
            "n_head": int(n_head),
            "n_layer": int(n_layer),
            "mlp_dim": int(mlp_dim),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "device": str(torch_device),
            "skip_speech": bool(skip_speech),
        },
        "vision": {
            "model": {
                "image_size": int(image_size),
                "patch_size": int(patch_size),
                "n_patches": (int(image_size) // int(patch_size)) ** 2,
                "d_model": int(d_model),
                "n_head": int(n_head),
                "n_layer": int(n_layer),
                "mlp_dim": int(mlp_dim),
                "params": model_params,
            },
            "data": {
                "shapes": list(SHAPES),
                "colors": list(COLOR_NAMES),
                "questions": dict(QUESTIONS),
                "num_train_images": int(num_train_images),
                "num_test_images": int(num_test_images),
                "num_train_examples": len(train_examples),
                "num_test_examples": len(test_examples),
            },
            "train": train_info,
            "eval": {
                "test": test_eval,
                "train": {
                    key: value
                    for key, value in train_eval.items()
                    if key != "predictions"
                },
            },
            "samples": samples,
        },
        "speech": speech,
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    print("Phase 9 toy multimodal VLM")
    summary = results["summary"]
    print(
        f"test accuracy {summary['test_accuracy']:.1%} "
        f"(shape {summary['shape_accuracy']:.1%}, "
        f"color {summary['color_accuracy']:.1%}) "
        f"train accuracy {summary['train_accuracy']:.1%}"
    )
    print(
        f"speech: {summary['speech_status']} "
        f"transcript={summary['speech_transcript']!r}"
    )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 toy multimodal VLM experiment."
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--num-train-images", type=int, default=900)
    parser.add_argument("--num-test-images", type=int, default=120)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--mlp-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-speech", action="store_true")
    parser.add_argument("--speech-text", default=DEFAULT_SPEECH_TEXT)
    parser.add_argument("--speech-model", default="base")
    parser.add_argument("--speech-device", default="cpu")
    parser.add_argument("--speech-compute-type", default="int8")
    parser.add_argument("--speech-timeout", type=int, default=60)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_multimodal_experiment(
            results_path=args.results,
            num_train_images=args.num_train_images,
            num_test_images=args.num_test_images,
            image_size=args.image_size,
            patch_size=args.patch_size,
            d_model=args.d_model,
            n_head=args.n_head,
            n_layer=args.n_layer,
            mlp_dim=args.mlp_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=args.device,
            skip_speech=args.skip_speech,
            speech_text=args.speech_text,
            speech_model=args.speech_model,
            speech_device=args.speech_device,
            speech_compute_type=args.speech_compute_type,
            speech_timeout=args.speech_timeout,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
