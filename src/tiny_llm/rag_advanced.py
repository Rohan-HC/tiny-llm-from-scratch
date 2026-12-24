"""Phase 9: advanced RAG fundamentals.

This module extends the Phase 7/8 retrieval stack with the pieces a real RAG
pipeline needs beyond a toy demo:

* PDF corpus creation and parsing -- TinyStories are rendered to PDFs with
  PyMuPDF, parsed back from disk, and compared against the source text.
* Overlapping chunking with metadata -- 60-120 word chunks with 20% overlap
  and ``source``/``doc_id``/``chunk_id``/``category`` metadata.
* Metadata-filtered retrieval -- BM25, dense, hybrid RRF, and hybrid +
  rerank over chunks, with exact/list/callable metadata filters.
* Paraphrased QA -- ~20 curated questions over held-out stories that share
  few content words with the source passages, alongside the phrase-based QA
  set from Phase 8.
* RAG vs fine-tuning -- LoRA fine-tuning of the 940k tiny model on QA pairs
  from training stories, compared closed-book against retrieval + tiny model
  and retrieval + extractive stub on the same held-out questions.

Run ``python -m tiny_llm.rag_advanced`` to write
``reports/phase9_rag_advanced_results.json``. Pass ``--no-models`` to force
the deterministic hashing embedder and lexical reranker fallbacks.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tiny_llm.finetune import batched_greedy_generate
from tiny_llm.generate import load_model
from tiny_llm.lora import apply_lora, count_trainable_params, lora_parameters
from tiny_llm.rag import SearchResult, split_stories
from tiny_llm.rag_eval import retrieval_metrics
from tiny_llm.rag_v2 import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    OFFLINE_ENV_VAR,
    Embedder,
    Reranker,
    reciprocal_rank_fusion,
)
from tiny_llm.tokenizer import BPETokenizer
from tiny_llm.utils import resolve_device, set_seed

DEFAULT_RESULTS = "reports/phase9_rag_advanced_results.json"
DEFAULT_CORPUS_SOURCE = "data/cleaned/val.txt"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_NUM_PDFS = 20
DEFAULT_CHUNK_TOKENS = 90
DEFAULT_OVERLAP_RATIO = 0.2
DEFAULT_TOP_K = 3
DEFAULT_NUM_QUESTIONS = 20
DEFAULT_SEED = 1337
DEFAULT_LORA_STEPS = 200
DEFAULT_LORA_BATCH_SIZE = 8
DEFAULT_LORA_LR = 1e-3
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 16.0
DEFAULT_MAX_NEW_TOKENS = 12

_METHODS = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_WORD_RE = re.compile(r"\S+")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_EDGE_PUNCT_RE = re.compile(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9']+")
_MENTIONS_RE = re.compile(r"mentions\s+(.+?)\s*\??\s*$", re.IGNORECASE)
_NAME_RE = re.compile(r"\b(?:named|called)\s+([A-Z][a-z]+)")
_ROLE_RE = re.compile(
    r"\b(?:a|an|the)\s+"
    r"((?:little|big|small|young|brave|clever|happy|friendly|fearful|"
    r"strong|kind|tiny)\s+)?"
    r"(girl|boy|king|queen|baby|bird|dog|cat|squirrel|duck|bear|pumpkin|"
    r"bug|man|woman|child|robot|prince|princess|farmer|fox|rabbit|frog|"
    r"mouse|fish|monkey|lion|tiger|elephant)\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "mentions",
        "more",
        "most",
        "my",
        "of",
        "on",
        "one",
        "or",
        "our",
        "she",
        "so",
        "some",
        "story",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "too",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "magic",
        (
            "magic",
            "magical",
            "wand",
            "dragon",
            "fairy",
            "witch",
            "wizard",
            "enchanted",
            "rainbow",
        ),
    ),
    (
        "adventure",
        (
            "forest",
            "adventure",
            "journey",
            "mountain",
            "river",
            "pond",
            "sail",
            "boat",
            "explore",
        ),
    ),
    (
        "animals",
        (
            "dog",
            "cat",
            "bird",
            "squirrel",
            "duck",
            "bear",
            "bug",
            "puppy",
            "kitten",
            "animal",
            "fish",
            "rabbit",
            "frog",
            "horse",
            "cow",
            "pig",
            "sheep",
            "monkey",
            "lion",
            "tiger",
            "elephant",
        ),
    ),
    (
        "family",
        (
            "mom",
            "dad",
            "mother",
            "father",
            "aunt",
            "uncle",
            "sister",
            "brother",
            "twins",
            "baby",
            "family",
            "grandma",
            "grandpa",
            "parents",
        ),
    ),
    (
        "friendship",
        (
            "friend",
            "friends",
            "friendship",
            "play together",
            "share",
            "sharing",
            "together",
        ),
    ),
)

_SYNONYMS: dict[str, str] = {
    "little": "small",
    "small": "tiny",
    "big": "large",
    "large": "huge",
    "girl": "youngster",
    "boy": "youngster",
    "child": "youngster",
    "children": "youngsters",
    "kids": "youngsters",
    "dog": "hound",
    "cat": "feline",
    "bird": "feathered creature",
    "puppy": "young hound",
    "found": "discovered",
    "find": "discover",
    "saw": "noticed",
    "see": "notice",
    "ran": "sprinted",
    "run": "sprint",
    "walked": "strolled",
    "went": "traveled",
    "happy": "glad",
    "sad": "unhappy",
    "scared": "frightened",
    "afraid": "frightened",
    "friend": "pal",
    "friends": "pals",
    "friendship": "companionship",
    "played": "had fun",
    "play": "have fun",
    "wanted": "wished",
    "want": "wish",
    "loved": "adored",
    "love": "adore",
    "liked": "enjoyed",
    "like": "enjoy",
    "made": "built",
    "make": "build",
    "gave": "handed",
    "give": "hand",
    "looked": "searched",
    "look": "search",
    "noticed": "spotted",
    "house": "home",
    "home": "house",
    "forest": "woods",
    "garden": "yard",
    "park": "green space",
    "store": "shop",
    "kitchen": "cookroom",
    "mom": "mother",
    "dad": "father",
    "mother": "mom",
    "father": "dad",
    "aunt": "relative",
    "uncle": "relative",
    "sister": "sibling",
    "brother": "sibling",
    "ball": "sphere",
    "toy": "plaything",
    "toys": "playthings",
    "box": "container",
    "shiny": "bright",
    "red": "crimson",
    "blue": "azure",
    "green": "emerald",
    "yellow": "golden",
    "purple": "violet",
    "beautiful": "lovely",
    "pretty": "lovely",
    "song": "tune",
    "sang": "chirped",
    "sing": "chirp",
    "sweet": "candy",
    "candy": "sweets",
    "bread": "loaf",
    "butter": "spread",
    "soup": "broth",
    "spoon": "utensil",
    "bowl": "dish",
    "bowls": "dishes",
    "pot": "vessel",
    "pumpkin": "gourd",
    "bug": "insect",
    "squirrel": "rodent",
    "duck": "waterfowl",
    "bear": "bruin",
    "king": "monarch",
    "baby": "infant",
    "man": "gentleman",
    "woman": "lady",
    "truck": "lorry",
    "boat": "vessel",
    "sail": "canvas",
    "tree": "timber",
    "trees": "timbers",
    "flower": "blossom",
    "flowers": "blossoms",
    "water": "liquid",
    "sun": "sunshine",
    "day": "daytime",
    "night": "nighttime",
    "said": "remarked",
    "asked": "inquired",
    "told": "informed",
    "helped": "assisted",
    "help": "assist",
    "shared": "divided",
    "share": "divide",
    "started": "began",
    "began": "started",
    "stopped": "halted",
    "quickly": "rapidly",
    "slowly": "gradually",
    "very": "quite",
    "always": "constantly",
    "every": "each",
    "many": "numerous",
    "good": "fine",
    "nice": "pleasant",
    "kind": "caring",
    "brave": "fearless",
    "clever": "smart",
    "strong": "mighty",
    "warm": "toasty",
    "cold": "chilly",
    "old": "aged",
    "new": "fresh",
    "young": "youthful",
    "special": "unique",
    "surprised": "astonished",
    "excited": "thrilled",
    "proud": "pleased",
    "angry": "upset",
    "tired": "weary",
    "hungry": "famished",
    "lucky": "fortunate",
}

CURATED_PARAPHRASED_QA: list[dict[str, Any]] = [
    {
        "story_id": "story_013",
        "question": "What vegetable sat in the yard with lots of pals?",
        "answer": "a big pumpkin",
        "answer_keywords": ["pumpkin"],
    },
    {
        "story_id": "story_013",
        "question": (
            "Which small creature initially felt awkward around the big "
            "vegetable?"
        ),
        "answer": "a little bug",
        "answer_keywords": ["bug"],
    },
    {
        "story_id": "story_013",
        "question": "How did the newcomer eventually win over the group?",
        "answer": "it started to sing a beautiful song",
        "answer_keywords": ["sing", "song"],
    },
    {
        "story_id": "story_014",
        "question": "What was the infant trying to trade at the market?",
        "answer": "his toy truck",
        "answer_keywords": ["toy", "truck"],
    },
    {
        "story_id": "story_014",
        "question": "What sweet did the small child hope to purchase?",
        "answer": "candy",
        "answer_keywords": ["candy"],
    },
    {
        "story_id": "story_014",
        "question": "Who stopped to assist the infant?",
        "answer": "a man",
        "answer_keywords": ["man"],
    },
    {
        "story_id": "story_015",
        "question": "What dish was the woman with the yellow home preparing?",
        "answer": "a special soup",
        "answer_keywords": ["soup"],
    },
    {
        "story_id": "story_015",
        "question": (
            "What utensil did the relative hand over so the youngster "
            "could assist?"
        ),
        "answer": "a wooden spoon",
        "answer_keywords": ["wooden", "spoon"],
    },
    {
        "story_id": "story_015",
        "question": "What hue were the dishes used for serving the meal?",
        "answer": "yellow",
        "answer_keywords": ["yellow"],
    },
    {
        "story_id": "story_016",
        "question": (
            "What did the child use to construct a road system for her "
            "playthings?"
        ),
        "answer": "toy blocks",
        "answer_keywords": ["blocks"],
    },
    {
        "story_id": "story_016",
        "question": (
            "What surprising thing happened to the vehicles and "
            "locomotives?"
        ),
        "answer": "they started to move on their own",
        "answer_keywords": ["move"],
    },
    {
        "story_id": "story_016",
        "question": "What did the living playthings ask the youngster?",
        "answer": "Can we play with you?",
        "answer_keywords": ["play"],
    },
    {
        "story_id": "story_017",
        "question": (
            "What did the youngster spot lying on the pavement in the "
            "quiet town?"
        ),
        "answer": "a puzzle",
        "answer_keywords": ["puzzle"],
    },
    {
        "story_id": "story_017",
        "question": "How did the children manage to finish the brainteaser?",
        "answer": "they worked together",
        "answer_keywords": ["together"],
    },
    {
        "story_id": "story_018",
        "question": (
            "What did the youngsters discover inside the large violet "
            "container?"
        ),
        "answer": "a big, shiny ball",
        "answer_keywords": ["shiny", "ball"],
    },
    {
        "story_id": "story_018",
        "question": "What did the mother tell the children to do with the ball?",
        "answer": "share",
        "answer_keywords": ["share"],
    },
    {
        "story_id": "story_018",
        "question": "What lesson did the pair learn at the end?",
        "answer": "sharing is better than fighting",
        "answer_keywords": ["sharing", "fighting"],
    },
    {
        "story_id": "story_019",
        "question": "What made the other people jealous of the child?",
        "answer": "her beautiful skin",
        "answer_keywords": ["skin"],
    },
    {
        "story_id": "story_019",
        "question": "What did the enchanted being do with his wand?",
        "answer": "made her skin glow a brilliant rainbow color",
        "answer_keywords": ["rainbow"],
    },
    {
        "story_id": "story_020",
        "question": (
            "What garment did the youngster want to put on while helping "
            "her mother prepare food?"
        ),
        "answer": "an apron",
        "answer_keywords": ["apron"],
    },
]


# --- text helpers ----------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _content_words(text: str) -> list[str]:
    tokens = _tokenize(text)
    terms = [token for token in tokens if token not in _STOPWORDS]
    return terms or tokens


def _normalize_for_match(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", str(text).lower()).strip()


def _contains_phrase(normalized_text: str, normalized_phrase: str) -> bool:
    if not normalized_phrase:
        return False
    return f" {normalized_phrase} " in f" {normalized_text} "


def _clean_word(word: str) -> str:
    return _EDGE_PUNCT_RE.sub("", word)


def _extract_mentions_phrase(question: str) -> str:
    match = _MENTIONS_RE.search(str(question).strip())
    if not match:
        return ""
    return match.group(1).strip().strip("\"'“”‘’")


def _sentences(text: str) -> list[str]:
    return [
        " ".join(sentence.split())
        for sentence in _SENTENCE_RE.findall(str(text))
        if sentence.strip()
    ]


def _offline_requested() -> bool:
    value = os.environ.get(OFFLINE_ENV_VAR, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def _offline_mode(enabled: bool):
    if not enabled:
        yield
        return
    previous = os.environ.get(OFFLINE_ENV_VAR)
    os.environ[OFFLINE_ENV_VAR] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(OFFLINE_ENV_VAR, None)
        else:
            os.environ[OFFLINE_ENV_VAR] = previous


def assign_category(text: str) -> str:
    """Assign a deterministic topic category from keyword cues."""
    lowered = str(text).lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                return category
    return "everyday"


# --- PDF corpus ------------------------------------------------------------


def _import_pymupdf():
    try:
        import pymupdf

        return pymupdf
    except Exception:
        try:
            import fitz

            return fitz
        except Exception:
            return None


def _split_for_pages(text: str, max_chars: int = 1800) -> list[str]:
    text = str(text).strip()
    if not text:
        return [""]
    words = text.split()
    pages: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if current and length + extra > max_chars:
            pages.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += extra
    if current:
        pages.append(" ".join(current))
    return pages


def create_pdf_bytes(text: str, title: str = "") -> bytes:
    """Render ``text`` into a PDF and return its bytes."""
    pymupdf = _import_pymupdf()
    if pymupdf is None:
        raise RuntimeError("PyMuPDF is required to create PDFs")
    doc = pymupdf.open()
    for page_text in _split_for_pages(text):
        page = doc.new_page()
        rect = pymupdf.Rect(
            54, 54, page.rect.width - 54, page.rect.height - 54
        )
        remaining = page_text
        font_size = 10
        while remaining:
            rc = page.insert_textbox(
                rect, remaining, fontsize=font_size, fontname="helv"
            )
            if rc >= 0:
                break
            if font_size > 6:
                font_size -= 1
                continue
            break
    if title:
        doc.set_metadata(
            {
                "title": str(title),
                "author": "tiny-llm",
                "subject": "TinyStories PDF corpus",
            }
        )
    data = doc.tobytes()
    doc.close()
    return data


def parse_pdf_bytes(data: bytes) -> str:
    """Extract text from PDF bytes with PyMuPDF, falling back to pypdf."""
    pymupdf = _import_pymupdf()
    if pymupdf is not None:
        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            text = "\n".join(page.get_text() for page in doc)
        finally:
            doc.close()
        return text
    try:
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise RuntimeError(f"could not parse PDF: {exc}") from exc


def parse_pdf_file(path: str | Path) -> str:
    """Extract text from a PDF file on disk."""
    return parse_pdf_bytes(Path(path).read_bytes())


def _parse_fidelity(original: str, parsed: str) -> dict[str, float]:
    orig_tokens = _tokenize(original)
    parsed_tokens = _tokenize(parsed)
    orig_set = set(orig_tokens)
    parsed_set = set(parsed_tokens)
    if orig_set:
        recall = len(orig_set & parsed_set) / len(orig_set)
    else:
        recall = 1.0
    if parsed_set:
        precision = len(orig_set & parsed_set) / len(parsed_set)
    else:
        precision = 0.0 if orig_set else 1.0
    f1 = (
        2.0 * recall * precision / (recall + precision)
        if recall + precision > 0.0
        else 0.0
    )
    char_similarity = difflib.SequenceMatcher(
        None,
        " ".join(orig_tokens),
        " ".join(parsed_tokens),
    ).ratio()
    return {
        "token_recall": float(recall),
        "token_precision": float(precision),
        "token_f1": float(f1),
        "char_similarity": float(char_similarity),
        "original_words": int(len(original.split())),
        "parsed_words": int(len(parsed.split())),
    }


def create_pdf_corpus(
    stories: list[str],
    out_dir: str | Path | None = None,
    pdf_prefix: str = "story",
) -> dict[str, Any]:
    """Write one PDF per story, parse each back, and report fidelity."""
    cleanup = out_dir is None
    if out_dir is None:
        directory = Path(tempfile.mkdtemp(prefix="tiny_llm_phase9_pdfs_"))
    else:
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)
    pdfs: list[dict[str, Any]] = []
    for index, story in enumerate(stories, start=1):
        doc_id = f"pdf_{index:03d}"
        story_id = f"story_{index:03d}"
        source = f"{doc_id}.pdf"
        path = directory / source
        category = assign_category(story)
        data = create_pdf_bytes(story, title=f"TinyStories {story_id}")
        path.write_bytes(data)
        parsed = parse_pdf_file(path)
        parsed_norm = " ".join(parsed.split())
        original_norm = " ".join(str(story).split())
        fidelity = _parse_fidelity(original_norm, parsed_norm)
        pymupdf = _import_pymupdf()
        pages = 0
        if pymupdf is not None:
            doc = pymupdf.open(path)
            pages = len(doc)
            doc.close()
        pdfs.append(
            {
                "doc_id": doc_id,
                "story_id": story_id,
                "source": source,
                "path": str(path),
                "category": category,
                "pages": int(pages),
                "original_text": original_norm,
                "parsed_text": parsed_norm,
                "parse_fidelity": fidelity,
            }
        )
    stats = {
        "pdf_count": len(pdfs),
        "total_pages": int(sum(pdf["pages"] for pdf in pdfs)),
        "pdf_dir": str(directory),
        "cleaned_up": bool(cleanup),
        "parse_fidelity": {
            key: (
                float(
                    sum(pdf["parse_fidelity"][key] for pdf in pdfs) / len(pdfs)
                )
                if pdfs
                else 0.0
            )
            for key in (
                "token_recall",
                "token_precision",
                "token_f1",
                "char_similarity",
            )
        },
        "categories": dict(
            sorted(Counter(pdf["category"] for pdf in pdfs).items())
        ),
    }
    return {
        "pdfs": pdfs,
        "stats": stats,
        "pdf_dir": directory,
        "cleanup": cleanup,
    }


# --- chunking and metadata -------------------------------------------------


@dataclass
class Chunk:
    """One overlapping passage with retrieval metadata."""

    chunk_id: str
    doc_id: str
    source: str
    category: str
    text: str
    chunk_index: int = 0
    token_count: int = 0
    story_id: str = ""

    def metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "category": self.category,
            "chunk_index": int(self.chunk_index),
            "token_count": int(self.token_count),
            "story_id": self.story_id,
        }


def chunk_text(
    text: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[dict[str, Any]]:
    """Split ``text`` into overlapping whitespace-token chunks.

    ``overlap_ratio`` is the fraction of ``chunk_tokens`` repeated between
    consecutive chunks (0.2 -> 18 overlapping tokens for 90-token chunks).
    """
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(
            f"overlap_ratio must be in [0, 1), got {overlap_ratio}"
        )
    tokens = _WORD_RE.findall(str(text))
    if not tokens:
        return []
    overlap = int(round(chunk_tokens * overlap_ratio))
    if overlap >= chunk_tokens:
        overlap = chunk_tokens - 1
    step = max(1, chunk_tokens - overlap)
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_tokens, len(tokens))
        piece = tokens[start:end]
        chunks.append(
            {
                "chunk_index": len(chunks),
                "text": " ".join(piece),
                "token_count": len(piece),
                "start_token": int(start),
                "end_token": int(end),
            }
        )
        if end >= len(tokens):
            break
        start += step
    return chunks


def build_pdf_chunk_corpus(
    stories: list[str],
    pdf_dir: str | Path | None = None,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> tuple[list[Chunk], dict[str, Any]]:
    """Create PDFs, parse them back, chunk, and attach metadata."""
    corpus = create_pdf_corpus(stories, out_dir=pdf_dir)
    chunks: list[Chunk] = []
    for pdf in corpus["pdfs"]:
        pieces = chunk_text(
            pdf["parsed_text"],
            chunk_tokens=chunk_tokens,
            overlap_ratio=overlap_ratio,
        )
        for piece in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"{pdf['doc_id']}_c{piece['chunk_index']:02d}",
                    doc_id=pdf["doc_id"],
                    source=pdf["source"],
                    category=pdf["category"],
                    text=piece["text"],
                    chunk_index=int(piece["chunk_index"]),
                    token_count=int(piece["token_count"]),
                    story_id=pdf["story_id"],
                )
            )
    stats = dict(corpus["stats"])
    stats["chunk_count"] = len(chunks)
    stats["chunk_tokens"] = int(chunk_tokens)
    stats["overlap_ratio"] = float(overlap_ratio)
    stats["overlap_tokens"] = int(round(chunk_tokens * overlap_ratio))
    stats["avg_chunk_tokens"] = (
        float(sum(chunk.token_count for chunk in chunks) / len(chunks))
        if chunks
        else 0.0
    )
    stats["min_chunk_tokens"] = (
        int(min(chunk.token_count for chunk in chunks)) if chunks else 0
    )
    stats["max_chunk_tokens"] = (
        int(max(chunk.token_count for chunk in chunks)) if chunks else 0
    )
    stats["chunks_per_doc"] = (
        float(len(chunks) / stats["pdf_count"]) if stats["pdf_count"] else 0.0
    )
    if corpus["cleanup"]:
        shutil.rmtree(corpus["pdf_dir"], ignore_errors=True)
    return chunks, stats


def _matches_metadata(
    metadata: dict[str, Any],
    metadata_filter: (
        dict[str, Any] | Callable[[dict[str, Any]], bool] | None
    ),
) -> bool:
    if metadata_filter is None:
        return True
    if callable(metadata_filter):
        return bool(metadata_filter(metadata))
    for key, expected in metadata_filter.items():
        if key not in metadata:
            return False
        actual = metadata[key]
        if isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class ChunkStore:
    """In-memory chunk store with metadata filtering."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks: list[Chunk] = list(chunks)
        self._by_id: dict[str, Chunk] = {
            chunk.chunk_id: chunk for chunk in self.chunks
        }

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def list_ids(self) -> list[str]:
        return [chunk.chunk_id for chunk in self.chunks]

    def filter(
        self,
        metadata_filter: (
            dict[str, Any] | Callable[[dict[str, Any]], bool] | None
        ) = None,
    ) -> list[Chunk]:
        return [
            chunk
            for chunk in self.chunks
            if _matches_metadata(chunk.metadata(), metadata_filter)
        ]

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self):
        return iter(self.chunks)

    def __contains__(self, chunk_id: str) -> bool:
        return chunk_id in self._by_id


class ChunkIndex:
    """BM25 + dense + hybrid RRF + rerank retrieval over chunks.

    Metadata filters restrict the candidate set for every retrieval method;
    BM25 statistics are computed over the full chunk collection.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Any | None = None,
        reranker: Any | None = None,
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int = 60,
        device: str = "auto",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.store = ChunkStore(chunks)
        self.embedder = (
            embedder
            if embedder is not None
            else Embedder(model_id=embedding_model, device=device)
        )
        self.reranker = (
            reranker
            if reranker is not None
            else Reranker(model_id=reranker_model, device=device)
        )
        self.top_k = int(top_k)
        self.rrf_k = int(rrf_k)
        self._embeddings: np.ndarray | None = None
        self._row_of: dict[str, int] = {}
        self._build_bm25()

    def _build_bm25(self) -> None:
        self._doc_ids: list[str] = []
        self._doc_tfs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        total_len = 0
        for chunk in self.store.chunks:
            tokens = _tokenize(chunk.text)
            tf = Counter(tokens)
            self._doc_ids.append(chunk.chunk_id)
            self._doc_tfs[chunk.chunk_id] = tf
            self._doc_lens[chunk.chunk_id] = len(tokens)
            total_len += len(tokens)
            for term in tf:
                self._df[term] += 1
        n_docs = len(self._doc_ids)
        self._avgdl = total_len / n_docs if n_docs else 0.0

    def _resolve_k(self, k: int | None) -> int:
        return self.top_k if k is None else int(k)

    def _ensure_embeddings(self) -> None:
        if self._embeddings is not None:
            return
        if not self.store.chunks:
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
            self._row_of = {}
            return
        matrix = np.asarray(
            self.embedder.embed([chunk.text for chunk in self.store.chunks]),
            dtype=np.float32,
        )
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        self._embeddings = matrix
        self._row_of = {
            chunk.chunk_id: index
            for index, chunk in enumerate(self.store.chunks)
        }

    def search_bm25(
        self,
        query: str,
        k: int | None = None,
        metadata_filter: (
            dict[str, Any] | Callable[[dict[str, Any]], bool] | None
        ) = None,
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0:
            return []
        query_tokens = _tokenize(query)
        n_docs = len(self._doc_ids)
        if not query_tokens or n_docs == 0 or self._avgdl <= 0.0:
            return []
        candidates = self.store.filter(metadata_filter)
        if not candidates:
            return []
        scored: list[tuple[float, str]] = []
        for chunk in candidates:
            tf_map = self._doc_tfs[chunk.chunk_id]
            dl = self._doc_lens[chunk.chunk_id]
            score = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * dl / self._avgdl)
                score += idf * (tf * 2.5) / denom
            if score > 0.0:
                scored.append((float(score), chunk.chunk_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[SearchResult] = []
        for score, chunk_id in scored[:k]:
            chunk = self.store.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                SearchResult(
                    doc_id=chunk.chunk_id,
                    score=float(score),
                    text=chunk.text,
                    source=chunk.source,
                )
            )
        return results

    def search_dense(
        self,
        query: str,
        k: int | None = None,
        metadata_filter: (
            dict[str, Any] | Callable[[dict[str, Any]], bool] | None
        ) = None,
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0 or not str(query).strip():
            return []
        candidates = self.store.filter(metadata_filter)
        if not candidates:
            return []
        self._ensure_embeddings()
        assert self._embeddings is not None
        query_vec = np.asarray(
            self.embedder.embed([query]), dtype=np.float32
        ).reshape(-1)
        query_norm = float(np.linalg.norm(query_vec))
        if query_norm <= 0.0:
            return []
        scored: list[tuple[float, str]] = []
        for chunk in candidates:
            row = self._row_of.get(chunk.chunk_id)
            if row is None:
                continue
            vector = self._embeddings[row]
            norm = float(np.linalg.norm(vector))
            if norm <= 0.0:
                similarity = 0.0
            else:
                similarity = float(np.dot(query_vec, vector) / (query_norm * norm))
            scored.append((similarity, chunk.chunk_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[SearchResult] = []
        for score, chunk_id in scored[:k]:
            chunk = self.store.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                SearchResult(
                    doc_id=chunk.chunk_id,
                    score=float(score),
                    text=chunk.text,
                    source=chunk.source,
                )
            )
        return results

    def search_hybrid(
        self,
        query: str,
        k: int | None = None,
        metadata_filter: (
            dict[str, Any] | Callable[[dict[str, Any]], bool] | None
        ) = None,
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        if k <= 0:
            return []
        candidate_k = max(k * 2, k + 2)
        bm25_results = self.search_bm25(
            query, k=candidate_k, metadata_filter=metadata_filter
        )
        dense_results = self.search_dense(
            query, k=candidate_k, metadata_filter=metadata_filter
        )
        rankings = [
            [result.doc_id for result in bm25_results],
            [result.doc_id for result in dense_results],
        ]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        results: list[SearchResult] = []
        for chunk_id, score in fused[:k]:
            chunk = self.store.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                SearchResult(
                    doc_id=chunk.chunk_id,
                    score=float(score),
                    text=chunk.text,
                    source=chunk.source,
                )
            )
        return results

    def search(
        self,
        query: str,
        k: int | None = None,
        metadata_filter: (
            dict[str, Any] | Callable[[dict[str, Any]], bool] | None
        ) = None,
        rerank: bool = True,
    ) -> list[SearchResult]:
        k = self._resolve_k(k)
        results = self.search_hybrid(
            query, k=k, metadata_filter=metadata_filter
        )
        if rerank and results:
            results = self.reranker.rerank(query, results, top_k=k)
        return results

    def rerank_score(self, query: str, text: str) -> float:
        """Raw reranker score for a single query/passage pair."""
        ranked = self.reranker.rerank(
            query, [SearchResult("pair", 0.0, text)]
        )
        return float(ranked[0].score) if ranked else 0.0

    def dense_score(self, query: str, text: str) -> float:
        """Cosine similarity between ``query`` and ``text`` embeddings."""
        vectors = np.asarray(
            self.embedder.embed([query, text]), dtype=np.float32
        )
        if vectors.ndim != 2 or vectors.shape[0] < 2:
            return 0.0
        q_vec, t_vec = vectors[0], vectors[1]
        q_norm = float(np.linalg.norm(q_vec))
        t_norm = float(np.linalg.norm(t_vec))
        if q_norm <= 0.0 or t_norm <= 0.0:
            return 0.0
        return float(np.dot(q_vec, t_vec) / (q_norm * t_norm))


def _search_method(
    index: ChunkIndex,
    method: str,
    query: str,
    k: int,
    metadata_filter: (
        dict[str, Any] | Callable[[dict[str, Any]], bool] | None
    ) = None,
) -> list[SearchResult]:
    if method == "bm25":
        return index.search_bm25(query, k=k, metadata_filter=metadata_filter)
    if method == "dense":
        return index.search_dense(query, k=k, metadata_filter=metadata_filter)
    if method == "hybrid_rrf":
        return index.search_hybrid(query, k=k, metadata_filter=metadata_filter)
    if method == "hybrid_rerank":
        return index.search(
            query, k=k, metadata_filter=metadata_filter, rerank=True
        )
    raise ValueError(f"unknown retrieval method: {method!r}")


# --- QA sets ---------------------------------------------------------------


def _chunk_phrase_candidates(
    chunk: Chunk,
    normalized_by_id: dict[str, str],
    df: Counter[str],
) -> list[dict[str, Any]]:
    scored: list[tuple[float, str, str]] = []
    for sentence in _sentences(chunk.text):
        words = [_clean_word(word) for word in sentence.split()]
        words = [word for word in words if word]
        if len(words) < 4:
            continue
        best: tuple[float, str, str] | None = None
        for size in (5, 4):
            if len(words) < size:
                continue
            for start in range(len(words) - size + 1):
                window = words[start : start + size]
                if (
                    window[0].lower() in _STOPWORDS
                    or window[-1].lower() in _STOPWORDS
                ):
                    continue
                content = [
                    word for word in window if word.lower() not in _STOPWORDS
                ]
                if len(content) < 2:
                    continue
                phrase = " ".join(window)
                phrase_norm = _normalize_for_match(phrase)
                if not phrase_norm:
                    continue
                unique = all(
                    not _contains_phrase(other, phrase_norm)
                    for other_id, other in normalized_by_id.items()
                    if other_id != chunk.chunk_id
                )
                rarity = sum(
                    1.0 / max(1, df.get(word.lower(), 1)) for word in content
                )
                score = rarity + 0.1 * size + (5.0 if unique else 0.0)
                if best is None or score > best[0]:
                    best = (score, phrase, sentence)
        if best is not None:
            scored.append(best)
    scored.sort(key=lambda item: (-item[0], item[1]))
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, phrase, sentence in scored:
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {"phrase": phrase, "sentence": sentence, "score": float(score)}
        )
        if len(candidates) >= 3:
            break
    if not candidates:
        words = [_clean_word(word) for word in chunk.text.split()]
        words = [word for word in words if word]
        phrase = " ".join(words[: min(6, len(words))]) or chunk.chunk_id
        sentence = _sentences(chunk.text)
        candidates.append(
            {
                "phrase": phrase,
                "sentence": sentence[0] if sentence else chunk.text.strip(),
                "score": 0.0,
            }
        )
    return candidates


def build_phrase_qa_set(
    chunks: list[Chunk],
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Build a deterministic phrase-based QA set over chunks."""
    if not chunks or num_questions <= 0:
        return []
    rng = random.Random(seed)
    normalized_by_id = {
        chunk.chunk_id: _normalize_for_match(chunk.text) for chunk in chunks
    }
    df: Counter[str] = Counter()
    for chunk in chunks:
        for token in set(_tokenize(chunk.text)):
            df[token] += 1
    candidates_by_chunk = {
        chunk.chunk_id: _chunk_phrase_candidates(
            chunk, normalized_by_id, df
        )
        for chunk in chunks
    }
    order = list(range(len(chunks)))
    rng.shuffle(order)
    qa_set: list[dict[str, Any]] = []
    used_phrases: set[str] = set()
    for index in range(num_questions):
        cycle = index // len(order)
        chunk = chunks[order[index % len(order)]]
        candidates = candidates_by_chunk[chunk.chunk_id]
        choice = None
        for offset in range(len(candidates)):
            candidate = candidates[(cycle + offset) % len(candidates)]
            if candidate["phrase"].lower() not in used_phrases:
                choice = candidate
                break
        if choice is None:
            choice = candidates[cycle % len(candidates)]
        used_phrases.add(choice["phrase"].lower())
        phrase_norm = _normalize_for_match(choice["phrase"])
        relevant = [
            other.chunk_id
            for other in chunks
            if _contains_phrase(
                normalized_by_id[other.chunk_id], phrase_norm
            )
        ]
        if chunk.chunk_id not in relevant:
            relevant.insert(0, chunk.chunk_id)
        qa_set.append(
            {
                "question": f"Which passage mentions {choice['phrase']}?",
                "relevant_chunk_ids": relevant,
                "answer": choice["sentence"],
                "answer_keywords": [choice["phrase"].lower()],
                "phrase": choice["phrase"],
                "doc_id": chunk.doc_id,
                "category": chunk.category,
                "story_id": chunk.story_id,
                "question_type": "phrase",
                "shared_content_words": sorted(
                    set(_content_words(choice["phrase"]))
                    & set(_content_words(chunk.text))
                ),
                "content_word_overlap": 1.0,
                "jaccard": 1.0,
            }
        )
    return qa_set


def _paraphrase_text(text: str, synonyms: dict[str, str]) -> str:
    words = _WORD_RE.findall(str(text))
    out: list[str] = []
    for word in words:
        core = _clean_word(word)
        replacement = synonyms.get(core.lower())
        if replacement is None:
            out.append(word)
            continue
        if core and core[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        prefix = word[: len(word) - len(word.lstrip("^\"'“‘("))]
        suffix = word[len(word.rstrip(".,!?;:\"'”’)")) :]
        out.append(f"{prefix}{replacement}{suffix}")
    return " ".join(out)


def _overlap_stats(question: str, text: str) -> dict[str, Any]:
    q_terms = set(_content_words(question))
    c_terms = set(_content_words(text))
    shared = sorted(q_terms & c_terms)
    overlap = len(shared) / len(q_terms) if q_terms else 0.0
    union = q_terms | c_terms
    jaccard = len(q_terms & c_terms) / len(union) if union else 0.0
    return {
        "shared_content_words": shared,
        "content_word_overlap": float(overlap),
        "jaccard": float(jaccard),
    }


def _fallback_paraphrased_questions(
    chunks: list[Chunk],
    num_questions: int,
    seed: int,
    exclude_chunk_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not chunks or num_questions <= 0:
        return []
    rng = random.Random(seed)
    excluded = exclude_chunk_ids or set()
    pool = [chunk for chunk in chunks if chunk.chunk_id not in excluded]
    if not pool:
        pool = list(chunks)
    order = list(range(len(pool)))
    rng.shuffle(order)
    items: list[dict[str, Any]] = []
    used_questions: set[str] = set()
    attempts = 0
    max_attempts = max(len(order) * 4, num_questions * 4)
    while len(items) < num_questions and attempts < max_attempts:
        chunk = pool[order[attempts % len(order)]]
        attempts += 1
        sentences = [
            sentence
            for sentence in _sentences(chunk.text)
            if len(_content_words(sentence)) >= 4
        ]
        if not sentences:
            continue
        sentence = sentences[(attempts // len(order)) % len(sentences)]
        paraphrased = _paraphrase_text(sentence, _SYNONYMS)
        question = (
            "Which passage describes a scene where "
            f"{paraphrased.rstrip(' .!?')}?"
        )
        if question in used_questions:
            continue
        used_questions.add(question)
        keywords = list(dict.fromkeys(_content_words(sentence)))[:3]
        overlap = _overlap_stats(question, chunk.text)
        items.append(
            {
                "question": question,
                "relevant_chunk_ids": [chunk.chunk_id],
                "answer": sentence,
                "answer_keywords": keywords,
                "doc_id": chunk.doc_id,
                "category": chunk.category,
                "story_id": chunk.story_id,
                "question_type": "paraphrased",
                **overlap,
            }
        )
    return items


def build_paraphrased_qa_set(
    chunks: list[Chunk],
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    seed: int = DEFAULT_SEED,
    curated: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build a paraphrased QA set, preferring curated story paraphrases.

    Curated questions are used when the corpus contains the matching
    ``story_id`` metadata (the first 20 TinyStories validation stories).
    Any remaining slots are filled with deterministic synonym-paraphrased
    questions generated from the chunks.
    """
    if not chunks or num_questions <= 0:
        return []
    curated_items = CURATED_PARAPHRASED_QA if curated is None else curated
    by_story: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.story_id:
            by_story.setdefault(chunk.story_id, []).append(chunk)
    items: list[dict[str, Any]] = []
    used_chunk_ids: set[str] = set()
    for entry in curated_items:
        if len(items) >= num_questions:
            break
        story_chunks = by_story.get(str(entry.get("story_id", "")), [])
        if not story_chunks:
            continue
        keywords = [str(k).lower() for k in entry.get("answer_keywords", [])]
        relevant = [
            chunk
            for chunk in story_chunks
            if keywords
            and all(
                _contains_phrase(
                    _normalize_for_match(chunk.text),
                    _normalize_for_match(keyword),
                )
                for keyword in keywords
            )
        ]
        if not relevant:
            relevant = [
                chunk
                for chunk in story_chunks
                if any(
                    _contains_phrase(
                        _normalize_for_match(chunk.text),
                        _normalize_for_match(keyword),
                    )
                    for keyword in keywords
                )
            ]
        if not relevant:
            relevant = list(story_chunks)
        combined_text = " ".join(chunk.text for chunk in relevant)
        overlap = _overlap_stats(str(entry["question"]), combined_text)
        first = relevant[0]
        items.append(
            {
                "question": str(entry["question"]),
                "relevant_chunk_ids": [c.chunk_id for c in relevant],
                "answer": str(entry.get("answer", "")),
                "answer_keywords": keywords,
                "doc_id": first.doc_id,
                "category": first.category,
                "story_id": first.story_id,
                "question_type": "paraphrased",
                **overlap,
            }
        )
        used_chunk_ids.update(c.chunk_id for c in story_chunks)
    if len(items) < num_questions:
        items.extend(
            _fallback_paraphrased_questions(
                chunks,
                num_questions - len(items),
                seed=seed,
                exclude_chunk_ids=used_chunk_ids,
            )
        )
    return items[:num_questions]


# --- retrieval evaluation --------------------------------------------------


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round(fraction * (len(ordered) - 1)))),
    )
    return float(ordered[index])


def evaluate_retrieval(
    index: ChunkIndex,
    qa_set: list[dict[str, Any]],
    methods: tuple[str, ...] = _METHODS,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Evaluate retrieval methods with recall@k, MRR, nDCG@k, and latency."""
    n = len(qa_set)
    if n == 0:
        return {
            "n": 0,
            "top_k": int(top_k),
            "methods": {
                method: {
                    "recall_at_k": 0.0,
                    "mrr": 0.0,
                    "ndcg_at_k": 0.0,
                    "latency_ms": 0.0,
                    "latency_p50_ms": 0.0,
                    "latency_p95_ms": 0.0,
                }
                for method in methods
            },
        }
    for method in methods:
        _search_method(index, method, "warm up query", top_k)
    metric_sums = {
        method: {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
        for method in methods
    }
    latencies: dict[str, list[float]] = {method: [] for method in methods}
    for qa in qa_set:
        question = qa["question"]
        relevant_ids = qa["relevant_chunk_ids"]
        for method in methods:
            start = time.perf_counter()
            results = _search_method(index, method, question, top_k)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies[method].append(float(elapsed_ms))
            ranked_ids = [result.doc_id for result in results]
            metrics = retrieval_metrics(ranked_ids, relevant_ids, k=top_k)
            for key in metric_sums[method]:
                metric_sums[method][key] += float(metrics[key])
    output: dict[str, Any] = {"n": int(n), "top_k": int(top_k), "methods": {}}
    for method in methods:
        values = latencies[method]
        output["methods"][method] = {
            "recall_at_k": metric_sums[method]["recall_at_k"] / n,
            "mrr": metric_sums[method]["mrr"] / n,
            "ndcg_at_k": metric_sums[method]["ndcg_at_k"] / n,
            "latency_ms": float(sum(values) / len(values)) if values else 0.0,
            "latency_p50_ms": _percentile(values, 0.5),
            "latency_p95_ms": _percentile(values, 0.95),
        }
    return output


def evaluate_metadata_filter(
    index: ChunkIndex,
    qa_set: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Check metadata-filtered retrieval quality and filter compliance."""
    categories = sorted({chunk.category for chunk in index.store.chunks})
    if not qa_set or not categories:
        return {
            "n_queries": 0,
            "top_k": int(top_k),
            "categories": categories,
            "filtered_recall_at_k": 0.0,
            "unfiltered_recall_at_k": 0.0,
            "filter_compliance": 0.0,
            "negative_control_recall_at_k": 0.0,
            "negative_control_compliance": 0.0,
            "list_filter_compliance": 0.0,
        }
    filtered_recalls: list[float] = []
    unfiltered_recalls: list[float] = []
    compliance: list[float] = []
    negative_recalls: list[float] = []
    negative_compliance: list[float] = []
    list_compliance: list[float] = []
    for qa in qa_set:
        question = qa["question"]
        relevant_ids = qa["relevant_chunk_ids"]
        category = qa.get("category") or ""
        if not category:
            chunk = index.store.get(relevant_ids[0]) if relevant_ids else None
            category = chunk.category if chunk is not None else categories[0]
        filtered = index.search(
            question, k=top_k, metadata_filter={"category": category}
        )
        filtered_ids = [result.doc_id for result in filtered]
        filtered_recalls.append(
            retrieval_metrics(filtered_ids, relevant_ids, k=top_k)[
                "recall_at_k"
            ]
        )
        compliance.append(
            1.0
            if all(
                index.store.get(result.doc_id) is not None
                and index.store.get(result.doc_id).category == category
                for result in filtered
            )
            else 0.0
        )
        unfiltered = index.search(question, k=top_k)
        unfiltered_recalls.append(
            retrieval_metrics(
                [result.doc_id for result in unfiltered],
                relevant_ids,
                k=top_k,
            )["recall_at_k"]
        )
        other_categories = [c for c in categories if c != category]
        if other_categories:
            negative_category = other_categories[
                categories.index(category) % len(other_categories)
            ]
            negative = index.search(
                question,
                k=top_k,
                metadata_filter={"category": negative_category},
            )
            negative_ids = [result.doc_id for result in negative]
            negative_recalls.append(
                retrieval_metrics(negative_ids, relevant_ids, k=top_k)[
                    "recall_at_k"
                ]
            )
            negative_compliance.append(
                1.0
                if all(
                    index.store.get(result.doc_id) is not None
                    and index.store.get(result.doc_id).category
                    == negative_category
                    for result in negative
                )
                else 0.0
            )
            listed = index.search(
                question,
                k=top_k,
                metadata_filter={
                    "category": [category, negative_category]
                },
            )
            list_compliance.append(
                1.0
                if all(
                    index.store.get(result.doc_id) is not None
                    and index.store.get(result.doc_id).category
                    in {category, negative_category}
                    for result in listed
                )
                else 0.0
            )
    n = len(qa_set)
    return {
        "n_queries": int(n),
        "top_k": int(top_k),
        "categories": categories,
        "filtered_recall_at_k": float(sum(filtered_recalls) / n),
        "unfiltered_recall_at_k": float(sum(unfiltered_recalls) / n),
        "filter_compliance": float(sum(compliance) / n),
        "negative_control_recall_at_k": (
            float(sum(negative_recalls) / len(negative_recalls))
            if negative_recalls
            else 0.0
        ),
        "negative_control_compliance": (
            float(sum(negative_compliance) / len(negative_compliance))
            if negative_compliance
            else 0.0
        ),
        "list_filter_compliance": (
            float(sum(list_compliance) / len(list_compliance))
            if list_compliance
            else 0.0
        ),
    }


# --- extractive answering and answer scoring -------------------------------


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return float(1.0 / (1.0 + math.exp(-value)))
    exp_value = math.exp(value)
    return float(exp_value / (1.0 + exp_value))


def extractive_answer(
    question: str,
    contexts: list[str],
    embedder: Any | None = None,
    reranker: Any | None = None,
) -> str:
    """Pick the best answer sentence across the retrieved contexts.

    Sentences are scored by cross-encoder relevance (when a cross-encoder
    reranker is supplied), embedding similarity to the question, content-word
    overlap, and an exact-phrase bonus for ``Which passage mentions ...?``
    questions. With a cross-encoder the score is ``0.5 * sigmoid(logit) +
    0.25 * embedding + 0.25 * lexical``; without one it is ``0.7 * embedding
    + 0.3 * lexical`` (or lexical only when no embedder is supplied).
    """
    if not contexts:
        return ""
    candidates: list[tuple[int, str]] = []
    for context_index, context in enumerate(contexts):
        text = str(context).strip()
        if not text:
            continue
        sentences = _sentences(text)
        if not sentences:
            sentences = [text]
        for sentence in sentences:
            candidates.append((context_index, sentence))
    if not candidates:
        return ""
    sentences = [sentence for _, sentence in candidates]
    question_terms = set(_content_words(question))
    phrase_norm = _normalize_for_match(_extract_mentions_phrase(question))
    similarities = [0.0] * len(sentences)
    if embedder is not None:
        try:
            vectors = np.asarray(
                embedder.embed([question] + sentences), dtype=np.float32
            )
            if vectors.ndim == 2 and vectors.shape[0] == len(sentences) + 1:
                q_vec = vectors[0]
                q_norm = float(np.linalg.norm(q_vec))
                for index, row in enumerate(vectors[1:]):
                    norm = float(np.linalg.norm(row))
                    if q_norm > 0.0 and norm > 0.0:
                        similarities[index] = float(
                            np.dot(q_vec, row) / (q_norm * norm)
                        )
        except Exception:
            similarities = [0.0] * len(sentences)
    cross_encoder_scores: list[float] | None = None
    if reranker is not None:
        try:
            if reranker.backend == "cross_encoder":
                ranked = reranker.rerank(
                    question,
                    [
                        SearchResult(str(index), 0.0, sentence)
                        for index, sentence in enumerate(sentences)
                    ],
                )
                if reranker.backend == "cross_encoder" and ranked:
                    score_map = {
                        int(result.doc_id): float(result.score)
                        for result in ranked
                    }
                    cross_encoder_scores = [
                        _sigmoid(score_map.get(index, -10.0))
                        for index in range(len(sentences))
                    ]
        except Exception:
            cross_encoder_scores = None
    best_sentence = sentences[0]
    best_score = -1e9
    for index, (context_index, sentence) in enumerate(candidates):
        vocab = set(_tokenize(sentence))
        lexical = (
            len(question_terms & vocab) / len(question_terms)
            if question_terms
            else 0.0
        )
        if cross_encoder_scores is not None:
            score = (
                0.5 * cross_encoder_scores[index]
                + 0.25 * similarities[index]
                + 0.25 * lexical
            )
        elif embedder is not None:
            score = 0.7 * similarities[index] + 0.3 * lexical
        else:
            score = lexical
        if phrase_norm and _contains_phrase(
            _normalize_for_match(sentence), phrase_norm
        ):
            score += 10.0
        score -= 0.02 * context_index
        if score > best_score:
            best_score = score
            best_sentence = sentence
    return best_sentence


def answer_correct(item: dict[str, Any], answer: str) -> bool:
    """Check whether ``answer`` contains the gold answer or its keywords."""
    if item.get("question_type") == "unanswerable":
        return False
    normalized = _normalize_for_match(answer)
    if not normalized:
        return False
    keywords = [
        str(keyword) for keyword in item.get("answer_keywords", []) if keyword
    ]
    if keywords:
        return all(
            _contains_phrase(normalized, _normalize_for_match(keyword))
            for keyword in keywords
        )
    gold = _normalize_for_match(item.get("answer", ""))
    return bool(gold) and _contains_phrase(normalized, gold)


def _token_f1(prediction: str, gold: str) -> float:
    pred_tokens = _tokenize(prediction)
    gold_tokens = _tokenize(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    common = sum((pred_counts & gold_counts).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return float(2.0 * precision * recall / (precision + recall))


def _score_predictions(
    qa_set: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    n = len(qa_set)
    exact = 0
    correct = 0
    f1_sum = 0.0
    rows: list[dict[str, Any]] = []
    for item, prediction in zip(qa_set, predictions):
        gold = str(item.get("answer", ""))
        pred_norm = _normalize_for_match(prediction)
        gold_norm = _normalize_for_match(gold)
        is_exact = bool(pred_norm) and pred_norm == gold_norm
        is_correct = answer_correct(item, prediction)
        f1 = _token_f1(prediction, gold)
        exact += int(is_exact)
        correct += int(is_correct)
        f1_sum += f1
        rows.append(
            {
                "question": item["question"],
                "gold": gold,
                "prediction": prediction,
                "correct": bool(is_correct),
                "exact_match": bool(is_exact),
                "token_f1": float(f1),
            }
        )
    return {
        "n": int(n),
        "accuracy": float(correct / n) if n else 0.0,
        "exact_match": float(exact / n) if n else 0.0,
        "token_f1": float(f1_sum / n) if n else 0.0,
        "predictions": rows,
    }


# --- RAG vs fine-tuning ----------------------------------------------------


def _trim_phrase(phrase: str, max_words: int = 6) -> str:
    phrase = str(phrase).strip().strip("\"'“”‘’")
    words = _WORD_RE.findall(phrase)
    cut_words = {
        "in",
        "on",
        "at",
        "with",
        "from",
        "that",
        "because",
        "but",
        "when",
        "while",
        "so",
        "every",
        "all",
    }
    clause_verbs = {
        "began",
        "started",
        "went",
        "ran",
        "said",
        "told",
        "asked",
        "played",
        "smiled",
        "looked",
        "decided",
        "wanted",
        "loved",
        "liked",
        "found",
        "saw",
        "made",
        "built",
        "ate",
        "shared",
        "helped",
        "felt",
        "became",
        "opened",
        "picked",
        "grabbed",
        "held",
        "carried",
        "wore",
        "bought",
        "put",
        "took",
        "got",
        "jumped",
        "laughed",
        "cried",
        "flew",
        "sang",
        "danced",
        "sat",
        "stood",
        "walked",
        "turned",
        "replied",
        "nodded",
        "thanked",
        "let",
    }
    kept: list[str] = []
    for index, word in enumerate(words):
        core = _clean_word(word).lower()
        if core in cut_words and index >= 2:
            break
        if core == "to" and index >= 3:
            break
        if core == "and" and index >= 2 and index + 1 < len(words):
            next_core = _clean_word(words[index + 1]).lower()
            if next_core in clause_verbs:
                break
        kept.append(word)
        if len(kept) >= max_words:
            break
    result = " ".join(kept).strip(" ,;:")
    return result or " ".join(words[:max_words])


def _keywords_from_phrase(phrase: str, limit: int = 3) -> list[str]:
    keywords = list(dict.fromkeys(_content_words(phrase)))
    if not keywords:
        keywords = list(dict.fromkeys(_tokenize(phrase)))
    return keywords[:limit]


_NON_NAMES = frozenset(
    {
        "a",
        "after",
        "an",
        "and",
        "as",
        "at",
        "before",
        "but",
        "can",
        "come",
        "dad",
        "do",
        "during",
        "every",
        "father",
        "finally",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "it",
        "later",
        "let",
        "look",
        "mom",
        "mother",
        "monday",
        "once",
        "one",
        "on",
        "or",
        "she",
        "so",
        "suddenly",
        "saturday",
        "sunday",
        "that",
        "the",
        "their",
        "then",
        "there",
        "they",
        "this",
        "thursday",
        "today",
        "tomorrow",
        "tuesday",
        "we",
        "wednesday",
        "what",
        "when",
        "while",
        "why",
        "wow",
        "yesterday",
        "you",
    }
)

_NAME_VERBS = (
    "was|were|had|liked|loved|went|said|is|are|wanted|found|saw|ran|"
    "played|smiled|looked|decided|opened|asked|told|gave|made|built|ate|"
    "shared|helped|felt|became|started|zipped|noticed|entered|met|chased|"
    "sailed|baked|painted|danced|sang|flew|jumped|swam|sat|stood|walked|"
    "turned|replied|nodded|thanked|knew|thought|tried|put|took|got|"
    "laughed|cried"
)
_PAIR_NAME_RE = re.compile(r"\b([A-Z][a-z]+)\s+and\s+([A-Z][a-z]+)\b")
_VERB_NAME_RE = re.compile(rf"\b([A-Z][a-z]+)\s+(?:{_NAME_VERBS})\b")

_BASE_VERB = {
    "found": "find",
    "noticed": "notice",
    "saw": "see",
    "picked": "pick",
    "opened": "open",
    "grabbed": "grab",
    "held": "hold",
    "carried": "carry",
    "wore": "wear",
    "made": "make",
    "built": "build",
    "bought": "buy",
    "ate": "eat",
    "drank": "drink",
}


def _extract_subject(story: str) -> tuple[str, bool, str]:
    name_match = _NAME_RE.search(story)
    if name_match:
        name = name_match.group(1)
        return name, True, name
    pair_match = _PAIR_NAME_RE.search(story)
    if pair_match and pair_match.group(1).lower() not in _NON_NAMES:
        name = pair_match.group(1)
        return name, True, name
    verb_match = _VERB_NAME_RE.search(story)
    if verb_match and verb_match.group(1).lower() not in _NON_NAMES:
        name = verb_match.group(1)
        return name, True, name
    role_match = _ROLE_RE.search(story)
    if role_match:
        modifier = (role_match.group(1) or "").strip()
        noun = role_match.group(2).lower()
        phrase = f"the {modifier} {noun}".replace("  ", " ").strip()
        return phrase, False, noun
    return "the main character", False, "character"


def _cue_sentence(sentences: list[str], subject_token: str) -> str:
    token = subject_token.lower()
    for sentence in sentences:
        if len(sentence.split()) >= 5 and token not in sentence.lower():
            return " ".join(sentence.split()[:12])
    if sentences:
        cue = " ".join(sentences[0].split()[:12])
        return re.sub(re.escape(subject_token), "someone", cue, flags=re.I)
    return ""


def build_qa_training_pairs(
    stories: list[str],
    max_pairs_per_story: int = 3,
) -> list[dict[str, Any]]:
    """Extract short-answer QA pairs from stories for LoRA fine-tuning."""
    pairs: list[dict[str, Any]] = []
    for index, story in enumerate(stories, start=1):
        story_id = f"story_{index:03d}"
        sentences = _sentences(story)
        if not sentences:
            continue
        subject, is_name, subject_token = _extract_subject(story)
        cue = _cue_sentence(sentences, subject_token)
        story_pairs: list[dict[str, Any]] = []
        if is_name:
            story_pairs.append(
                {
                    "question": (
                        f"In the story that begins '{cue}', what is the "
                        "character's name?"
                    ),
                    "answer": subject,
                    "answer_keywords": [subject.lower()],
                }
            )
        else:
            story_pairs.append(
                {
                    "question": (
                        f"In the story that begins '{cue}', what kind of "
                        "character is the main character?"
                    ),
                    "answer": subject_token,
                    "answer_keywords": [subject_token.lower()],
                }
            )
        subject_sentences = [
            sentence
            for sentence in sentences
            if subject_token.lower() in sentence.lower()
        ]
        want_pattern = re.compile(
            r"\b(wanted|wished|hoped|decided|liked|loved)\s+to\s+"
            r"([^.,!?;]+)",
            re.IGNORECASE,
        )
        find_pattern = re.compile(
            r"\b(found|noticed|saw|picked|opened|grabbed|held|carried|"
            r"wore|made|built|bought)\s+"
            r"((?:a|an|the|his|her|their)\s+[^.,!?;]+)",
            re.IGNORECASE,
        )
        eat_pattern = re.compile(
            r"\b(eat|ate|drink|drank)\s+"
            r"((?:a|an|the)?\s*[^.,!?;]+)",
            re.IGNORECASE,
        )
        for sentence in subject_sentences:
            subject_pos = sentence.lower().find(subject_token.lower())
            for match in want_pattern.finditer(sentence):
                if subject_pos < 0 or subject_pos > match.start():
                    continue
                verb = match.group(1).lower()
                phrase = _trim_phrase(match.group(2))
                if not phrase:
                    continue
                if verb in {"wanted", "wished", "hoped"}:
                    action = "want to do"
                elif verb == "decided":
                    action = "decide to do"
                else:
                    action = "love to do"
                story_pairs.append(
                    {
                        "question": (
                            f"In the story about {subject}, what did "
                            f"{subject} {action}?"
                        ),
                        "answer": phrase,
                        "answer_keywords": _keywords_from_phrase(phrase),
                    }
                )
            for match in find_pattern.finditer(sentence):
                if subject_pos < 0 or subject_pos > match.start():
                    continue
                verb = match.group(1).lower()
                phrase = _trim_phrase(match.group(2))
                if not phrase or phrase.lower().startswith(
                    ("that ", "if ", "how ")
                ):
                    continue
                base_verb = _BASE_VERB.get(verb, verb)
                story_pairs.append(
                    {
                        "question": (
                            f"In the story about {subject}, what did "
                            f"{subject} {base_verb}?"
                        ),
                        "answer": phrase,
                        "answer_keywords": _keywords_from_phrase(phrase),
                    }
                )
            for match in eat_pattern.finditer(sentence):
                if subject_pos < 0 or subject_pos > match.start():
                    continue
                verb = match.group(1).lower()
                phrase = _trim_phrase(match.group(2))
                if not phrase:
                    continue
                action = "eat" if verb in {"eat", "ate"} else "drink"
                story_pairs.append(
                    {
                        "question": (
                            f"In the story about {subject}, what did "
                            f"{subject} {action}?"
                        ),
                        "answer": phrase,
                        "answer_keywords": _keywords_from_phrase(phrase),
                    }
                )
        seen: set[str] = set()
        kept: list[dict[str, Any]] = []
        for pair in story_pairs:
            key = pair["question"].lower()
            if key in seen:
                continue
            seen.add(key)
            pair = dict(pair)
            pair["story_id"] = story_id
            kept.append(pair)
            if len(kept) >= max_pairs_per_story:
                break
        pairs.extend(kept)
    return pairs


def _fit_prompt_ids(
    tokenizer: Any,
    prompt: str,
    max_prompt_tokens: int,
) -> list[int]:
    ids = tokenizer.encode(prompt)
    if len(ids) > max_prompt_tokens:
        ids = ids[: max(1, max_prompt_tokens)]
    return [int(token) for token in ids]


def _build_rag_prompt_ids(
    tokenizer: Any,
    context: str,
    question: str,
    max_prompt_tokens: int,
) -> list[int]:
    suffix = f"\nQuestion: {question}\nAnswer:"
    suffix_ids = [int(token) for token in tokenizer.encode(suffix)]
    budget = max_prompt_tokens - len(suffix_ids)
    if budget <= 0:
        return suffix_ids[: max(1, max_prompt_tokens)]
    context_ids = [int(token) for token in tokenizer.encode(context)]
    if len(context_ids) > budget:
        context_ids = context_ids[:budget]
    return context_ids + suffix_ids


def _eos_id(tokenizer: Any) -> int | None:
    special_to_id = getattr(tokenizer, "special_to_id", None)
    if isinstance(special_to_id, dict):
        return special_to_id.get("<|endoftext|>")
    return None


def evaluate_closed_book(
    model: Any,
    tokenizer: Any,
    qa_set: list[dict[str, Any]],
    block_size: int = 128,
    device: str | Any = "cpu",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Greedy closed-book QA accuracy for the tiny model."""
    if not qa_set:
        return {
            "n": 0,
            "accuracy": 0.0,
            "exact_match": 0.0,
            "token_f1": 0.0,
            "predictions": [],
        }
    max_prompt_tokens = max(1, block_size - max_new_tokens)
    prompt_ids = [
        _fit_prompt_ids(
            tokenizer,
            f"Question: {item['question']}\nAnswer:",
            max_prompt_tokens,
        )
        for item in qa_set
    ]
    predictions: list[str] = []
    eos = _eos_id(tokenizer)
    for start in range(0, len(prompt_ids), max(1, batch_size)):
        batch = prompt_ids[start : start + max(1, batch_size)]
        generated = batched_greedy_generate(
            model,
            batch,
            max_new_tokens=max_new_tokens,
            eos_id=eos,
            block_size=block_size,
            device=device,
        )
        for ids in generated:
            predictions.append(tokenizer.decode(ids).strip())
    return _score_predictions(qa_set, predictions)


def evaluate_rag(
    index: ChunkIndex,
    qa_set: list[dict[str, Any]],
    model: Any | None = None,
    tokenizer: Any | None = None,
    block_size: int = 128,
    device: str | Any = "cpu",
    top_k: int = DEFAULT_TOP_K,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    method: str = "hybrid_rerank",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate retrieval + extractive stub and retrieval + tiny model."""
    if not qa_set:
        return {
            "n": 0,
            "top_k": int(top_k),
            "method": method,
            "retrieval_hit_rate": 0.0,
            "rag_extractive": {
                "n": 0,
                "accuracy": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.0,
                "predictions": [],
            },
            "rag_tiny_model": None,
        }
    retrieved: list[list[SearchResult]] = []
    hits = 0
    for item in qa_set:
        results = _search_method(index, method, item["question"], top_k)
        retrieved.append(results)
        relevant = set(item.get("relevant_chunk_ids", []))
        if any(result.doc_id in relevant for result in results):
            hits += 1
    extractive_predictions = [
        extractive_answer(
            item["question"],
            [result.text for result in results],
            embedder=index.embedder,
            reranker=index.reranker,
        )
        for item, results in zip(qa_set, retrieved)
    ]
    extractive = _score_predictions(qa_set, extractive_predictions)
    tiny_model: dict[str, Any] | None = None
    if model is not None and tokenizer is not None:
        max_prompt_tokens = max(1, block_size - max_new_tokens)
        prompt_ids = [
            _build_rag_prompt_ids(
                tokenizer,
                results[0].text if results else "",
                item["question"],
                max_prompt_tokens,
            )
            for item, results in zip(qa_set, retrieved)
        ]
        predictions: list[str] = []
        eos = _eos_id(tokenizer)
        for start in range(0, len(prompt_ids), max(1, batch_size)):
            batch = prompt_ids[start : start + max(1, batch_size)]
            generated = batched_greedy_generate(
                model,
                batch,
                max_new_tokens=max_new_tokens,
                eos_id=eos,
                block_size=block_size,
                device=device,
            )
            for ids in generated:
                predictions.append(tokenizer.decode(ids).strip())
        tiny_model = _score_predictions(qa_set, predictions)
    return {
        "n": len(qa_set),
        "top_k": int(top_k),
        "method": method,
        "retrieval_hit_rate": float(hits / len(qa_set)),
        "rag_extractive": extractive,
        "rag_tiny_model": tiny_model,
    }


def _lr_at_step(step: int, steps: int, lr: float) -> float:
    warmup_steps = max(1, steps // 10)
    min_lr = 0.1 * lr
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_lora_examples(
    train_pairs: list[dict[str, Any]],
    tokenizer: Any,
    block_size: int,
) -> list[dict[str, Any]]:
    eos = "<|endoftext|>"
    examples: list[dict[str, Any]] = []
    for pair in train_pairs:
        prompt = f"Question: {pair['question']}\nAnswer:"
        target = f" {pair['answer']}{eos}"
        prompt_ids = [int(token) for token in tokenizer.encode(prompt)]
        target_ids = [int(token) for token in tokenizer.encode(target)]
        if not target_ids:
            continue
        if len(prompt_ids) + len(target_ids) > block_size:
            budget = block_size - len(target_ids)
            if budget <= 0:
                continue
            prompt_ids = prompt_ids[:budget]
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        examples.append(
            {
                "prompt": prompt,
                "answer": pair["answer"],
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "input_ids": input_ids,
                "labels": labels,
            }
        )
    return examples


def finetune_qa_lora(
    base_checkpoint: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    train_pairs: list[dict[str, Any]] | None = None,
    eval_qa: list[dict[str, Any]] | None = None,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: float = DEFAULT_LORA_ALPHA,
    lora_dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
    lr: float = DEFAULT_LORA_LR,
    weight_decay: float = 0.0,
    steps: int = DEFAULT_LORA_STEPS,
    batch_size: int = DEFAULT_LORA_BATCH_SIZE,
    eval_interval: int = 50,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int = DEFAULT_SEED,
    device: str | Any = "auto",
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict[str, Any], Any]:
    """LoRA fine-tune the tiny model on QA pairs and evaluate closed-book.

    Returns ``(results, trained_model)``. The base model is evaluated before
    LoRA is applied; the returned model has the best adapter state loaded.
    """
    import torch
    import torch.nn.functional as F

    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not train_pairs:
        raise ValueError("train_pairs must not be empty")
    if not eval_qa:
        raise ValueError("eval_qa must not be empty")
    resolved_device = resolve_device(device) if isinstance(device, str) else device
    if model is None:
        model, _ = load_model(base_checkpoint, resolved_device)
    if tokenizer is None:
        tokenizer = BPETokenizer.load(tokenizer_path)
    block_size = int(model.cfg.block_size)
    examples = _build_lora_examples(train_pairs, tokenizer, block_size)
    if not examples:
        raise ValueError("no QA examples fit within block_size")

    base_eval = evaluate_closed_book(
        model,
        tokenizer,
        eval_qa,
        block_size=block_size,
        device=resolved_device,
        max_new_tokens=max_new_tokens,
    )

    set_seed(seed)
    model = apply_lora(
        model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(target_modules),
    )
    total_params = int(sum(param.numel() for param in model.parameters()))
    trainable_params = int(count_trainable_params(model))
    lora_params = lora_parameters(model)
    optimizer = torch.optim.AdamW(
        lora_params, lr=lr, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    order_pos = 0

    def sample_batch() -> list[dict[str, Any]]:
        nonlocal order, order_pos
        chosen: list[int] = []
        while len(chosen) < batch_size:
            if order_pos >= len(order):
                order = torch.randperm(
                    len(examples), generator=generator
                ).tolist()
                order_pos = 0
            take = min(batch_size - len(chosen), len(order) - order_pos)
            chosen.extend(order[order_pos : order_pos + take])
            order_pos += take
        return [examples[index] for index in chosen]

    def make_batch(
        batch: list[dict[str, Any]],
    ) -> tuple[Any, Any]:
        max_len = max(
            max(len(example["input_ids"]), len(example["labels"]))
            for example in batch
        )
        x = torch.zeros(
            (len(batch), max_len), dtype=torch.long, device=resolved_device
        )
        y = torch.full(
            (len(batch), max_len),
            -100,
            dtype=torch.long,
            device=resolved_device,
        )
        for row, example in enumerate(batch):
            ids = example["input_ids"]
            labels = example["labels"]
            x[row, : len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=resolved_device
            )
            y[row, : len(labels)] = torch.tensor(
                labels, dtype=torch.long, device=resolved_device
            )
        return x, y

    def adapter_state() -> dict[str, Any]:
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    curve: list[dict[str, Any]] = [
        {
            "step": 0,
            "eval_accuracy": float(base_eval["accuracy"]),
            "eval_exact_match": float(base_eval["exact_match"]),
            "eval_token_f1": float(base_eval["token_f1"]),
            "train_loss": None,
        }
    ]
    best_accuracy = -1.0
    best_f1 = -1.0
    best_step = 0
    best_state: dict[str, Any] | None = None
    running_loss = 0.0
    running_count = 0
    model.train()
    for step in range(steps):
        step_lr = _lr_at_step(step, steps, lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        batch = sample_batch()
        x, y = make_batch(batch)
        logits, _ = model(x)
        vocab_size = logits.size(-1)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            y[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        running_loss += float(loss.detach().item())
        running_count += 1
        step_num = step + 1
        if (eval_interval > 0 and step_num % eval_interval == 0) or (
            step_num == steps
        ):
            eval_result = evaluate_closed_book(
                model,
                tokenizer,
                eval_qa,
                block_size=block_size,
                device=resolved_device,
                max_new_tokens=max_new_tokens,
            )
            model.train()
            train_loss = (
                running_loss / running_count if running_count > 0 else None
            )
            running_loss = 0.0
            running_count = 0
            curve.append(
                {
                    "step": int(step_num),
                    "eval_accuracy": float(eval_result["accuracy"]),
                    "eval_exact_match": float(eval_result["exact_match"]),
                    "eval_token_f1": float(eval_result["token_f1"]),
                    "train_loss": (
                        float(train_loss) if train_loss is not None else None
                    ),
                }
            )
            improved = (
                best_state is None
                or eval_result["accuracy"] > best_accuracy
                or (
                    eval_result["accuracy"] == best_accuracy
                    and eval_result["token_f1"] > best_f1
                )
            )
            if improved:
                best_accuracy = float(eval_result["accuracy"])
                best_f1 = float(eval_result["token_f1"])
                best_step = int(step_num)
                best_state = adapter_state()

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    lora_eval = evaluate_closed_book(
        model,
        tokenizer,
        eval_qa,
        block_size=block_size,
        device=resolved_device,
        max_new_tokens=max_new_tokens,
    )
    samples: list[dict[str, Any]] = []
    for index in range(min(8, len(eval_qa))):
        base_row = base_eval["predictions"][index]
        lora_row = lora_eval["predictions"][index]
        samples.append(
            {
                "question": eval_qa[index]["question"],
                "gold": eval_qa[index].get("answer", ""),
                "base_prediction": base_row["prediction"],
                "lora_prediction": lora_row["prediction"],
                "base_correct": base_row["correct"],
                "lora_correct": lora_row["correct"],
            }
        )
    results = {
        "config": {
            "base_checkpoint": str(base_checkpoint),
            "tokenizer": str(tokenizer_path),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": [str(module) for module in target_modules],
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_interval": int(eval_interval),
            "max_new_tokens": int(max_new_tokens),
            "seed": int(seed),
            "device": str(resolved_device),
            "block_size": block_size,
            "n_train_pairs": len(train_pairs),
            "n_train_examples": len(examples),
            "n_eval": len(eval_qa),
        },
        "model": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_fraction": (
                float(trainable_params / total_params)
                if total_params
                else 0.0
            ),
        },
        "base": {
            key: base_eval[key]
            for key in ("n", "accuracy", "exact_match", "token_f1")
        },
        "lora": {
            "best_step": int(best_step),
            **{
                key: lora_eval[key]
                for key in ("n", "accuracy", "exact_match", "token_f1")
            },
        },
        "comparison": {
            "accuracy_delta": float(
                lora_eval["accuracy"] - base_eval["accuracy"]
            ),
            "exact_match_delta": float(
                lora_eval["exact_match"] - base_eval["exact_match"]
            ),
            "token_f1_delta": float(
                lora_eval["token_f1"] - base_eval["token_f1"]
            ),
        },
        "curve": curve,
        "samples": samples,
    }
    return results, model


# --- orchestration ---------------------------------------------------------


def _best_method(retrieval: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    methods = retrieval["methods"]
    order = ("hybrid_rerank", "hybrid_rrf", "dense", "bm25")
    best = order[0]
    best_key: tuple[float, float, float] | None = None
    for method in order:
        if method not in methods:
            continue
        metrics = methods[method]
        key = (
            float(metrics["recall_at_k"]),
            float(metrics["mrr"]),
            float(metrics["ndcg_at_k"]),
        )
        if best_key is None or key > best_key:
            best_key = key
            best = method
    return best, methods[best]


def _strip_predictions(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key != "predictions"
    }


def run_rag_advanced(
    corpus_source: str | Path = DEFAULT_CORPUS_SOURCE,
    num_pdfs: int = DEFAULT_NUM_PDFS,
    pdf_dir: str | Path | None = None,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    top_k: int = DEFAULT_TOP_K,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    seed: int = DEFAULT_SEED,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    device: str = "auto",
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    lora_steps: int = DEFAULT_LORA_STEPS,
    lora_batch_size: int = DEFAULT_LORA_BATCH_SIZE,
    lora_lr: float = DEFAULT_LORA_LR,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: float = DEFAULT_LORA_ALPHA,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    results_path: str | Path | None = DEFAULT_RESULTS,
    use_models: bool = True,
    skip_finetune: bool = False,
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run the full Phase 9 RAG fundamentals evaluation and write JSON."""
    with _offline_mode(not use_models):
        source = Path(corpus_source)
        if not source.exists():
            raise FileNotFoundError(f"story corpus not found: {source}")
        stories = split_stories(
            source.read_text(encoding="utf-8"), min_words=20
        )[: max(0, int(num_pdfs))]
        chunks, pdf_stats = build_pdf_chunk_corpus(
            stories,
            pdf_dir=pdf_dir,
            chunk_tokens=chunk_tokens,
            overlap_ratio=overlap_ratio,
        )
        embedder = Embedder(model_id=embedding_model, device=device)
        reranker = Reranker(model_id=reranker_model, device=device)
        index = ChunkIndex(
            chunks,
            embedder=embedder,
            reranker=reranker,
            top_k=top_k,
            rrf_k=60,
        )
        phrase_qa = build_phrase_qa_set(
            chunks, num_questions=num_questions, seed=seed
        )
        paraphrased_qa = build_paraphrased_qa_set(
            chunks, num_questions=num_questions, seed=seed
        )
        phrase_retrieval = evaluate_retrieval(
            index, phrase_qa, top_k=top_k
        )
        paraphrased_retrieval = evaluate_retrieval(
            index, paraphrased_qa, top_k=top_k
        )
        metadata_eval = evaluate_metadata_filter(
            index, paraphrased_qa, top_k=top_k
        )
        phrase_best, phrase_best_metrics = _best_method(phrase_retrieval)
        para_best, para_best_metrics = _best_method(paraphrased_retrieval)
        phrase_overlap = (
            float(
                sum(
                    float(item.get("content_word_overlap", 0.0))
                    for item in phrase_qa
                )
                / len(phrase_qa)
            )
            if phrase_qa
            else 0.0
        )
        para_overlap = (
            float(
                sum(
                    float(item.get("content_word_overlap", 0.0))
                    for item in paraphrased_qa
                )
                / len(paraphrased_qa)
            )
            if paraphrased_qa
            else 0.0
        )
        rag_vs_finetune: dict[str, Any]
        if skip_finetune:
            rag_vs_finetune = {
                "skipped": True,
                "reason": "skip_finetune requested",
            }
        elif not paraphrased_qa or not chunks:
            rag_vs_finetune = {
                "skipped": True,
                "reason": "no held-out questions or chunks",
            }
        else:
            held_out_story_ids = sorted(
                {
                    item["story_id"]
                    for item in paraphrased_qa
                    if item.get("story_id")
                }
            )
            if held_out_story_ids:
                train_stories = [
                    story
                    for index_num, story in enumerate(stories, start=1)
                    if f"story_{index_num:03d}" not in held_out_story_ids
                ]
            else:
                split = max(1, int(round(len(stories) * 0.6)))
                train_stories = stories[:split]
                held_out_story_ids = [
                    f"story_{index_num:03d}"
                    for index_num in range(split + 1, len(stories) + 1)
                ]
            train_pairs = build_qa_training_pairs(
                train_stories, max_pairs_per_story=3
            )
            try:
                resolved_device = resolve_device(device)
                if model is None:
                    model, _ = load_model(checkpoint, resolved_device)
                if tokenizer is None:
                    tokenizer = BPETokenizer.load(tokenizer_path)
                block_size = int(model.cfg.block_size)
                base_closed = evaluate_closed_book(
                    model,
                    tokenizer,
                    paraphrased_qa,
                    block_size=block_size,
                    device=resolved_device,
                    max_new_tokens=max_new_tokens,
                )
                rag_base = evaluate_rag(
                    index,
                    paraphrased_qa,
                    model=model,
                    tokenizer=tokenizer,
                    block_size=block_size,
                    device=resolved_device,
                    top_k=top_k,
                    max_new_tokens=max_new_tokens,
                    method=para_best,
                )
                lora_results, lora_model = finetune_qa_lora(
                    base_checkpoint=checkpoint,
                    tokenizer_path=tokenizer_path,
                    train_pairs=train_pairs,
                    eval_qa=paraphrased_qa,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    lr=lora_lr,
                    steps=lora_steps,
                    batch_size=lora_batch_size,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    device=resolved_device,
                    model=model,
                    tokenizer=tokenizer,
                )
                rag_lora = evaluate_rag(
                    index,
                    paraphrased_qa,
                    model=lora_model,
                    tokenizer=tokenizer,
                    block_size=block_size,
                    device=resolved_device,
                    top_k=top_k,
                    max_new_tokens=max_new_tokens,
                    method=para_best,
                )
                rag_vs_finetune = {
                    "n_train_pairs": len(train_pairs),
                    "n_held_out": len(paraphrased_qa),
                    "rag_retrieval_method": para_best,
                    "train_story_ids": [
                        f"story_{index_num:03d}"
                        for index_num, story in enumerate(stories, start=1)
                        if story in train_stories
                    ],
                    "held_out_story_ids": held_out_story_ids,
                    "closed_book_base": _strip_predictions(base_closed),
                    "closed_book_lora": _strip_predictions(
                        lora_results["lora"]
                    ),
                    "rag_extractive": _strip_predictions(
                        rag_base["rag_extractive"]
                    ),
                    "rag_tiny_model": (
                        _strip_predictions(rag_base["rag_tiny_model"])
                        if rag_base["rag_tiny_model"] is not None
                        else None
                    ),
                    "rag_lora_model": (
                        _strip_predictions(rag_lora["rag_tiny_model"])
                        if rag_lora["rag_tiny_model"] is not None
                        else None
                    ),
                    "retrieval_hit_rate": float(
                        rag_base["retrieval_hit_rate"]
                    ),
                    "lora": {
                        "config": lora_results["config"],
                        "model": lora_results["model"],
                        "curve": lora_results["curve"],
                        "comparison": lora_results["comparison"],
                    },
                    "samples": lora_results["samples"],
                }
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                rag_vs_finetune = {
                    "blocked": True,
                    "blocker": f"{type(exc).__name__}: {exc}",
                }
        closed_base = (
            rag_vs_finetune.get("closed_book_base", {}).get("accuracy")
            if isinstance(rag_vs_finetune.get("closed_book_base"), dict)
            else None
        )
        closed_lora = (
            rag_vs_finetune.get("closed_book_lora", {}).get("accuracy")
            if isinstance(rag_vs_finetune.get("closed_book_lora"), dict)
            else None
        )
        rag_extractive = (
            rag_vs_finetune.get("rag_extractive", {}).get("accuracy")
            if isinstance(rag_vs_finetune.get("rag_extractive"), dict)
            else None
        )
        rag_tiny = (
            rag_vs_finetune.get("rag_tiny_model", {}).get("accuracy")
            if isinstance(rag_vs_finetune.get("rag_tiny_model"), dict)
            else None
        )
        rag_lora = (
            rag_vs_finetune.get("rag_lora_model", {}).get("accuracy")
            if isinstance(rag_vs_finetune.get("rag_lora_model"), dict)
            else None
        )
        summary = {
            "pdf_count": int(pdf_stats["pdf_count"]),
            "chunk_count": int(pdf_stats["chunk_count"]),
            "parse_fidelity": float(
                pdf_stats["parse_fidelity"]["token_f1"]
            ),
            "parse_char_similarity": float(
                pdf_stats["parse_fidelity"]["char_similarity"]
            ),
            "phrase_best_method": phrase_best,
            "phrase_best_recall_at_k": float(
                phrase_best_metrics["recall_at_k"]
            ),
            "phrase_best_mrr": float(phrase_best_metrics["mrr"]),
            "phrase_best_ndcg_at_k": float(
                phrase_best_metrics["ndcg_at_k"]
            ),
            "paraphrased_best_method": para_best,
            "paraphrased_best_recall_at_k": float(
                para_best_metrics["recall_at_k"]
            ),
            "paraphrased_best_mrr": float(para_best_metrics["mrr"]),
            "paraphrased_best_ndcg_at_k": float(
                para_best_metrics["ndcg_at_k"]
            ),
            "phrase_mean_content_word_overlap": phrase_overlap,
            "paraphrased_mean_content_word_overlap": para_overlap,
            "metadata_filter_compliance": float(
                metadata_eval["filter_compliance"]
            ),
            "metadata_filtered_recall_at_k": float(
                metadata_eval["filtered_recall_at_k"]
            ),
            "closed_book_base_accuracy": closed_base,
            "closed_book_lora_accuracy": closed_lora,
            "rag_extractive_accuracy": rag_extractive,
            "rag_tiny_model_accuracy": rag_tiny,
            "rag_lora_model_accuracy": rag_lora,
            "n_held_out": int(len(paraphrased_qa)),
        }
        verdict = (
            f"PDF corpus {summary['pdf_count']} docs/{summary['chunk_count']} "
            f"chunks (parse fidelity {summary['parse_fidelity']:.3f}); "
            f"paraphrased retrieval best {para_best} "
            f"recall@{top_k}={summary['paraphrased_best_recall_at_k']:.3f} "
            f"(phrase {phrase_best} "
            f"{summary['phrase_best_recall_at_k']:.3f}); "
            f"RAG extractive {rag_extractive if rag_extractive is not None else 'n/a'} "
            f"vs closed-book LoRA "
            f"{closed_lora if closed_lora is not None else 'n/a'} "
            f"(base {closed_base if closed_base is not None else 'n/a'}) "
            f"on {summary['n_held_out']} held-out questions."
        )
        results = {
            "verdict": verdict,
            "summary": summary,
            "config": {
                "corpus_source": str(corpus_source),
                "num_pdfs": int(num_pdfs),
                "chunk_tokens": int(chunk_tokens),
                "overlap_ratio": float(overlap_ratio),
                "top_k": int(top_k),
                "num_questions": int(num_questions),
                "seed": int(seed),
                "embedding_model": embedding_model,
                "embedding_backend": embedder.backend,
                "reranker_model": reranker_model,
                "reranker_backend": reranker.backend,
                "checkpoint": str(checkpoint),
                "tokenizer": str(tokenizer_path),
                "lora_steps": int(lora_steps),
                "lora_batch_size": int(lora_batch_size),
                "lora_lr": float(lora_lr),
                "lora_r": int(lora_r),
                "lora_alpha": float(lora_alpha),
                "max_new_tokens": int(max_new_tokens),
                "use_models": bool(use_models),
            },
            "pdf_corpus": pdf_stats,
            "chunking": {
                "chunk_tokens": int(chunk_tokens),
                "overlap_ratio": float(overlap_ratio),
                "overlap_tokens": int(pdf_stats["overlap_tokens"]),
                "chunk_count": int(pdf_stats["chunk_count"]),
                "avg_chunk_tokens": float(pdf_stats["avg_chunk_tokens"]),
                "min_chunk_tokens": int(pdf_stats["min_chunk_tokens"]),
                "max_chunk_tokens": int(pdf_stats["max_chunk_tokens"]),
                "chunks_per_doc": float(pdf_stats["chunks_per_doc"]),
                "metadata_fields": [
                    "source",
                    "doc_id",
                    "chunk_id",
                    "category",
                    "chunk_index",
                    "token_count",
                    "story_id",
                ],
            },
            "qa_sets": {
                "phrase": {
                    "n": len(phrase_qa),
                    "mean_content_word_overlap": phrase_overlap,
                    "examples": [
                        {
                            "question": item["question"],
                            "answer": item["answer"],
                            "relevant_chunk_ids": item["relevant_chunk_ids"],
                            "content_word_overlap": item[
                                "content_word_overlap"
                            ],
                        }
                        for item in phrase_qa[:5]
                    ],
                },
                "paraphrased": {
                    "n": len(paraphrased_qa),
                    "mean_content_word_overlap": para_overlap,
                    "mean_jaccard": (
                        float(
                            sum(
                                float(item.get("jaccard", 0.0))
                                for item in paraphrased_qa
                            )
                            / len(paraphrased_qa)
                        )
                        if paraphrased_qa
                        else 0.0
                    ),
                    "examples": [
                        {
                            "question": item["question"],
                            "answer": item["answer"],
                            "answer_keywords": item["answer_keywords"],
                            "relevant_chunk_ids": item["relevant_chunk_ids"],
                            "shared_content_words": item[
                                "shared_content_words"
                            ],
                            "content_word_overlap": item[
                                "content_word_overlap"
                            ],
                            "jaccard": item["jaccard"],
                        }
                        for item in paraphrased_qa[:8]
                    ],
                },
            },
            "retrieval": {
                "phrase": phrase_retrieval,
                "paraphrased": paraphrased_retrieval,
            },
            "metadata_filter": metadata_eval,
            "rag_vs_finetune": rag_vs_finetune,
        }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    return results


# --- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 9: PDF corpus, overlapping chunking, metadata-filtered "
            "retrieval, paraphrased QA, and RAG vs LoRA fine-tuning."
        )
    )
    parser.add_argument("--corpus-source", default=DEFAULT_CORPUS_SOURCE)
    parser.add_argument("--num-pdfs", type=int, default=DEFAULT_NUM_PDFS)
    parser.add_argument("--pdf-dir", default=None)
    parser.add_argument("--chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument(
        "--overlap-ratio", type=float, default=DEFAULT_OVERLAP_RATIO
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--num-questions", type=int, default=DEFAULT_NUM_QUESTIONS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--lora-steps", type=int, default=DEFAULT_LORA_STEPS)
    parser.add_argument(
        "--lora-batch-size", type=int, default=DEFAULT_LORA_BATCH_SIZE
    )
    parser.add_argument("--lora-lr", type=float, default=DEFAULT_LORA_LR)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=float, default=DEFAULT_LORA_ALPHA)
    parser.add_argument(
        "--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--no-models",
        action="store_true",
        help=(
            "force the hashing embedder and lexical reranker fallbacks "
            "for a fast offline run"
        ),
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="skip the LoRA fine-tuning comparison",
    )
    return parser


def _print_summary(results: dict[str, Any], results_path: Path) -> None:
    config = results["config"]
    summary = results["summary"]
    print(
        f"embedding backend: {config['embedding_backend']} "
        f"({config['embedding_model']})"
    )
    print(
        f"reranker backend: {config['reranker_backend']} "
        f"({config['reranker_model']})"
    )
    print(
        f"PDF corpus: {summary['pdf_count']} PDFs, "
        f"{summary['chunk_count']} chunks, "
        f"parse fidelity {summary['parse_fidelity']:.3f}"
    )
    for name in ("phrase", "paraphrased"):
        print(f"{name} QA retrieval (n={results['qa_sets'][name]['n']}):")
        for method, metrics in results["retrieval"][name]["methods"].items():
            print(
                f"  {method}: recall@{config['top_k']}="
                f"{metrics['recall_at_k']:.3f} "
                f"mrr={metrics['mrr']:.3f} "
                f"ndcg@{config['top_k']}={metrics['ndcg_at_k']:.3f} "
                f"latency={metrics['latency_ms']:.2f}ms"
            )
    metadata = results["metadata_filter"]
    print(
        f"metadata filter: compliance={metadata['filter_compliance']:.3f} "
        f"filtered recall@{config['top_k']}="
        f"{metadata['filtered_recall_at_k']:.3f} "
        f"negative-control recall="
        f"{metadata['negative_control_recall_at_k']:.3f}"
    )
    comparison = results["rag_vs_finetune"]
    if comparison.get("blocked"):
        print(f"RAG vs fine-tuning: blocked ({comparison['blocker']})")
    elif comparison.get("skipped"):
        print(f"RAG vs fine-tuning: skipped ({comparison['reason']})")
    else:
        print(
            "RAG vs fine-tuning (n="
            f"{comparison['n_held_out']}, train pairs="
            f"{comparison['n_train_pairs']}):"
        )
        for label, key in (
            ("closed-book base", "closed_book_base"),
            ("closed-book LoRA", "closed_book_lora"),
            ("RAG extractive", "rag_extractive"),
            ("RAG tiny model", "rag_tiny_model"),
            ("RAG LoRA model", "rag_lora_model"),
        ):
            metrics = comparison.get(key)
            if metrics:
                print(
                    f"  {label}: accuracy={metrics['accuracy']:.3f} "
                    f"exact={metrics['exact_match']:.3f} "
                    f"f1={metrics['token_f1']:.3f}"
                )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    results = run_rag_advanced(
        corpus_source=args.corpus_source,
        num_pdfs=args.num_pdfs,
        pdf_dir=args.pdf_dir,
        chunk_tokens=args.chunk_tokens,
        overlap_ratio=args.overlap_ratio,
        top_k=args.top_k,
        num_questions=args.num_questions,
        seed=args.seed,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        lora_steps=args.lora_steps,
        lora_batch_size=args.lora_batch_size,
        lora_lr=args.lora_lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_new_tokens=args.max_new_tokens,
        results_path=args.results,
        use_models=not args.no_models,
        skip_finetune=args.skip_finetune,
    )
    _print_summary(results, Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
