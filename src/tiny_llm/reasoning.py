"""Phase 9: reasoning and test-time compute evaluation on ARC-Easy.

Compares prompting and test-time compute strategies with a cached local
instruct model (``Qwen/Qwen2.5-0.5B-Instruct`` on CUDA in float16):

* direct answer
* chain-of-thought (CoT) prompting
* self-consistency (k sampled CoT chains, majority vote)
* verifier loop (generate a candidate, then verify/revise it)
* thinking budget (``max_new_tokens`` 32 vs 128 vs 256)

Every method records accuracy, total prompt/completion tokens, and wall time
so accuracy can be compared against compute. The CLI writes
``reports/phase9_reasoning_results.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .evals import bootstrap_ci
from .utils import set_seed

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_RESULTS",
    "ARCQuestion",
    "Generation",
    "LocalQwen",
    "find_arc_parquet",
    "load_arc_easy",
    "format_question",
    "build_direct_prompt",
    "build_cot_prompt",
    "build_verifier_prompt",
    "extract_answer",
    "majority_vote",
    "run_reasoning_eval",
    "build_parser",
    "main",
]

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_RESULTS = "reports/phase9_reasoning_results.json"
DEFAULT_ARC_RELATIVE = (
    "datasets--allenai--ai2_arc/snapshots/*/ARC-Easy/"
    "test-00000-of-00001.parquet"
)
DEFAULT_NUM_QUESTIONS = 40
DEFAULT_K = 5
DEFAULT_BUDGETS = (32, 128, 256)

_ANSWER_RE = re.compile(
    r"(?:final\s+)?answer\s*(?:is|:|=)\s*\(?([A-H])\)?",
    re.IGNORECASE,
)
_OPTION_RE = re.compile(
    r"(?:option|choice)\s*(?:is|:)?\s*\(?([A-H])\)?",
    re.IGNORECASE,
)
_LEADING_LETTER_RE = re.compile(r"^\s*\(?([A-H])\)?[ \t.):\-]")
_STANDALONE_LETTER_RE = re.compile(r"\b([A-H])\b")


@dataclass
class ARCQuestion:
    """One ARC-Easy multiple-choice question."""

    id: str
    question: str
    choices: list[tuple[str, str]]
    answer: str

    def labels(self) -> list[str]:
        return [label for label, _ in self.choices]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "choices": [
                {"label": label, "text": text} for label, text in self.choices
            ],
            "answer": self.answer,
        }


@dataclass
class Generation:
    """One model completion with token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "elapsed_s": float(self.elapsed_s),
        }


def find_arc_parquet(
    path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Locate the cached ARC-Easy test parquet file."""
    if path is not None:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"ARC-Easy parquet not found: {candidate}")
        return candidate
    root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    pattern = str(root / DEFAULT_ARC_RELATIVE)
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            "cached ARC-Easy parquet not found under "
            f"{root} (pattern: {DEFAULT_ARC_RELATIVE})"
        )
    return Path(matches[0])


def load_arc_easy(
    path: str | Path | None = None,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    seed: int = 1337,
    cache_dir: str | Path | None = None,
) -> list[ARCQuestion]:
    """Load and deterministically sample ARC-Easy questions from parquet."""
    if num_questions < 1:
        raise ValueError(f"num_questions must be >= 1, got {num_questions}")
    parquet_path = find_arc_parquet(path=path, cache_dir=cache_dir)
    import pandas as pd

    frame = pd.read_parquet(parquet_path)
    required = {"id", "question", "choices", "answerKey"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"{parquet_path} is missing column(s): {', '.join(missing)}"
        )

    questions: list[ARCQuestion] = []
    for row in frame.itertuples(index=False):
        choices_raw = row.choices
        if isinstance(choices_raw, dict):
            texts = list(choices_raw.get("text", []))
            labels = list(choices_raw.get("label", []))
        else:
            texts = list(getattr(choices_raw, "text", []))
            labels = list(getattr(choices_raw, "label", []))
        choices = [
            (str(label), str(text))
            for label, text in zip(labels, texts)
            if str(label).strip() and str(text).strip()
        ]
        answer = str(row.answerKey).strip()
        if not choices or answer not in {label for label, _ in choices}:
            continue
        questions.append(
            ARCQuestion(
                id=str(row.id),
                question=str(row.question).strip(),
                choices=choices,
                answer=answer,
            )
        )
    if not questions:
        raise ValueError(f"no usable ARC-Easy questions found in {parquet_path}")
    rng = random.Random(int(seed))
    count = min(int(num_questions), len(questions))
    indices = rng.sample(range(len(questions)), count)
    return [questions[index] for index in indices]


def format_question(question: ARCQuestion) -> str:
    """Render a question and its labeled choices as plain text."""
    lines = [question.question.strip()]
    for label, text in question.choices:
        lines.append(f"{label}. {text.strip()}")
    return "\n".join(lines)


def build_direct_prompt(question: ARCQuestion) -> str:
    """Prompt asking for only the answer letter."""
    return (
        "Answer the multiple-choice question. Reply with only the letter of "
        "the correct option.\n\n"
        f"{format_question(question)}\n\nAnswer:"
    )


def build_cot_prompt(question: ARCQuestion) -> str:
    """Prompt asking for step-by-step reasoning followed by the letter."""
    return (
        "Answer the multiple-choice question. Think step by step, then give "
        "the final answer as 'Answer: <letter>'.\n\n"
        f"{format_question(question)}\n\nLet's think step by step."
    )


def build_verifier_prompt(
    question: ARCQuestion,
    candidate_text: str,
    candidate_answer: str | None,
) -> str:
    """Prompt asking a verifier to check and revise a candidate solution."""
    proposed = candidate_answer if candidate_answer is not None else "unknown"
    return (
        "You are verifying an answer to a multiple-choice question. Check the "
        "reasoning and the proposed answer. If it is wrong, correct it. Reply "
        "with exactly one line: 'Answer: <letter>'.\n\n"
        f"{format_question(question)}\n\n"
        f"Proposed solution:\n{candidate_text.strip()}\n\n"
        f"Proposed answer: {proposed}\n\n"
        "Verified answer:"
    )


def extract_answer(text: str, valid_labels: list[str] | set[str]) -> str | None:
    """Extract a multiple-choice letter from free-form model output."""
    if not text:
        return None
    valid = {str(label).upper() for label in valid_labels}
    if not valid:
        return None
    cleaned = str(text).strip()

    leading = _LEADING_LETTER_RE.match(cleaned)
    if leading is not None and leading.group(1).upper() in valid:
        return leading.group(1).upper()

    for pattern in (_ANSWER_RE, _OPTION_RE):
        matches = [
            match.group(1).upper()
            for match in pattern.finditer(cleaned)
            if match.group(1).upper() in valid
        ]
        if matches:
            return matches[-1]

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    for line in reversed(lines):
        match = re.fullmatch(r"\(?([A-H])\)?[.)]?", line)
        if match is not None and match.group(1).upper() in valid:
            return match.group(1).upper()

    standalone = [
        match.group(1).upper()
        for match in _STANDALONE_LETTER_RE.finditer(cleaned)
        if match.group(1).upper() in valid
    ]
    if standalone:
        return standalone[-1]
    return None


def majority_vote(answers: list[str | None]) -> str | None:
    """Return the most frequent non-None answer, breaking ties by first seen."""
    counts: dict[str, int] = {}
    order: list[str] = []
    for answer in answers:
        if answer is None:
            continue
        if answer not in counts:
            counts[answer] = 0
            order.append(answer)
        counts[answer] += 1
    if not counts:
        return None
    best = max(order, key=lambda label: (counts[label], -order.index(label)))
    return best


def _resolve_device_name(device: str) -> str:
    if device != "auto":
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


class LocalQwen:
    """Lazy local Qwen instruct model for batched generation."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        batch_size: int = 8,
        local_files_only: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.model_id = str(model_id)
        self.device = str(device)
        self.batch_size = int(batch_size)
        self.local_files_only = bool(local_files_only)
        self.last_error: str | None = None
        self._tokenizer = None
        self._model = None
        self._device: torch.device | None = None

    def _load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(_resolve_device_name(self.device))
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=dtype,
                local_files_only=self.local_files_only,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                local_files_only=self.local_files_only,
            )
        model.to(device)
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self.device = str(device)

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        self._load()

    def available(self) -> bool:
        """Try to load the model; return ``False`` on any failure."""
        try:
            self._ensure_loaded()
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def _render(self, tokenizer, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            try:
                rendered = apply_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                rendered = None
            if isinstance(rendered, str) and rendered:
                return rendered
        return prompt

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int = 1337,
    ) -> list[Generation]:
        """Generate one completion per prompt, batching internally."""
        if not prompts:
            return []
        if max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be >= 1, got {max_new_tokens}"
            )
        self._ensure_loaded()
        tokenizer = self._tokenizer
        model = self._model
        device = self._device if self._device is not None else torch.device("cpu")
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id
        results: list[Generation] = []
        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            rendered = [self._render(tokenizer, prompt) for prompt in batch_prompts]
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            prompt_lengths = attention_mask.sum(dim=1).tolist()
            kwargs: dict = {
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": pad_id,
                "attention_mask": attention_mask,
            }
            if temperature > 0:
                kwargs["do_sample"] = True
                kwargs["temperature"] = float(temperature)
                kwargs["top_p"] = float(top_p)
                set_seed(int(seed) + start)
            else:
                kwargs["do_sample"] = False
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(input_ids, **kwargs)
            elapsed = time.perf_counter() - t0
            input_len = input_ids.shape[1]
            per_item = elapsed / max(1, len(batch_prompts))
            for row, prompt_len in enumerate(prompt_lengths):
                new_ids = output[row, input_len:].tolist()
                if eos_id is not None and eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(eos_id) + 1]
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                results.append(
                    Generation(
                        text=text.strip(),
                        prompt_tokens=int(prompt_len),
                        completion_tokens=int(len(new_ids)),
                        elapsed_s=float(per_item),
                    )
                )
        return results


def _run_generation(
    model,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[Generation], float]:
    t0 = time.perf_counter()
    generations = model.generate_batch(
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    if len(generations) != len(prompts):
        raise ValueError(
            "model returned "
            f"{len(generations)} generations for {len(prompts)} prompts"
        )
    return generations, elapsed


def _token_totals(generations: list[Generation]) -> dict:
    prompt_tokens = sum(int(g.prompt_tokens) for g in generations)
    completion_tokens = sum(int(g.completion_tokens) for g in generations)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _method_record(
    name: str,
    correct: list[bool],
    generations: list[Generation],
    elapsed_s: float,
    extra: dict | None = None,
) -> dict:
    n = len(correct)
    accuracy = sum(1 for value in correct if value) / n if n else 0.0
    ci = bootstrap_ci([1.0 if value else 0.0 for value in correct], seed=1337)
    totals = _token_totals(generations)
    record = {
        "method": name,
        "n": n,
        "correct": int(sum(1 for value in correct if value)),
        "accuracy": float(accuracy),
        "accuracy_ci_low": float(ci["low"]),
        "accuracy_ci_high": float(ci["high"]),
        "prompt_tokens": totals["prompt_tokens"],
        "completion_tokens": totals["completion_tokens"],
        "total_tokens": totals["total_tokens"],
        "mean_tokens_per_question": (
            totals["total_tokens"] / n if n else 0.0
        ),
        "elapsed_s": float(elapsed_s),
        "tokens_per_s": (
            totals["total_tokens"] / elapsed_s if elapsed_s > 0 else 0.0
        ),
    }
    if extra:
        record.update(extra)
    return record


def run_reasoning_eval(
    results_path: str | Path = DEFAULT_RESULTS,
    arc_path: str | Path | None = None,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    seed: int = 1337,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    batch_size: int = 32,
    k: int = DEFAULT_K,
    direct_max_new_tokens: int = 32,
    cot_max_new_tokens: int = 128,
    verifier_max_new_tokens: int = 64,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    sample_temperature: float = 0.7,
    sample_top_p: float = 0.9,
    model=None,
    local_files_only: bool = True,
    cache_dir: str | Path | None = None,
) -> dict:
    """Run all reasoning/test-time-compute methods and write results JSON."""
    results_file = Path(results_path)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not budgets:
        raise ValueError("budgets must not be empty")
    questions = load_arc_easy(
        path=arc_path,
        num_questions=num_questions,
        seed=seed,
        cache_dir=cache_dir,
    )
    n = len(questions)

    active_model = model
    if active_model is None:
        candidate = LocalQwen(
            model_id=model_id,
            device=device,
            batch_size=batch_size,
            local_files_only=local_files_only,
        )
        if not candidate.available():
            blocker = candidate.last_error or "local model could not be loaded"
            results = {
                "verdict": f"blocked: could not load {model_id} ({blocker})",
                "blocked": True,
                "blocker": blocker,
                "summary": {
                    "num_questions": n,
                    "model_id": model_id,
                    "blocked": True,
                },
                "config": {
                    "model_id": model_id,
                    "device": device,
                    "num_questions": n,
                    "seed": int(seed),
                    "k": int(k),
                    "budgets": [int(b) for b in budgets],
                },
            }
            results_file.parent.mkdir(parents=True, exist_ok=True)
            results_file.write_text(
                json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return results
        active_model = candidate

    labels = [question.labels() for question in questions]
    t_all = time.perf_counter()
    methods: dict[str, dict] = {}
    per_question: dict[str, list[str | None]] = {
        "direct": [],
        "cot": [],
        "self_consistency": [],
        "verifier_loop": [],
    }
    budget_preds: dict[int, list[str | None]] = {}
    sample_texts: dict[str, list[str]] = {
        "direct": [],
        "cot": [],
        "self_consistency": [],
        "verifier_loop": [],
    }

    direct_prompts = [build_direct_prompt(q) for q in questions]
    direct_gens, direct_elapsed = _run_generation(
        active_model,
        direct_prompts,
        max_new_tokens=direct_max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
    )
    direct_preds = [
        extract_answer(gen.text, valid)
        for gen, valid in zip(direct_gens, labels)
    ]
    per_question["direct"] = direct_preds
    sample_texts["direct"] = [gen.text for gen in direct_gens]
    methods["direct"] = _method_record(
        "direct",
        [pred == q.answer for pred, q in zip(direct_preds, questions)],
        direct_gens,
        direct_elapsed,
        {"max_new_tokens": int(direct_max_new_tokens)},
    )

    cot_prompts = [build_cot_prompt(q) for q in questions]
    cot_gens, cot_elapsed = _run_generation(
        active_model,
        cot_prompts,
        max_new_tokens=cot_max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
    )
    cot_preds = [
        extract_answer(gen.text, valid)
        for gen, valid in zip(cot_gens, labels)
    ]
    per_question["cot"] = cot_preds
    sample_texts["cot"] = [gen.text for gen in cot_gens]
    methods["cot"] = _method_record(
        "cot",
        [pred == q.answer for pred, q in zip(cot_preds, questions)],
        cot_gens,
        cot_elapsed,
        {"max_new_tokens": int(cot_max_new_tokens)},
    )

    sc_generations: list[Generation] = []
    sc_elapsed = 0.0
    sc_answers: list[list[str | None]] = [[] for _ in range(n)]
    for sample_idx in range(k):
        gens, elapsed = _run_generation(
            active_model,
            cot_prompts,
            max_new_tokens=cot_max_new_tokens,
            temperature=sample_temperature,
            top_p=sample_top_p,
            seed=seed + 1000 * sample_idx,
        )
        sc_generations.extend(gens)
        sc_elapsed += elapsed
        for i, (gen, valid) in enumerate(zip(gens, labels)):
            sc_answers[i].append(extract_answer(gen.text, valid))
    sc_preds = [majority_vote(answers) for answers in sc_answers]
    per_question["self_consistency"] = sc_preds
    sample_texts["self_consistency"] = [
        " || ".join(
            str(answer) if answer is not None else "?"
            for answer in answers
        )
        for answers in sc_answers
    ]
    methods["self_consistency"] = _method_record(
        "self_consistency",
        [pred == q.answer for pred, q in zip(sc_preds, questions)],
        sc_generations,
        sc_elapsed,
        {
            "k": int(k),
            "max_new_tokens": int(cot_max_new_tokens),
            "temperature": float(sample_temperature),
            "top_p": float(sample_top_p),
            "vote_agreement": float(
                sum(
                    1
                    for answers in sc_answers
                    if len({a for a in answers if a is not None}) == 1
                )
                / n
            )
            if n
            else 0.0,
        },
    )

    verifier_prompts = [
        build_verifier_prompt(q, gen.text, pred)
        for q, gen, pred in zip(questions, cot_gens, cot_preds)
    ]
    verifier_gens, verifier_elapsed = _run_generation(
        active_model,
        verifier_prompts,
        max_new_tokens=verifier_max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
    )
    verifier_preds: list[str | None] = []
    for cand_pred, gen, valid in zip(cot_preds, verifier_gens, labels):
        verified = extract_answer(gen.text, valid)
        verifier_preds.append(verified if verified is not None else cand_pred)
    per_question["verifier_loop"] = verifier_preds
    sample_texts["verifier_loop"] = [
        gen.text for gen in verifier_gens
    ]
    combined_gens = cot_gens + verifier_gens
    methods["verifier_loop"] = _method_record(
        "verifier_loop",
        [pred == q.answer for pred, q in zip(verifier_preds, questions)],
        combined_gens,
        cot_elapsed + verifier_elapsed,
        {
            "candidate_max_new_tokens": int(cot_max_new_tokens),
            "verifier_max_new_tokens": int(verifier_max_new_tokens),
            "candidate_accuracy": float(
                sum(
                    1
                    for pred, q in zip(cot_preds, questions)
                    if pred == q.answer
                )
                / n
            )
            if n
            else 0.0,
            "revision_rate": float(
                sum(
                    1
                    for cand, final in zip(cot_preds, verifier_preds)
                    if cand != final
                )
                / n
            )
            if n
            else 0.0,
        },
    )

    thinking_budget: dict[str, dict] = {}
    for budget in budgets:
        budget = int(budget)
        if budget == int(cot_max_new_tokens):
            gens = cot_gens
            elapsed = cot_elapsed
            preds = cot_preds
        else:
            gens, elapsed = _run_generation(
                active_model,
                cot_prompts,
                max_new_tokens=budget,
                temperature=0.0,
                top_p=1.0,
                seed=seed,
            )
            preds = [
                extract_answer(gen.text, valid)
                for gen, valid in zip(gens, labels)
            ]
        budget_preds[budget] = preds
        record = _method_record(
            f"thinking_budget_{budget}",
            [pred == q.answer for pred, q in zip(preds, questions)],
            gens,
            elapsed,
            {"max_new_tokens": budget},
        )
        thinking_budget[str(budget)] = record

    total_elapsed = time.perf_counter() - t_all
    accuracy_vs_compute: list[dict] = []
    for name in ("direct", "cot", "self_consistency", "verifier_loop"):
        record = methods[name]
        accuracy_vs_compute.append(
            {
                "method": name,
                "accuracy": record["accuracy"],
                "total_tokens": record["total_tokens"],
                "mean_tokens_per_question": record[
                    "mean_tokens_per_question"
                ],
                "elapsed_s": record["elapsed_s"],
                "tokens_per_s": record["tokens_per_s"],
            }
        )
    for budget in budgets:
        record = thinking_budget[str(int(budget))]
        accuracy_vs_compute.append(
            {
                "method": f"thinking_budget_{int(budget)}",
                "accuracy": record["accuracy"],
                "total_tokens": record["total_tokens"],
                "mean_tokens_per_question": record[
                    "mean_tokens_per_question"
                ],
                "elapsed_s": record["elapsed_s"],
                "tokens_per_s": record["tokens_per_s"],
            }
        )
    accuracy_vs_compute.sort(
        key=lambda item: (-item["accuracy"], item["total_tokens"])
    )
    best = accuracy_vs_compute[0]

    samples: list[dict] = []
    for i, question in enumerate(questions[:10]):
        samples.append(
            {
                "id": question.id,
                "question": question.question,
                "answer": question.answer,
                "direct_pred": per_question["direct"][i],
                "cot_pred": per_question["cot"][i],
                "self_consistency_pred": per_question["self_consistency"][i],
                "verifier_pred": per_question["verifier_loop"][i],
                "thinking_budget_preds": {
                    str(int(budget)): budget_preds[int(budget)][i]
                    for budget in budgets
                },
                "direct_text": sample_texts["direct"][i][:300],
                "cot_text": sample_texts["cot"][i][:300],
                "verifier_text": sample_texts["verifier_loop"][i][:300],
            }
        )

    summary = {
        "num_questions": n,
        "model_id": model_id,
        "best_method": best["method"],
        "best_accuracy": best["accuracy"],
        "direct_accuracy": methods["direct"]["accuracy"],
        "cot_accuracy": methods["cot"]["accuracy"],
        "self_consistency_accuracy": methods["self_consistency"]["accuracy"],
        "verifier_accuracy": methods["verifier_loop"]["accuracy"],
        "thinking_budget_accuracies": {
            str(int(budget)): thinking_budget[str(int(budget))]["accuracy"]
            for budget in budgets
        },
        "direct_total_tokens": methods["direct"]["total_tokens"],
        "cot_total_tokens": methods["cot"]["total_tokens"],
        "self_consistency_total_tokens": methods["self_consistency"][
            "total_tokens"
        ],
        "verifier_total_tokens": methods["verifier_loop"]["total_tokens"],
        "total_elapsed_s": float(total_elapsed),
    }
    verdict = (
        f"On {n} ARC-Easy questions, direct {methods['direct']['accuracy']:.1%}, "
        f"CoT {methods['cot']['accuracy']:.1%}, self-consistency "
        f"{methods['self_consistency']['accuracy']:.1%}, verifier "
        f"{methods['verifier_loop']['accuracy']:.1%}; best {best['method']} "
        f"at {best['accuracy']:.1%} for {best['total_tokens']:,} tokens."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "model_id": model_id,
            "device": str(getattr(active_model, "device", device)),
            "num_questions": n,
            "seed": int(seed),
            "k": int(k),
            "direct_max_new_tokens": int(direct_max_new_tokens),
            "cot_max_new_tokens": int(cot_max_new_tokens),
            "verifier_max_new_tokens": int(verifier_max_new_tokens),
            "budgets": [int(budget) for budget in budgets],
            "sample_temperature": float(sample_temperature),
            "sample_top_p": float(sample_top_p),
            "batch_size": int(batch_size),
        },
        "methods": methods,
        "thinking_budget": thinking_budget,
        "accuracy_vs_compute": accuracy_vs_compute,
        "samples": samples,
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    print("Phase 9 reasoning / test-time compute")
    print(
        f"{'method':<24} {'accuracy':>9} {'tokens':>10} "
        f"{'tok/q':>9} {'elapsed_s':>10}"
    )
    for item in results["accuracy_vs_compute"]:
        print(
            f"{item['method']:<24} {item['accuracy']:>8.1%} "
            f"{item['total_tokens']:>10,} "
            f"{item['mean_tokens_per_question']:>9.1f} "
            f"{item['elapsed_s']:>10.2f}"
        )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 reasoning/test-time-compute evaluation."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help="path to write the results JSON",
    )
    parser.add_argument(
        "--arc-path",
        default=None,
        help="path to ARC-Easy parquet (default: cached HuggingFace path)",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=DEFAULT_NUM_QUESTIONS,
        help="number of ARC-Easy questions to sample",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--direct-max-new-tokens", type=int, default=32)
    parser.add_argument("--cot-max-new-tokens", type=int, default=128)
    parser.add_argument("--verifier-max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--budgets",
        default="32,128,256",
        help="comma-separated thinking budgets",
    )
    parser.add_argument("--sample-temperature", type=float, default=0.7)
    parser.add_argument("--sample-top-p", type=float, default=0.9)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        budgets = tuple(
            int(part.strip())
            for part in str(args.budgets).split(",")
            if part.strip()
        )
        run_reasoning_eval(
            results_path=args.results,
            arc_path=args.arc_path,
            num_questions=args.num_questions,
            seed=args.seed,
            model_id=args.model_id,
            device=args.device,
            batch_size=args.batch_size,
            k=args.k,
            direct_max_new_tokens=args.direct_max_new_tokens,
            cot_max_new_tokens=args.cot_max_new_tokens,
            verifier_max_new_tokens=args.verifier_max_new_tokens,
            budgets=budgets,
            sample_temperature=args.sample_temperature,
            sample_top_p=args.sample_top_p,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
