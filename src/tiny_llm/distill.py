"""Phase 9: sequence-level distillation from a local teacher into the tiny student.

Teacher: ``Qwen/Qwen2.5-0.5B-Instruct`` (cached locally, CUDA float16)
generates synthetic TinyStories-style stories into
``data/phase9/synthetic.txt``. Student: the 940k-parameter tiny-llm GPT
trained from scratch on either (a) the synthetic teacher stories or (b) real
TinyStories, with the same token budget and the same real TinyStories
validation set.

Why sequence-level KD only: the teacher uses Qwen's 151,936-token BPE
vocabulary while the student uses a 1,024-token byte-level BPE trained from
scratch. Token ids, token boundaries, and sequence lengths do not align, so
per-token logit matching (KL divergence between teacher and student logits)
is undefined. We therefore use sequence-level KD: the teacher's generated
text is the training target for the student's standard next-token
cross-entropy loss.

The CLI writes ``reports/phase9_distill_results.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import BinaryDataset
from .generate import generate_text, load_model
from .tokenizer import BPETokenizer
from .train import resolve_amp_dtype, train
from .utils import resolve_device, set_seed

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_RESULTS",
    "DEFAULT_SYNTHETIC_PATH",
    "EOT",
    "STORY_PROMPTS",
    "TeacherGeneration",
    "LocalTeacher",
    "generate_synthetic_stories",
    "prepare_synthetic_dataset",
    "evaluate_checkpoint",
    "run_distillation",
    "build_parser",
    "main",
]

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_RESULTS = "reports/phase9_distill_results.json"
DEFAULT_SYNTHETIC_PATH = "data/phase9/synthetic.txt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_REAL_DATA_DIR = "data/phase2/clean"
DEFAULT_CONFIG = "configs/tiny.toml"
DEFAULT_NUM_STORIES = 1500
DEFAULT_MAX_STEPS = 1500
DEFAULT_TEACHER_VOCAB_SIZE = 151936
EOT = "<|endoftext|>"

STORY_SYSTEM_PROMPT = (
    "You are a children's story writer. Write a simple, very short story for "
    "young children in 3 to 4 sentences. Use simple words and a happy ending."
)

STORY_PROMPTS = (
    "Write a very short story for young children about a little dog who finds a lost ball.",
    "Write a very short story for young children about a girl named Lily and her cat.",
    "Write a very short story for young children about a boy who learns to share his toys.",
    "Write a very short story for young children about a bunny who is afraid of the dark.",
    "Write a very short story for young children about a turtle who wants to run fast.",
    "Write a very short story for young children about a red bird who makes a new friend.",
    "Write a very short story for young children about a little boat on a big pond.",
    "Write a very short story for young children about a bear who loves honey.",
    "Write a very short story for young children about a girl who plants a seed.",
    "Write a very short story for young children about a puppy who gets lost and finds home.",
    "Write a very short story for young children about a fox who helps a friend.",
    "Write a very short story for young children about a boy and his grandpa at the park.",
    "Write a very short story for young children about a fish who wants to see the sky.",
    "Write a very short story for young children about a mouse who finds a big piece of cheese.",
    "Write a very short story for young children about a girl who learns to ride a bike.",
    "Write a very short story for young children about a cat who takes a nap in the sun.",
    "Write a very short story for young children about a duckling who learns to swim.",
    "Write a very short story for young children about a boy who makes a snowman.",
    "Write a very short story for young children about a little star who wants to shine.",
    "Write a very short story for young children about a rabbit who shares a carrot.",
    "Write a very short story for young children about a girl and her brother at the beach.",
    "Write a very short story for young children about a dog who learns a new trick.",
    "Write a very short story for young children about a squirrel who hides acorns.",
    "Write a very short story for young children about a little train that could climb a hill.",
    "Write a very short story for young children about a frog who sings a song.",
    "Write a very short story for young children about a boy who is kind to a new student.",
    "Write a very short story for young children about a kitten who explores the garden.",
    "Write a very short story for young children about a girl who bakes cookies with her mom.",
    "Write a very short story for young children about an owl who stays awake at night.",
    "Write a very short story for young children about a little elephant who loves to paint.",
)


@dataclass
class TeacherGeneration:
    """One teacher completion with token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float


def _resolve_device_name(device: str) -> str:
    if device != "auto":
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


class LocalTeacher:
    """Lazy local Qwen teacher for batched story generation."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        batch_size: int = 64,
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
        """Try to load the teacher; return ``False`` on any failure."""
        try:
            self._ensure_loaded()
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    @property
    def vocab_size(self) -> int | None:
        if self._model is not None:
            return int(self._model.config.vocab_size)
        return None

    def _render(self, tokenizer, prompt: str) -> str:
        messages = [
            {"role": "system", "content": STORY_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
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
        return f"{STORY_SYSTEM_PROMPT}\n\n{prompt}"

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_p: float = 0.95,
        seed: int = 1337,
    ) -> list[TeacherGeneration]:
        """Generate one story per prompt, batching internally."""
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
        results: list[TeacherGeneration] = []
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
                    TeacherGeneration(
                        text=text.strip(),
                        prompt_tokens=int(prompt_len),
                        completion_tokens=int(len(new_ids)),
                        elapsed_s=float(per_item),
                    )
                )
        return results


def generate_synthetic_stories(
    teacher,
    num_stories: int = DEFAULT_NUM_STORIES,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 1337,
    batch_size: int = 64,
    min_chars: int = 40,
    output_path: str | Path | None = None,
    max_attempts_factor: float = 1.5,
) -> dict:
    """Generate unique teacher stories and optionally write them to disk."""
    if num_stories < 1:
        raise ValueError(f"num_stories must be >= 1, got {num_stories}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    t0 = time.perf_counter()
    stories: list[str] = []
    seen: set[str] = set()
    prompt_tokens = 0
    completion_tokens = 0
    batches = 0
    max_batches = int(
        math.ceil(num_stories * max(1.0, max_attempts_factor) / batch_size)
    ) + 2
    while len(stories) < num_stories and batches < max_batches:
        prompts = [
            STORY_PROMPTS[(batches * batch_size + i) % len(STORY_PROMPTS)]
            for i in range(batch_size)
        ]
        generations = teacher.generate_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + batches,
        )
        batches += 1
        for generation in generations:
            prompt_tokens += int(generation.prompt_tokens)
            completion_tokens += int(generation.completion_tokens)
            text = " ".join(str(generation.text).split())
            if len(text) < min_chars or text in seen:
                continue
            seen.add(text)
            stories.append(text)
            if len(stories) >= num_stories:
                break
    if not stories:
        raise ValueError("teacher generated no usable stories")
    elapsed = time.perf_counter() - t0
    output_file = Path(output_path) if output_path is not None else None
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(EOT.join(stories) + EOT, encoding="utf-8")
    return {
        "num_stories": len(stories),
        "requested_stories": int(num_stories),
        "chars": int(sum(len(story) for story in stories)),
        "mean_chars": float(
            sum(len(story) for story in stories) / len(stories)
        ),
        "output_path": str(output_file) if output_file is not None else None,
        "elapsed_s": float(elapsed),
        "batches": int(batches),
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
    }


def prepare_synthetic_dataset(
    synthetic_path: str | Path,
    tokenizer_path: str | Path,
    real_data_dir: str | Path,
    work_dir: str | Path,
) -> dict:
    """Tokenize synthetic stories with the student tokenizer and copy real val."""
    synthetic_file = Path(synthetic_path)
    tokenizer_file = Path(tokenizer_path)
    real_dir = Path(real_data_dir)
    work_path = Path(work_dir)
    if not synthetic_file.exists():
        raise FileNotFoundError(f"synthetic text not found: {synthetic_file}")
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
    real_val = real_dir / "val.bin"
    if not real_val.exists():
        raise FileNotFoundError(f"real validation tokens not found: {real_val}")

    tokenizer = BPETokenizer.load(tokenizer_file)
    text = synthetic_file.read_text(encoding="utf-8")
    ids = tokenizer.encode(text)
    if not ids:
        raise ValueError(f"synthetic text {synthetic_file} encoded to zero tokens")

    split_dir = work_path / "synthetic"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype=np.uint16).tofile(split_dir / "train.bin")
    shutil.copyfile(real_val, split_dir / "val.bin")
    shutil.copyfile(tokenizer_file, split_dir / "tokenizer.json")
    val_tokens = real_val.stat().st_size // np.dtype(np.uint16).itemsize
    chars_per_token = len(text) / len(ids) if ids else 0.0
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(ids),
        "val_tokens": int(val_tokens),
        "chars": len(text),
        "chars_per_token": chars_per_token,
        "source": "synthetic_teacher",
        "synthetic_path": str(synthetic_file),
        "real_val_path": str(real_val),
    }
    (split_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "split_dir": str(split_dir),
        "train_bin": str(split_dir / "train.bin"),
        "val_bin": str(split_dir / "val.bin"),
        "meta": meta,
    }


def _read_eval_curve(log_path: Path) -> list[dict]:
    curve: list[dict] = []
    if not log_path.exists():
        return curve
    with log_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            curve.append(
                {
                    "step": int(row["step"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                }
            )
    return curve


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    val_path: str | Path,
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> float:
    """Evaluate a checkpoint's mean cross-entropy on a token file."""
    model, _ = load_model(checkpoint_path, device)
    model.eval()
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(int(seed))
    use_amp = amp_dtype != torch.float32
    total = 0.0
    with torch.no_grad():
        for _ in range(int(eval_batches)):
            x, y = dataset.get_batch(batch_size, generator=generator)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, y)
            total += float(loss.item())
    return total / int(eval_batches)


def _write_blocked(
    results_file: Path,
    blocker: str,
    config: dict,
) -> dict:
    results = {
        "verdict": f"blocked: {blocker}",
        "blocked": True,
        "blocker": blocker,
        "summary": {"blocked": True, "teacher_model": config.get("model_id")},
        "config": config,
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def run_distillation(
    config_path: str | Path = DEFAULT_CONFIG,
    real_data_dir: str | Path = DEFAULT_REAL_DATA_DIR,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    synthetic_path: str | Path = DEFAULT_SYNTHETIC_PATH,
    work_dir: str | Path = "data/phase9",
    out_dir: str | Path = "checkpoints/phase9/distill",
    results_path: str | Path = DEFAULT_RESULTS,
    num_stories: int = DEFAULT_NUM_STORIES,
    max_steps: int | None = DEFAULT_MAX_STEPS,
    batch_size: int | None = None,
    eval_batches: int = 50,
    eval_interval: int | None = None,
    eval_iters: int | None = None,
    log_interval: int | None = None,
    seed: int = 1337,
    device: str = "auto",
    model_id: str = DEFAULT_MODEL_ID,
    teacher_batch_size: int = 64,
    teacher_max_new_tokens: int = 80,
    teacher_temperature: float = 0.8,
    teacher_top_p: float = 0.95,
    skip_generation: bool = False,
    sample_max_new_tokens: int = 80,
    teacher=None,
    local_files_only: bool = True,
) -> dict:
    """Generate teacher stories, train both students, and write results JSON."""
    results_file = Path(results_path)
    synthetic_file = Path(synthetic_path)
    work_path = Path(work_dir)
    out_path = Path(out_dir)
    real_dir = Path(real_data_dir)
    tokenizer_file = Path(tokenizer_path)
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"config file not found: {config_file}")
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
    for name in ("meta.json", "train.bin", "val.bin"):
        if not (real_dir / name).exists():
            raise FileNotFoundError(
                f"missing real TinyStories file: {real_dir / name}"
            )
    if eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {eval_batches}")

    config_summary = {
        "config_path": str(config_file),
        "real_data_dir": str(real_dir),
        "tokenizer_path": str(tokenizer_file),
        "synthetic_path": str(synthetic_file),
        "work_dir": str(work_path),
        "out_dir": str(out_path),
        "model_id": str(model_id),
        "num_stories": int(num_stories),
        "max_steps": max_steps,
        "batch_size": batch_size,
        "eval_batches": int(eval_batches),
        "seed": int(seed),
        "device": str(device),
    }

    need_generation = (not skip_generation) or (not synthetic_file.exists())
    teacher_stats: dict
    teacher_obj = None
    if need_generation:
        teacher_obj = teacher
        if teacher_obj is None:
            teacher_obj = LocalTeacher(
                model_id=model_id,
                device=device,
                batch_size=teacher_batch_size,
                local_files_only=local_files_only,
            )
        available = getattr(teacher_obj, "available", None)
        if callable(available) and not available():
            blocker = getattr(
                teacher_obj, "last_error", "teacher model unavailable"
            )
            return _write_blocked(results_file, str(blocker), config_summary)
        teacher_stats = generate_synthetic_stories(
            teacher_obj,
            num_stories=num_stories,
            max_new_tokens=teacher_max_new_tokens,
            temperature=teacher_temperature,
            top_p=teacher_top_p,
            seed=seed,
            batch_size=teacher_batch_size,
            output_path=synthetic_file,
        )
        teacher_stats["reused_existing"] = False
    else:
        text = synthetic_file.read_text(encoding="utf-8")
        teacher_stats = {
            "num_stories": int(text.count(EOT)),
            "requested_stories": int(num_stories),
            "chars": len(text),
            "mean_chars": (
                len(text) / max(1, text.count(EOT))
            ),
            "output_path": str(synthetic_file),
            "elapsed_s": 0.0,
            "batches": 0,
            "max_new_tokens": int(teacher_max_new_tokens),
            "temperature": float(teacher_temperature),
            "top_p": float(teacher_top_p),
            "batch_size": int(teacher_batch_size),
            "seed": int(seed),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reused_existing": True,
        }

    prepared = prepare_synthetic_dataset(
        synthetic_file, tokenizer_file, real_dir, work_path
    )
    meta = prepared["meta"]
    student_vocab_size = int(meta["vocab_size"])

    base_cfg = load_config(config_file)
    effective_max_steps = (
        int(max_steps) if max_steps is not None else int(base_cfg.train.max_steps)
    )
    effective_batch_size = (
        int(batch_size)
        if batch_size is not None
        else int(base_cfg.train.batch_size)
    )
    if effective_max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {effective_max_steps}")
    if effective_batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {effective_batch_size}")

    def _make_cfg(data_dir: Path, run_out_dir: Path):
        cfg = load_config(config_file)
        cfg.model.vocab_size = student_vocab_size
        cfg.train.data_dir = str(data_dir)
        cfg.train.out_dir = str(run_out_dir)
        cfg.train.max_steps = effective_max_steps
        cfg.train.batch_size = effective_batch_size
        cfg.train.seed = int(seed)
        cfg.train.device = str(device)
        if eval_interval is not None:
            cfg.train.eval_interval = int(eval_interval)
        if eval_iters is not None:
            cfg.train.eval_iters = int(eval_iters)
        if log_interval is not None:
            cfg.train.log_interval = int(log_interval)
        return cfg

    cfg_syn = _make_cfg(work_path / "synthetic", out_path / "synthetic")
    cfg_real = _make_cfg(real_dir, out_path / "real")

    runs: dict[str, dict] = {}
    for name, cfg in (("synthetic", cfg_syn), ("real", cfg_real)):
        train_result = train(cfg)
        run_out_dir = Path(cfg.train.out_dir)
        eval_curve = _read_eval_curve(run_out_dir / "log.csv")
        run_device = resolve_device(cfg.train.device)
        amp_dtype = resolve_amp_dtype(cfg.train.dtype, run_device)
        set_seed(cfg.train.seed)
        final_val_loss = evaluate_checkpoint(
            run_out_dir / "best.pt",
            real_dir / "val.bin",
            cfg.model.block_size,
            effective_batch_size,
            eval_batches,
            run_device,
            amp_dtype,
            cfg.train.seed + 1,
        )
        model, _ = load_model(run_out_dir / "best.pt", run_device)
        tokenizer = BPETokenizer.load(tokenizer_file)
        set_seed(cfg.train.seed)
        sample = generate_text(
            model,
            tokenizer,
            "Once upon a time",
            max_new_tokens=sample_max_new_tokens,
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            device=run_device,
        )
        runs[name] = {
            "data_dir": cfg.train.data_dir,
            "out_dir": cfg.train.out_dir,
            "train_tokens": int(meta["train_tokens"])
            if name == "synthetic"
            else int(
                json.loads((real_dir / "meta.json").read_text(encoding="utf-8")).get(
                    "train_tokens", 0
                )
            ),
            "val_tokens": int(meta["val_tokens"]),
            "best_val_loss": float(train_result["best_val_loss"]),
            "best_step": int(train_result["best_step"]),
            "final_val_loss": float(final_val_loss),
            "final_val_perplexity": float(math.exp(final_val_loss)),
            "elapsed_s": float(train_result["elapsed_s"]),
            "eval_curve": eval_curve,
            "sample": sample,
        }

    syn_run = runs["synthetic"]
    real_run = runs["real"]
    delta = syn_run["final_val_loss"] - real_run["final_val_loss"]
    delta_pct = (
        100.0 * delta / real_run["final_val_loss"]
        if real_run["final_val_loss"] != 0
        else 0.0
    )
    tokens_seen = (
        effective_max_steps
        * effective_batch_size
        * int(base_cfg.train.grad_accum_steps)
        * int(base_cfg.model.block_size)
    )
    teacher_vocab_size = None
    if teacher_obj is not None:
        teacher_vocab_size = getattr(teacher_obj, "vocab_size", None)
    if teacher_vocab_size is None:
        teacher_vocab_size = DEFAULT_TEACHER_VOCAB_SIZE

    distillation_method = {
        "type": "sequence_level_kd",
        "logit_kd_feasible": False,
        "reason": (
            "Teacher Qwen2.5-0.5B-Instruct uses a 151,936-token BPE vocabulary "
            "while the tiny student uses a 1,024-token byte-level BPE trained "
            "from scratch; token ids, token boundaries, and sequence lengths "
            "do not align, so per-token logit matching (KL divergence) is "
            "undefined. The student is trained on teacher-generated text with "
            "standard next-token cross-entropy (sequence-level KD)."
        ),
        "teacher_vocab_size": int(teacher_vocab_size),
        "student_vocab_size": int(student_vocab_size),
    }

    summary = {
        "teacher_model": str(model_id),
        "num_synthetic_stories": int(teacher_stats["num_stories"]),
        "synthetic_chars": int(teacher_stats["chars"]),
        "synthetic_train_tokens": int(meta["train_tokens"]),
        "real_train_tokens": int(runs["real"]["train_tokens"]),
        "val_tokens": int(meta["val_tokens"]),
        "tokens_seen": int(tokens_seen),
        "max_steps": int(effective_max_steps),
        "batch_size": int(effective_batch_size),
        "synthetic_val_loss": float(syn_run["final_val_loss"]),
        "synthetic_val_perplexity": float(syn_run["final_val_perplexity"]),
        "real_val_loss": float(real_run["final_val_loss"]),
        "real_val_perplexity": float(real_run["final_val_perplexity"]),
        "val_loss_delta_synthetic_minus_real": float(delta),
        "val_loss_delta_pct": float(delta_pct),
        "logit_kd_feasible": False,
    }
    verdict = (
        f"Sequence-level KD from {model_id} on "
        f"{teacher_stats['num_stories']} synthetic stories: student val loss "
        f"{syn_run['final_val_loss']:.4f} (ppl "
        f"{syn_run['final_val_perplexity']:.2f}) vs real-data "
        f"{real_run['final_val_loss']:.4f} (ppl "
        f"{real_run['final_val_perplexity']:.2f}); delta {delta:+.4f} nats."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            **config_summary,
            "effective_max_steps": int(effective_max_steps),
            "effective_batch_size": int(effective_batch_size),
            "model": asdict(base_cfg.model),
            "train": asdict(base_cfg.train),
        },
        "distillation_method": distillation_method,
        "teacher_generation": teacher_stats,
        "runs": runs,
        "comparison": {
            "delta_definition": (
                "synthetic - real; positive means real TinyStories gave lower "
                "validation loss"
            ),
            "val_loss_delta": float(delta),
            "val_loss_delta_pct": float(delta_pct),
            "perplexity_ratio": float(
                syn_run["final_val_perplexity"]
                / real_run["final_val_perplexity"]
            ),
            "same_val_set": True,
            "same_token_budget": True,
            "tokens_seen": int(tokens_seen),
            "eval_batches": int(eval_batches),
            "eval_tokens": int(
                eval_batches * effective_batch_size * base_cfg.model.block_size
            ),
        },
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    print("Phase 9 distillation (sequence-level KD)")
    print(
        f"{'run':<10} {'train_tokens':>13} {'val_loss':>10} "
        f"{'perplexity':>11} {'elapsed_s':>10}"
    )
    for name in ("synthetic", "real"):
        run = results["runs"][name]
        print(
            f"{name:<10} {run['train_tokens']:>13,} "
            f"{run['final_val_loss']:>10.4f} "
            f"{run['final_val_perplexity']:>11.3f} "
            f"{run['elapsed_s']:>10.2f}"
        )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 sequence-level distillation experiment."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--real-data-dir", default=DEFAULT_REAL_DATA_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--synthetic-path", default=DEFAULT_SYNTHETIC_PATH)
    parser.add_argument("--work-dir", default="data/phase9")
    parser.add_argument("--out-dir", default="checkpoints/phase9/distill")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--num-stories", type=int, default=DEFAULT_NUM_STORIES)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--teacher-batch-size", type=int, default=64)
    parser.add_argument("--teacher-max-new-tokens", type=int, default=80)
    parser.add_argument("--teacher-temperature", type=float, default=0.8)
    parser.add_argument("--teacher-top-p", type=float, default=0.95)
    parser.add_argument("--sample-max-new-tokens", type=int, default=80)
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="reuse an existing synthetic.txt instead of calling the teacher",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_distillation(
            config_path=args.config,
            real_data_dir=args.real_data_dir,
            tokenizer_path=args.tokenizer,
            synthetic_path=args.synthetic_path,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            results_path=args.results,
            num_stories=args.num_stories,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            eval_batches=args.eval_batches,
            eval_interval=args.eval_interval,
            eval_iters=args.eval_iters,
            log_interval=args.log_interval,
            seed=args.seed,
            device=args.device,
            model_id=args.model_id,
            teacher_batch_size=args.teacher_batch_size,
            teacher_max_new_tokens=args.teacher_max_new_tokens,
            teacher_temperature=args.teacher_temperature,
            teacher_top_p=args.teacher_top_p,
            skip_generation=args.skip_generation,
            sample_max_new_tokens=args.sample_max_new_tokens,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
