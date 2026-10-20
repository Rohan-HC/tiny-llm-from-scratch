"""Inject controlled synthetic noise into a cleaned corpus and re-clean it.

The Phase 2 ablation injects known noise types into the raw training split,
runs the same cleaning pipeline, and writes the corrupted corpus plus a
cleaning report in the same schema as ``tiny_llm.clean`` so the existing
experiment harness and report renderer can consume it.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from .clean import clean_documents

SEPARATOR = "<|endoftext|>"

NOISE_TYPES = (
    ("exact_duplicate", 0.30),
    ("near_duplicate", 0.20),
    ("boilerplate", 0.20),
    ("truncated", 0.15),
    ("repetitive", 0.15),
)

BOILERPLATE_SUFFIX = (
    " Subscribe to our newsletter! Click here to read more at "
    "https://example.com today."
)

REPETITIVE_DOC = (
    "Once upon a time, " + "the little cat ran and ran. " * 20
).strip()

_REPLACEMENT_WORDS = ("very", "really", "quite", "rather", "somewhat")


def _allocate_counts(
    total: int, weights: tuple[tuple[str, float], ...]
) -> dict[str, int]:
    """Allocate ``total`` items across weighted buckets using largest remainder."""
    exact = [(name, total * weight) for name, weight in weights]
    counts = {name: int(value) for name, value in exact}
    remainder = total - sum(counts.values())
    order = sorted(
        range(len(exact)),
        key=lambda i: (-(exact[i][1] - counts[exact[i][0]]), i),
    )
    for i in order[:remainder]:
        counts[exact[i][0]] += 1
    return counts


def _near_duplicate(doc: str, rng: random.Random) -> str:
    words = doc.split()
    if len(words) < 3:
        return doc
    position = rng.randint(1, len(words) - 2)
    original = words[position]
    choices = [word for word in _REPLACEMENT_WORDS if word != original.lower()]
    words[position] = rng.choice(choices)
    return " ".join(words)


def _truncated(doc: str, rng: random.Random) -> str:
    words = doc.split()
    if len(words) < 2:
        return doc
    low = max(1, int(0.4 * len(words)))
    high = max(low, int(0.7 * len(words)))
    cut = min(rng.randint(low, high), len(words) - 1)
    piece = " ".join(words[:cut])
    if not piece or not piece[-1].isalpha():
        piece = f"{piece} and".strip()
    return piece


def _print_summary(report: dict, out_dir: Path, elapsed: float) -> None:
    noise = report["injected_noise"]
    split = report["split"]
    print(f"Corrupted {report['input']} -> {out_dir}")
    print(
        f"  injected noise: {noise['total']:,} docs "
        f"(rate {noise['rate']:.1%})"
    )
    for name, count in noise["by_type"].items():
        print(f"    {name:<16} {count:>7,}")
    print(
        f"  split: {split['total_docs']:,} docs "
        f"(train {split['train_docs']:,} / val {split['val_docs']:,})"
    )
    print(f"  {'stage':<20} {'input':>9} {'dropped':>9} {'remaining':>10}")
    for stage in report["stages"]:
        print(
            f"  {stage['name']:<20} {stage['input_docs']:>9,} "
            f"{stage['dropped']:>9,} {stage['remaining_docs']:>10,}"
        )
    nd = report["near_dedup"]
    print(
        f"  near_dedup: {nd['candidate_pairs']:,} candidate pairs, "
        f"{nd['duplicate_pairs']:,} duplicate pairs, {nd['clusters']:,} clusters, "
        f"{nd['docs_removed']:,} docs removed"
    )
    tr = report["train"]
    print(
        f"  train: {tr['raw_docs']:,} raw docs ({tr['raw_chars']:,} chars, "
        f"{tr['raw_bytes']:,} bytes) -> {tr['clean_docs']:,} clean docs "
        f"({tr['clean_chars']:,} chars, {tr['clean_bytes']:,} bytes), "
        f"removed {tr['removed_fraction']:.1%}"
    )
    va = report["val"]
    print(
        f"  val:   {va['docs']:,} docs ({va['chars']:,} chars, {va['bytes']:,} bytes)"
    )
    print(f"  time:  {elapsed:.2f}s")


def corrupt_corpus(
    cleaned_dir="data/cleaned",
    out_dir="data/corrupted",
    noise_rate: float = 0.10,
    seed: int = 1337,
) -> dict:
    """Inject synthetic noise into the raw train split and re-run cleaning.

    Reads ``train_raw.txt`` and ``val.txt`` from ``cleaned_dir``, adds
    ``int(round(noise_rate * n_raw))`` synthetic noise documents, shuffles
    them with the raw training documents, and runs ``clean_documents`` on the
    corrupted training split. Writes ``train_raw.txt``, ``train.txt``,
    ``val.txt``, ``cleaning_report.json``, and ``removed_examples.json`` to
    ``out_dir`` and returns the report dict.
    """
    if isinstance(noise_rate, bool) or not isinstance(noise_rate, (int, float)):
        raise ValueError(f"noise_rate must be a number in [0, 1], got {noise_rate!r}")
    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError(f"noise_rate must be in [0, 1], got {noise_rate}")

    cleaned_path = Path(cleaned_dir).expanduser()
    out_path = Path(out_dir).expanduser()
    train_raw_path = cleaned_path / "train_raw.txt"
    val_path = cleaned_path / "val.txt"
    for path in (train_raw_path, val_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"missing input file: {path} "
                "(generate it with `python -m tiny_llm.clean`)"
            )

    t0 = time.perf_counter()
    raw_text = train_raw_path.read_bytes().decode("utf-8")
    raw_docs = [d.strip() for d in raw_text.split(SEPARATOR)]
    raw_docs = [d for d in raw_docs if d]

    val_bytes = val_path.read_bytes()
    val_text = val_bytes.decode("utf-8")
    val_docs = [d.strip() for d in val_text.split(SEPARATOR)]
    val_docs = [d for d in val_docs if d]

    n_raw = len(raw_docs)
    n_noise = int(round(noise_rate * n_raw))
    by_type = _allocate_counts(n_noise, NOISE_TYPES)

    rng = random.Random(seed)
    noise_docs: list[str] = []
    long_docs = [d for d in raw_docs if len(d.split()) >= 80]
    if not long_docs:
        long_docs = [d for d in raw_docs if len(d.split()) >= 3] or raw_docs
    for _ in range(by_type["exact_duplicate"]):
        noise_docs.append(rng.choice(raw_docs))
    for _ in range(by_type["near_duplicate"]):
        noise_docs.append(_near_duplicate(rng.choice(long_docs), rng))
    for _ in range(by_type["boilerplate"]):
        noise_docs.append(rng.choice(raw_docs) + BOILERPLATE_SUFFIX)
    for _ in range(by_type["truncated"]):
        noise_docs.append(_truncated(rng.choice(raw_docs), rng))
    for _ in range(by_type["repetitive"]):
        noise_docs.append(REPETITIVE_DOC)

    corrupted_docs = raw_docs + noise_docs
    random.Random(seed + 1).shuffle(corrupted_docs)

    clean_docs, stages, near_stats, removed_examples = clean_documents(
        corrupted_docs, seed=seed
    )

    train_raw_text = SEPARATOR.join(corrupted_docs)
    train_text = SEPARATOR.join(clean_docs)
    train_raw_bytes = train_raw_text.encode("utf-8")
    train_bytes = train_text.encode("utf-8")

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "train_raw.txt").write_bytes(train_raw_bytes)
    (out_path / "train.txt").write_bytes(train_bytes)
    (out_path / "val.txt").write_bytes(val_bytes)

    raw_count = len(corrupted_docs)
    clean_count = len(clean_docs)
    removed_docs = raw_count - clean_count
    report = {
        "input": str(cleaned_dir),
        "seed": seed,
        "val_fraction": 0.1,
        "params": {
            "min_words": 30,
            "max_words": 1000,
            "near_dup_threshold": 0.8,
            "shingle_size": 5,
            "num_hashes": 128,
            "bands": 16,
            "rows": 8,
        },
        "split": {
            "total_docs": raw_count + len(val_docs),
            "train_docs": raw_count,
            "val_docs": len(val_docs),
        },
        "stages": stages,
        "near_dedup": near_stats,
        "train": {
            "raw_docs": raw_count,
            "raw_chars": len(train_raw_text),
            "raw_bytes": len(train_raw_bytes),
            "clean_docs": clean_count,
            "clean_chars": len(train_text),
            "clean_bytes": len(train_bytes),
            "removed_docs": removed_docs,
            "removed_fraction": removed_docs / raw_count if raw_count else 0.0,
        },
        "val": {
            "docs": len(val_docs),
            "chars": len(val_text),
            "bytes": len(val_bytes),
        },
        "injected_noise": {
            "total": n_noise,
            "rate": float(noise_rate),
            "by_type": by_type,
        },
    }
    (out_path / "cleaning_report.json").write_bytes(
        (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    (out_path / "removed_examples.json").write_bytes(
        (json.dumps(removed_examples, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
    )

    elapsed = time.perf_counter() - t0
    _print_summary(report, out_path, elapsed)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Inject synthetic noise into a cleaned corpus and re-run cleaning."
    )
    parser.add_argument(
        "--cleaned-dir",
        default="data/cleaned",
        help="directory with train_raw.txt and val.txt (default: data/cleaned)",
    )
    parser.add_argument(
        "--out-dir",
        default="data/corrupted",
        help="output directory (default: data/corrupted)",
    )
    parser.add_argument(
        "--noise-rate",
        type=float,
        default=0.10,
        help="fraction of raw training docs to add as noise (default: 0.10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed for noise injection and cleaning (default: 1337)",
    )
    args = parser.parse_args(argv)
    try:
        corrupt_corpus(
            cleaned_dir=args.cleaned_dir,
            out_dir=args.out_dir,
            noise_rate=args.noise_rate,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
