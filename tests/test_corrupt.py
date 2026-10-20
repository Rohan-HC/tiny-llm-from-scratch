from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SEP = "<|endoftext|>"


def _load_modules():
    # Load clean.py and corrupt.py under a synthetic package so relative imports
    # work without executing tiny_llm/__init__.py, which eagerly imports torch.
    pkg_name = "tiny_llm_corrupt_under_test"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(SRC / "tiny_llm")]
    sys.modules[pkg_name] = pkg
    modules = {}
    for name in ("clean", "corrupt"):
        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.{name}", SRC / "tiny_llm" / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules["clean"], modules["corrupt"]


clean, corrupt = _load_modules()
corrupt_corpus = corrupt.corrupt_corpus

_VOCAB = (
    "amber basket candle daisy ember feather garden harbor ivory jasmine "
    "kettle lantern meadow nectar orchard pebble quartz ribbon saddle thistle "
    "umbrella valley willow yonder zephyr acorn brook clover drift elm fable "
    "glade hollow inlet juniper knoll lilac moss nook olive pine quill reed "
    "spruce twig upland vine wren yarrow zenith"
).split()


def _story(seed: int, n_words: int) -> str:
    rng = random.Random(seed)
    middle = [rng.choice(_VOCAB) for _ in range(n_words - 4)]
    return " ".join(["Once", "upon", "a"] + middle + ["glad"]) + "."


def _one_word_apart(a: str, b: str) -> bool:
    wa, wb = a.split(), b.split()
    if len(wa) != len(wb) or wa == wb:
        return False
    diffs = [i for i, (x, y) in enumerate(zip(wa, wb)) if x != y]
    return len(diffs) == 1 and 0 < diffs[0] < len(wa) - 1


def _truncated_source(doc: str, docs: list[str]) -> str | None:
    for raw in docs:
        if len(doc) < len(raw) and raw.startswith(doc):
            return raw
        if (
            doc.endswith(" and")
            and len(doc) - 4 < len(raw)
            and raw.startswith(doc[:-4])
        ):
            return raw
    return None


@pytest.fixture(scope="module")
def corrupted_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("corrupt")
    cleaned = base / "cleaned"
    cleaned.mkdir()
    # 80-120 words keeps every 40-70% truncation at >= 30 words, so truncated
    # noise is dropped by truncation_filter rather than length_filter.
    docs = [_story(i, 80 + (i % 41)) for i in range(60)]
    (cleaned / "train_raw.txt").write_bytes(SEP.join(docs).encode("utf-8"))
    val_docs = [_story(1000 + i, 90) for i in range(5)]
    (cleaned / "val.txt").write_bytes(SEP.join(val_docs).encode("utf-8"))
    out_dir = base / "corrupted"
    report = corrupt_corpus(
        cleaned_dir=cleaned, out_dir=out_dir, noise_rate=0.10, seed=1337
    )
    return {
        "cleaned": cleaned,
        "out": out_dir,
        "report": report,
        "docs": docs,
        "val_docs": val_docs,
    }


def test_injected_noise_counts(corrupted_run):
    report = corrupted_run["report"]
    noise = report["injected_noise"]
    n_raw = len(corrupted_run["docs"])
    assert noise["total"] == int(round(0.10 * n_raw)) == 6
    assert noise["rate"] == 0.10
    assert set(noise["by_type"]) == {
        "exact_duplicate",
        "near_duplicate",
        "boilerplate",
        "truncated",
        "repetitive",
    }
    assert sum(noise["by_type"].values()) == noise["total"]
    assert noise["by_type"] == {
        "exact_duplicate": 2,
        "near_duplicate": 1,
        "boilerplate": 1,
        "truncated": 1,
        "repetitive": 1,
    }


def test_allocate_counts_sums_and_proportions():
    counts = corrupt._allocate_counts(2487, corrupt.NOISE_TYPES)
    assert sum(counts.values()) == 2487
    assert counts == {
        "exact_duplicate": 746,
        "near_duplicate": 498,
        "boilerplate": 497,
        "truncated": 373,
        "repetitive": 373,
    }


def test_all_noise_types_present_in_train_raw(corrupted_run):
    docs = corrupted_run["docs"]
    raw_set = set(docs)
    train_raw_text = (
        (corrupted_run["out"] / "train_raw.txt").read_bytes().decode("utf-8")
    )
    corrupted_docs = train_raw_text.split(SEP)
    assert len(corrupted_docs) == len(docs) + 6
    assert all(doc and doc == doc.strip() for doc in corrupted_docs)

    boilerplate_docs = [
        doc for doc in corrupted_docs if doc.endswith(corrupt.BOILERPLATE_SUFFIX)
    ]
    assert len(boilerplate_docs) == 1
    assert "Subscribe to our newsletter!" in boilerplate_docs[0]
    assert "https://example.com" in boilerplate_docs[0]
    assert boilerplate_docs[0][-1] == "."

    repetitive_docs = [
        doc for doc in corrupted_docs if doc == corrupt.REPETITIVE_DOC
    ]
    assert len(repetitive_docs) == 1
    words = repetitive_docs[0].lower().split()
    assert len(words) >= 30
    assert len(set(words)) / len(words) < 0.25

    counts = Counter(corrupted_docs)
    duplicated = [doc for doc, count in counts.items() if count >= 2]
    assert 1 <= len(duplicated) <= 2
    assert all(doc in raw_set for doc in duplicated)
    assert sum(count - 1 for count in counts.values() if count >= 2) == 2

    near_pairs = [
        (doc, raw)
        for doc in corrupted_docs
        if doc not in raw_set
        for raw in docs
        if _one_word_apart(doc, raw)
    ]
    assert len(near_pairs) == 1

    truncated = []
    for doc in corrupted_docs:
        if doc in raw_set:
            continue
        source = _truncated_source(doc, docs)
        if source is not None:
            truncated.append((doc, source))
    assert len(truncated) == 1
    doc, source = truncated[0]
    assert doc[-1].isalpha()
    if source.startswith(doc):
        cut_words = len(doc.split())
    else:
        assert doc.endswith(" and")
        cut_words = len(doc.split()) - 1
    source_words = len(source.split())
    assert int(0.4 * source_words) <= cut_words <= int(0.7 * source_words)


def test_cleaning_removes_all_noise(corrupted_run):
    report = corrupted_run["report"]
    docs = corrupted_run["docs"]
    out_dir = corrupted_run["out"]
    clean_docs = (out_dir / "train.txt").read_bytes().decode("utf-8").split(SEP)
    assert len(clean_docs) == len(docs) == 60
    assert report["train"]["clean_docs"] == len(docs)
    assert report["train"]["raw_docs"] == len(docs) + 6
    assert report["train"]["removed_docs"] == 6
    assert report["train"]["removed_fraction"] == pytest.approx(6 / 66)

    raw_set = set(docs)
    for doc in clean_docs:
        assert doc in raw_set or any(_one_word_apart(doc, raw) for raw in docs)

    stage_drops = {stage["name"]: stage["dropped"] for stage in report["stages"]}
    assert stage_drops == {
        "length_filter": 0,
        "truncation_filter": 1,
        "boilerplate_filter": 1,
        "repetition_filter": 1,
        "exact_dedup": 2,
        "near_dedup": 1,
    }
    assert report["near_dedup"] == {
        "candidate_pairs": 1,
        "duplicate_pairs": 1,
        "clusters": 1,
        "docs_removed": 1,
    }


def test_val_bytes_identical_and_report_schema(corrupted_run):
    cleaned = corrupted_run["cleaned"]
    out_dir = corrupted_run["out"]
    report = corrupted_run["report"]

    val_bytes = (cleaned / "val.txt").read_bytes()
    assert (out_dir / "val.txt").read_bytes() == val_bytes
    val_text = val_bytes.decode("utf-8")
    val_docs = [d for d in (part.strip() for part in val_text.split(SEP)) if d]
    assert report["val"] == {
        "docs": len(val_docs),
        "chars": len(val_text),
        "bytes": len(val_bytes),
    }
    assert report["val"]["docs"] == 5

    assert set(report) == {
        "input",
        "seed",
        "val_fraction",
        "params",
        "split",
        "stages",
        "near_dedup",
        "train",
        "val",
        "injected_noise",
    }
    assert report["input"] == str(cleaned)
    assert report["seed"] == 1337
    assert report["val_fraction"] == 0.1
    assert report["params"] == {
        "min_words": 30,
        "max_words": 1000,
        "near_dup_threshold": 0.8,
        "shingle_size": 5,
        "num_hashes": 128,
        "bands": 16,
        "rows": 8,
    }
    assert report["split"] == {"total_docs": 71, "train_docs": 66, "val_docs": 5}

    train_raw_text = (out_dir / "train_raw.txt").read_bytes().decode("utf-8")
    train_text = (out_dir / "train.txt").read_bytes().decode("utf-8")
    tr = report["train"]
    assert set(tr) == {
        "raw_docs",
        "raw_chars",
        "raw_bytes",
        "clean_docs",
        "clean_chars",
        "clean_bytes",
        "removed_docs",
        "removed_fraction",
    }
    assert tr["raw_docs"] == 66
    assert tr["raw_chars"] == len(train_raw_text)
    assert tr["raw_bytes"] == len(train_raw_text.encode("utf-8"))
    assert tr["clean_docs"] == 60
    assert tr["clean_chars"] == len(train_text)
    assert tr["clean_bytes"] == len(train_text.encode("utf-8"))
    assert tr["removed_docs"] == tr["raw_docs"] - tr["clean_docs"]
    assert tr["removed_docs"] == sum(
        stage["dropped"] for stage in report["stages"]
    )
    assert tr["removed_fraction"] == pytest.approx(
        tr["removed_docs"] / tr["raw_docs"]
    )

    stage_names = [stage["name"] for stage in report["stages"]]
    assert stage_names == [
        "length_filter",
        "truncation_filter",
        "boilerplate_filter",
        "repetition_filter",
        "exact_dedup",
        "near_dedup",
    ]
    prev = report["split"]["train_docs"]
    for stage in report["stages"]:
        assert set(stage) == {"name", "input_docs", "dropped", "remaining_docs"}
        assert stage["input_docs"] == prev
        assert stage["input_docs"] - stage["dropped"] == stage["remaining_docs"]
        prev = stage["remaining_docs"]
    assert prev == report["train"]["clean_docs"]

    noise = report["injected_noise"]
    assert set(noise) == {"total", "rate", "by_type"}
    assert noise["total"] == 6
    assert noise["rate"] == 0.1
    assert sum(noise["by_type"].values()) == noise["total"]

    saved = json.loads(
        (out_dir / "cleaning_report.json").read_bytes().decode("utf-8")
    )
    assert saved == report
    examples = json.loads(
        (out_dir / "removed_examples.json").read_bytes().decode("utf-8")
    )
    assert set(examples) == set(stage_names)
    for snippets in examples.values():
        assert isinstance(snippets, list)
        assert len(snippets) <= 3
        assert all(
            isinstance(snippet, str) and len(snippet) <= 200
            for snippet in snippets
        )
    assert len(examples["length_filter"]) == 0
    assert len(examples["truncation_filter"]) == 1
    assert len(examples["boilerplate_filter"]) == 1
    assert len(examples["repetition_filter"]) == 1
    assert len(examples["exact_dedup"]) == 2
    assert len(examples["near_dedup"]) == 1


def test_clean_documents_matches_clean_corpus(corrupted_run, tmp_path):
    cleaned = corrupted_run["cleaned"]
    raw_text = (cleaned / "train_raw.txt").read_bytes().decode("utf-8")
    docs = [d.strip() for d in raw_text.split(SEP) if d.strip()]
    clean_docs, stages, near_stats, removed_examples = clean.clean_documents(
        docs, seed=1337
    )
    out_dir = tmp_path / "clean_out"
    report = clean.clean_corpus(
        cleaned / "train_raw.txt", out_dir, val_fraction=0.0, seed=1337
    )
    assert clean_docs == (
        (out_dir / "train.txt").read_bytes().decode("utf-8").split(SEP)
    )
    assert stages == report["stages"]
    assert near_stats == report["near_dedup"]
    assert removed_examples == json.loads(
        (out_dir / "removed_examples.json").read_bytes().decode("utf-8")
    )


def test_clean_documents_validates_params():
    with pytest.raises(ValueError, match="bands"):
        clean.clean_documents(
            ["Once upon a time."], num_hashes=128, bands=16, rows=4
        )
    with pytest.raises(ValueError, match="min_words"):
        clean.clean_documents(["Once upon a time."], min_words=-1)


def test_report_schema_matches_clean_corpus(corrupted_run, tmp_path):
    cleaned = corrupted_run["cleaned"]
    clean_out = tmp_path / "clean_out"
    clean_report = clean.clean_corpus(
        cleaned / "train_raw.txt", clean_out, val_fraction=0.0, seed=1337
    )
    corrupt_report = corrupted_run["report"]
    assert set(corrupt_report) == set(clean_report) | {"injected_noise"}
    assert set(corrupt_report["params"]) == set(clean_report["params"])
    assert set(corrupt_report["split"]) == set(clean_report["split"])
    assert set(corrupt_report["train"]) == set(clean_report["train"])
    assert set(corrupt_report["val"]) == set(clean_report["val"])
    assert set(corrupt_report["near_dedup"]) == set(clean_report["near_dedup"])
    assert [stage["name"] for stage in corrupt_report["stages"]] == [
        stage["name"] for stage in clean_report["stages"]
    ]
    for stage, clean_stage in zip(
        corrupt_report["stages"], clean_report["stages"]
    ):
        assert set(stage) == set(clean_stage)


def test_determinism(corrupted_run, tmp_path):
    out1 = corrupted_run["out"]
    out2 = tmp_path / "out2"
    report2 = corrupt_corpus(
        cleaned_dir=corrupted_run["cleaned"],
        out_dir=out2,
        noise_rate=0.10,
        seed=1337,
    )
    assert report2 == corrupted_run["report"]
    for name in (
        "train_raw.txt",
        "train.txt",
        "val.txt",
        "cleaning_report.json",
        "removed_examples.json",
    ):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()


def test_noise_rate_zero_injects_nothing(corrupted_run, tmp_path):
    out_dir = tmp_path / "zero"
    report = corrupt_corpus(
        cleaned_dir=corrupted_run["cleaned"],
        out_dir=out_dir,
        noise_rate=0.0,
        seed=1337,
    )
    assert report["injected_noise"]["total"] == 0
    assert report["injected_noise"]["by_type"] == {
        "exact_duplicate": 0,
        "near_duplicate": 0,
        "boilerplate": 0,
        "truncated": 0,
        "repetitive": 0,
    }
    assert report["train"]["raw_docs"] == 60
    assert report["train"]["clean_docs"] == 60
    assert report["train"]["removed_docs"] == 0
    assert all(stage["dropped"] == 0 for stage in report["stages"])


@pytest.mark.parametrize("bad_rate", [-0.1, 1.1, 2.0, float("nan"), "0.1"])
def test_invalid_noise_rate_raises(corrupted_run, tmp_path, bad_rate):
    out_dir = tmp_path / "bad"
    with pytest.raises(ValueError, match="noise_rate"):
        corrupt_corpus(
            cleaned_dir=corrupted_run["cleaned"],
            out_dir=out_dir,
            noise_rate=bad_rate,
        )
    assert not out_dir.exists()


def test_cli_main_rejects_invalid_noise_rate(corrupted_run, tmp_path):
    out_dir = tmp_path / "bad_cli"
    with pytest.raises(SystemExit, match="noise_rate"):
        corrupt.main(
            [
                "--cleaned-dir",
                str(corrupted_run["cleaned"]),
                "--out-dir",
                str(out_dir),
                "--noise-rate",
                "1.5",
            ]
        )
    assert not out_dir.exists()


def test_missing_input_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m tiny_llm.clean"):
        corrupt_corpus(
            cleaned_dir=tmp_path / "missing", out_dir=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


def test_missing_val_raises(tmp_path):
    cleaned = tmp_path / "cleaned"
    cleaned.mkdir()
    (cleaned / "train_raw.txt").write_bytes(b"Once upon a time.")
    with pytest.raises(FileNotFoundError, match="val.txt"):
        corrupt_corpus(cleaned_dir=cleaned, out_dir=tmp_path / "out")


def test_cli_subprocess_runs(corrupted_run, tmp_path):
    out_dir = tmp_path / "cli_out"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tiny_llm.corrupt",
            "--cleaned-dir",
            str(corrupted_run["cleaned"]),
            "--out-dir",
            str(out_dir),
            "--noise-rate",
            "0.10",
            "--seed",
            "1337",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for name in (
        "train_raw.txt",
        "train.txt",
        "val.txt",
        "cleaning_report.json",
        "removed_examples.json",
    ):
        assert (out_dir / name).exists()
    report = json.loads(
        (out_dir / "cleaning_report.json").read_bytes().decode("utf-8")
    )
    assert report["injected_noise"]["total"] == 6
    assert report["train"]["clean_docs"] == 60
    assert "injected noise" in result.stdout
    assert "exact_duplicate" in result.stdout
    assert "truncation_filter" in result.stdout
