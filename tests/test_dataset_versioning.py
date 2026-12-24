"""Tests for the Phase 10 dataset versioning module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_llm import dataset_versioning as dv
from tiny_llm.dataset_versioning import (
    DEFAULT_RESULTS,
    SPLITS,
    DatasetRegistry,
    DatasetVersion,
    assign_splits,
    build_manifest,
    build_parser,
    canonical_json,
    check_leakage,
    content_hash,
    diff_records,
    jsonl_text,
    main,
    near_duplicate_similarity,
    read_jsonl,
    split_counts,
    split_records,
    write_jsonl,
)


def _records(n: int = 30) -> list[dict]:
    categories = ["alpha", "beta", "gamma"]
    return [
        {
            "id": f"r{i:03d}",
            "category": categories[i % len(categories)],
            "text": f"record number {i} about topic {i % 5}",
        }
        for i in range(n)
    ]


def _fixed_clock():
    counter = {"n": 0}

    def clock() -> str:
        counter["n"] += 1
        return f"2026-01-01T00:00:{counter['n']:02d}+00:00"

    return clock


# --- canonical JSONL and hashing -------------------------------------------


def test_canonical_json_and_jsonl_roundtrip(tmp_path):
    records = [
        {"id": "a", "nested": {"b": 2, "a": 1}, "text": "caf\u00e9 \U0001f436"},
        {"id": "b", "text": "plain"},
    ]
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    text = jsonl_text(records)
    assert text.endswith("\n")
    assert len(text.splitlines()) == 2
    assert jsonl_text([]) == ""
    path = write_jsonl(tmp_path / "nested" / "data.jsonl", records)
    assert path.exists()
    assert read_jsonl(path) == records
    assert read_jsonl(path)[0]["nested"] == {"a": 1, "b": 2}


def test_read_jsonl_skips_blank_lines_and_rejects_bad_lines(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id":"a"}\n\n{"id":"b"}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"id": "a"}, {"id": "b"}]
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        read_jsonl(path)
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        read_jsonl(path)


def test_content_hash_deterministic_and_sensitive():
    records = [{"id": "a", "x": 1}, {"id": "b", "x": 2}]
    same = [{"x": 1, "id": "a"}, {"x": 2, "id": "b"}]
    assert content_hash(records) == content_hash(same)
    assert len(content_hash(records)) == 64
    assert content_hash(records) != content_hash(records[:1])
    assert content_hash(records) != content_hash(list(reversed(records)))
    changed = [{"id": "a", "x": 1}, {"id": "b", "x": 3}]
    assert content_hash(records) != content_hash(changed)


# --- diffs -----------------------------------------------------------------


def test_diff_records_added_removed_changed_unchanged():
    old = [
        {"id": "a", "value": 1, "split": "train"},
        {"id": "b", "value": 2, "split": "val"},
        {"id": "c", "value": 3, "split": "train"},
    ]
    new = [
        {"id": "a", "value": 1, "split": "val"},
        {"id": "b", "value": 20, "split": "val"},
        {"id": "d", "value": 4, "split": "train"},
    ]
    diff = diff_records(old, new)
    assert diff["added"] == ["d"]
    assert diff["removed"] == ["c"]
    assert diff["unchanged"] == 0
    assert len(diff["changed"]) == 2
    changed_by_id = {row["id"]: row["fields"] for row in diff["changed"]}
    assert changed_by_id["a"] == {
        "split": {"old": "train", "new": "val"}
    }
    assert changed_by_id["b"] == {"value": {"old": 2, "new": 20}}
    assert diff["summary"] == {
        "added": 1,
        "removed": 1,
        "changed": 2,
        "unchanged": 0,
        "total_old": 3,
        "total_new": 3,
        "order_changed": True,
    }
    ignored = diff_records(old, new, ignore_fields=("split",))
    assert ignored["summary"]["changed"] == 1
    assert ignored["changed"][0]["id"] == "b"


def test_diff_records_unchanged_and_order_changed():
    old = [{"id": "a", "v": 1}, {"id": "b", "v": 2}]
    new = [{"id": "b", "v": 2}, {"id": "a", "v": 1}]
    diff = diff_records(old, new)
    assert diff["added"] == []
    assert diff["removed"] == []
    assert diff["changed"] == []
    assert diff["unchanged"] == 2
    assert diff["order_changed"] is True
    assert diff["summary"]["order_changed"] is True


def test_diff_records_key_and_errors():
    old = [{"case_id": "c1", "v": 1}]
    new = [{"case_id": "c1", "v": 2}]
    diff = diff_records(old, new, key="case_id")
    assert diff["changed"][0]["id"] == "c1"
    with pytest.raises(ValueError, match="duplicate record key"):
        diff_records(
            [{"id": "a"}, {"id": "a"}], [{"id": "a"}]
        )
    with pytest.raises(ValueError, match="missing key field"):
        diff_records([{"v": 1}], [{"v": 2}], key="id")


def test_diff_records_without_id_uses_content_key():
    old = [{"text": "hello"}]
    new = [{"text": "hello"}, {"text": "world"}]
    diff = diff_records(old, new)
    assert diff["summary"]["added"] == 1
    assert diff["summary"]["removed"] == 0
    assert diff["summary"]["unchanged"] == 1


# --- splits ----------------------------------------------------------------


def test_assign_splits_deterministic_and_counts():
    records = _records(30)
    first = assign_splits(records, seed=1337, stratify_key="category")
    second = assign_splits(records, seed=1337, stratify_key="category")
    assert first == second
    assert all("split" not in record for record in records)
    counts = split_counts(first)
    assert set(counts) == set(SPLITS)
    assert sum(counts.values()) == 30
    assert counts["train"] > counts["val"] > 0
    assert counts["held_out"] > 0
    other = assign_splits(records, seed=7, stratify_key="category")
    assert [r["split"] for r in first] != [r["split"] for r in other]


def test_assign_splits_small_groups():
    one = assign_splits([{"id": "a"}])
    assert one[0]["split"] == "train"
    two = assign_splits([{"id": "a"}, {"id": "b"}])
    assert sorted(r["split"] for r in two) == ["train", "val"]
    three = assign_splits(
        [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    )
    assert sorted(r["split"] for r in three) == [
        "held_out",
        "train",
        "val",
    ]
    ten = assign_splits(_records(10), seed=1337)
    counts = split_counts(ten)
    assert counts == {"train": 7, "val": 2, "held_out": 1}


def test_assign_splits_preserve_existing():
    records = [
        {"id": "a", "split": "held_out"},
        {"id": "b"},
        {"id": "c"},
        {"id": "d"},
    ]
    preserved = assign_splits(records, seed=1337, preserve_existing=True)
    assert preserved[0]["split"] == "held_out"
    assert all(record["split"] in SPLITS for record in preserved)
    reassigned = assign_splits(
        records, seed=1337, preserve_existing=False
    )
    assert all(record["split"] in SPLITS for record in reassigned)
    assert sum(1 for r in reassigned if r["split"] == "held_out") >= 1


def test_assign_splits_validation():
    with pytest.raises(ValueError, match="non-negative"):
        assign_splits([{"id": "a"}], train_ratio=-1)
    with pytest.raises(ValueError, match="positive"):
        assign_splits(
            [{"id": "a"}],
            train_ratio=0,
            val_ratio=0,
            held_out_ratio=0,
        )
    with pytest.raises(ValueError, match="JSON object"):
        assign_splits(["not a record"])


def test_split_records_and_split_counts():
    records = _records(12)
    grouped = split_records(records, seed=1337, stratify_key="category")
    assert set(grouped) == set(SPLITS)
    assert sum(len(items) for items in grouped.values()) == 12
    for split_name, items in grouped.items():
        assert all(item["split"] == split_name for item in items)
    counts = split_counts(
        [{"id": "a", "split": "train"}, {"id": "b"}]
    )
    assert counts == {
        "train": 1,
        "val": 0,
        "held_out": 0,
        "unassigned": 1,
    }


# --- leakage ---------------------------------------------------------------


def test_near_duplicate_similarity():
    assert near_duplicate_similarity("Hello  World", "hello world") == 1.0
    assert near_duplicate_similarity("dog cat", "apple orange") == 0.0
    assert near_duplicate_similarity("", "") == 1.0
    assert near_duplicate_similarity("", "dog") == 0.0
    similarity = near_duplicate_similarity(
        "search for a story about a dog",
        "search for a story about a cat",
    )
    assert 0.5 < similarity < 0.8


def test_check_leakage_exact_and_near():
    records = [
        {"id": "t1", "split": "train", "query": "What is 12 * 7?"},
        {"id": "t2", "split": "train", "query": "search for a story about a dog"},
        {"id": "t3", "split": "train", "query": "calculate 2 + 2"},
        {"id": "v1", "split": "val", "query": "what is 12 * 7?"},
        {"id": "v2", "split": "val", "query": "search for a story about a cat"},
        {"id": "h1", "split": "held_out", "query": "tell me about planets"},
        {"id": "u1", "query": "unassigned"},
    ]
    result = check_leakage(records, near_dup_threshold=0.7)
    assert result["checked"] == {
        "train": 3,
        "eval": 3,
        "unassigned": 1,
    }
    assert len(result["exact_duplicates"]) == 1
    assert result["exact_duplicates"][0]["train_id"] == "t1"
    assert result["exact_duplicates"][0]["eval_id"] == "v1"
    assert len(result["near_duplicates"]) == 1
    assert result["near_duplicates"][0]["train_id"] == "t2"
    assert result["near_duplicates"][0]["eval_id"] == "v2"
    assert result["leakage_count"] == 2
    assert result["has_leakage"] is True


def test_check_leakage_no_leakage_and_threshold():
    records = [
        {"id": "t1", "split": "train", "query": "alpha beta gamma"},
        {"id": "v1", "split": "val", "query": "delta epsilon zeta"},
        {"id": "h1", "split": "held_out", "query": "eta theta iota"},
    ]
    result = check_leakage(records)
    assert result["leakage_count"] == 0
    assert result["has_leakage"] is False
    near = [
        {"id": "t1", "split": "train", "query": "a b c d e"},
        {"id": "v1", "split": "val", "query": "a b c d x"},
    ]
    assert check_leakage(near, near_dup_threshold=0.8)["leakage_count"] == 0
    assert check_leakage(near, near_dup_threshold=0.6)["leakage_count"] == 1
    with pytest.raises(ValueError, match="between 0 and 1"):
        check_leakage(records, near_dup_threshold=1.5)


def test_check_leakage_text_field_and_empty_text():
    records = [
        {"id": "t1", "split": "train", "query": "same", "body": "left"},
        {"id": "v1", "split": "val", "query": "different", "body": "left"},
        {"id": "t2", "split": "train", "query": ""},
        {"id": "v2", "split": "val", "query": ""},
    ]
    by_query = check_leakage(records, text_field="query")
    assert by_query["leakage_count"] == 0
    by_body = check_leakage(records, text_field="body")
    assert by_body["leakage_count"] == 1
    assert by_body["exact_duplicates"][0]["train_id"] == "t1"


# --- manifest and versions -------------------------------------------------


def test_build_manifest():
    records = [
        {"id": "a", "category": "rag", "source": "s1", "split": "train"},
        {"id": "b", "category": "rag", "source": "s2", "split": "val"},
        {"id": "c", "category": "edge", "source": "s1", "split": "held_out"},
    ]
    manifest = build_manifest(
        "demo",
        2,
        records,
        description="desc",
        metadata={"owner": "eval"},
        created_at="2026-01-01T00:00:00+00:00",
        jsonl_file="demo_v2.jsonl",
        leakage={"leakage_count": 0, "has_leakage": False, "near_dup_threshold": 0.8, "checked": {"train": 1, "eval": 2}},
    )
    assert manifest["schema_version"] == 1
    assert manifest["name"] == "demo"
    assert manifest["version"] == 2
    assert manifest["content_hash"] == content_hash(records)
    assert manifest["num_records"] == 3
    assert manifest["splits"] == {"train": 1, "val": 1, "held_out": 1}
    assert manifest["categories"] == {"edge": 1, "rag": 2}
    assert manifest["sources"] == {"s1": 2, "s2": 1}
    assert manifest["fields"] == ["category", "id", "source", "split"]
    assert manifest["description"] == "desc"
    assert manifest["metadata"] == {"owner": "eval"}
    assert manifest["jsonl_file"] == "demo_v2.jsonl"
    assert manifest["leakage"]["leakage_count"] == 0


def test_dataset_version_validation_and_roundtrip():
    version = DatasetVersion(
        name="demo",
        version=1,
        content_hash="a" * 64,
        num_records=3,
        splits={"train": 2, "val": 1, "held_out": 0},
        description="first",
        metadata={"k": "v"},
    )
    assert DatasetVersion.from_dict(version.to_dict()).to_dict() == version.to_dict()
    with pytest.raises(ValueError, match="name"):
        DatasetVersion(name="", version=1, content_hash="a", num_records=0)
    with pytest.raises(ValueError, match="version"):
        DatasetVersion(name="x", version=0, content_hash="a", num_records=0)
    with pytest.raises(ValueError, match="content_hash"):
        DatasetVersion(name="x", version=1, content_hash="", num_records=0)
    with pytest.raises(ValueError, match="JSON object"):
        DatasetVersion.from_dict("bad")


# --- registry --------------------------------------------------------------


def test_registry_register_get_versions_idempotent(tmp_path):
    registry = DatasetRegistry(
        path=tmp_path / "registry.json", clock=_fixed_clock()
    )
    records = _records(6)
    v1 = registry.register("demo", records, description="v1")
    assert v1.version == 1
    assert registry.active_version("demo") == 1
    assert registry.versions("demo") == [1]
    again = registry.register("demo", records)
    assert again.version == 1
    assert registry.versions("demo") == [1]
    changed = [dict(record, text="changed") for record in records]
    v2 = registry.register("demo", changed, description="v2")
    assert v2.version == 2
    assert v2.content_hash != v1.content_hash
    assert registry.active_version("demo") == 2
    assert registry.versions("demo") == [1, 2]
    with pytest.raises(ValueError, match="already exists"):
        registry.register(
            "demo",
            [dict(record, text="other") for record in records],
            version=2,
        )
    with pytest.raises(ValueError, match=">= 1"):
        registry.register("demo", records, version=0)
    with pytest.raises(ValueError, match="name"):
        registry.register("", records)
    with pytest.raises(ValueError, match="JSON object"):
        registry.register("demo", ["bad"])
    with pytest.raises(ValueError, match="list"):
        registry.register("demo", {"id": "a"})


def test_registry_persistence_roundtrip(tmp_path):
    path = tmp_path / "nested" / "registry.json"
    registry = DatasetRegistry(path=path, clock=_fixed_clock())
    records = _records(9)
    v1 = registry.register("demo", records, description="v1")
    v2 = registry.register(
        "demo",
        [dict(record, extra=True) for record in records],
        description="v2",
    )
    registry.activate("demo", 1)
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert "demo" in payload["datasets"]
    jsonl_path = tmp_path / "nested" / "datasets" / "demo_v1.jsonl"
    manifest_path = (
        tmp_path / "nested" / "datasets" / "demo_v1.manifest.json"
    )
    assert jsonl_path.exists()
    assert manifest_path.exists()
    loaded = DatasetRegistry(path=path)
    assert loaded.names() == ["demo"]
    assert loaded.versions("demo") == [1, 2]
    assert loaded.active_version("demo") == 1
    assert loaded.get("demo", 1).content_hash == v1.content_hash
    assert loaded.get("demo", 2).content_hash == v2.content_hash
    assert loaded.load_records("demo", 1) == records
    assert len(loaded.history()) == 3
    snapshot = loaded.snapshot()
    assert snapshot["num_datasets"] == 1
    assert snapshot["total_versions"] == 2
    assert snapshot["datasets"]["demo"]["active"] == 1


def test_registry_load_records_verifies_hash(tmp_path):
    registry = DatasetRegistry(
        path=tmp_path / "registry.json", clock=_fixed_clock()
    )
    registry.register("demo", _records(4))
    jsonl_path = tmp_path / "datasets" / "demo_v1.jsonl"
    jsonl_path.write_text('{"id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="content hash mismatch"):
        registry.load_records("demo", 1)
    assert registry.load_records("demo", 1, verify=False) == [
        {"id": "tampered"}
    ]


def test_registry_load_tolerates_malformed_and_tampered(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text("not json", encoding="utf-8")
    assert DatasetRegistry(path=path).names() == []
    path.write_text(json.dumps({"datasets": "bad"}), encoding="utf-8")
    assert DatasetRegistry(path=path).names() == []
    payload = {
        "schema_version": 1,
        "datasets": {
            "good": {
                "active": 1,
                "versions": [
                    {
                        "name": "good",
                        "version": 1,
                        "content_hash": "a" * 64,
                        "num_records": 1,
                    }
                ],
            },
            "bad": {
                "active": 1,
                "versions": [
                    {
                        "name": "bad",
                        "version": 0,
                        "content_hash": "",
                        "num_records": 0,
                    }
                ],
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = DatasetRegistry(path=path)
    assert loaded.names() == ["good"]
    assert loaded.active_version("good") == 1


def test_registry_diff_leakage_manifest(tmp_path):
    registry = DatasetRegistry(
        path=tmp_path / "registry.json", clock=_fixed_clock()
    )
    old = [
        {"id": "a", "split": "train", "query": "alpha beta"},
        {"id": "b", "split": "val", "query": "gamma delta"},
    ]
    new = [
        {"id": "a", "split": "train", "query": "alpha beta"},
        {"id": "b", "split": "val", "query": "gamma delta"},
        {"id": "c", "split": "held_out", "query": "epsilon zeta"},
    ]
    registry.register("demo", old)
    registry.register("demo", new)
    diff = registry.diff("demo", 1, 2)
    assert diff["added"] == ["c"]
    assert diff["removed"] == []
    assert diff["summary"]["unchanged"] == 2
    leakage = registry.leakage("demo", 2)
    assert leakage["leakage_count"] == 0
    manifest = registry.manifest("demo", 2, leakage=leakage)
    assert manifest["num_records"] == 3
    assert manifest["splits"] == {"train": 1, "val": 1, "held_out": 1}
    assert manifest["leakage"]["leakage_count"] == 0


def test_registry_unknown_raises_and_history(tmp_path):
    registry = DatasetRegistry(
        path=tmp_path / "registry.json", clock=_fixed_clock()
    )
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(KeyError):
        registry.versions("missing")
    with pytest.raises(KeyError):
        registry.active_version("missing")
    registry.register("demo", _records(3))
    registry.register("demo", _records(4))
    registry.activate("demo", 1)
    actions = [entry["action"] for entry in registry.history("demo")]
    assert actions == ["register", "register", "activate"]
    with pytest.raises(KeyError):
        registry.get("demo", 99)
    with pytest.raises(KeyError):
        registry.activate("demo", 99)


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == DEFAULT_RESULTS
    assert args.seed == 1337
    assert args.near_dup_threshold == 0.8
    assert args.store_dir is None


def test_cli_main(tmp_path, capsys):
    results_path = tmp_path / "dataset_results.json"
    store_dir = tmp_path / "store"
    code = main(
        [
            "--results",
            str(results_path),
            "--store-dir",
            str(store_dir),
            "--seed",
            "1337",
        ]
    )
    assert code == 0
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(payload) >= {
        "verdict",
        "summary",
        "config",
        "registry",
        "versions",
        "diff",
        "leakage",
        "manifest",
        "splits",
    }
    summary = payload["summary"]
    assert summary["num_records"] >= 100
    assert summary["version"] == 2
    assert summary["leakage_count"] == 0
    assert summary["diff_removed"] == 0
    assert summary["diff_added"] >= 100
    assert sum(summary["splits"].values()) == summary["num_records"]
    assert payload["manifest"]["content_hash"] == summary["content_hash"]
    output = capsys.readouterr().out
    assert "Dataset: golden v2" in output
    assert "Leakage: 0" in output
    assert "Wrote" in output
