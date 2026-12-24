"""Phase 10 dataset versioning for JSONL evaluation datasets.

Datasets are stored as canonical JSONL files with a SHA-256 content hash.
A JSON registry tracks every version, the active version, and an audit
history. The module also provides deterministic stratified train/val/held-out
splits, field-level diffs between versions, exact/near-duplicate leakage
checks between train and eval splits, and a manifest describing each version.

The CLI versions the Phase 10 golden-v2 dataset (v1 = the Phase 8 golden set,
v2 = golden v2), checks train/eval leakage, and writes
``reports/phase10_dataset_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESULTS = "reports/phase10_dataset_results.json"
SCHEMA_VERSION = 1
SPLITS = ("train", "val", "held_out")
DEFAULT_TEXT_FIELDS = (
    "query",
    "prompt",
    "input",
    "text",
    "question",
    "instruction",
    "content",
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(obj) -> str:
    """Serialize ``obj`` as canonical compact JSON (sorted keys)."""
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def jsonl_text(records: list[dict]) -> str:
    """Return canonical JSONL text for ``records`` (one record per line)."""
    lines = [canonical_json(record) for record in records]
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def content_hash(records: list[dict]) -> str:
    """Return the SHA-256 hash of the canonical JSONL representation."""
    return hashlib.sha256(jsonl_text(records).encode("utf-8")).hexdigest()


def write_jsonl(path: str | Path, records: list[dict]) -> Path:
    """Write canonical JSONL to ``path`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(jsonl_text(records), encoding="utf-8")
    return path


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL records from ``path``, skipping blank lines."""
    path = Path(path)
    records: list[dict] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid JSON on line {line_number} of {path}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise ValueError(
                f"line {line_number} of {path} is not a JSON object"
            )
        records.append(record)
    return records


def _record_key(record: dict, key: str | None = None) -> str:
    if key is not None:
        if key not in record or record[key] is None:
            raise ValueError(f"record is missing key field {key!r}")
        return str(record[key])
    for candidate in ("id", "case_id", "doc_id"):
        if candidate in record and record[candidate] is not None:
            return str(record[candidate])
    digest = hashlib.sha256(
        canonical_json(record).encode("utf-8")
    ).hexdigest()
    return "sha256:" + digest[:16]


def _index_records(
    records: list[dict], key: str | None = None
) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("every record must be a JSON object")
        record_key = _record_key(record, key)
        if record_key in indexed:
            raise ValueError(f"duplicate record key: {record_key!r}")
        indexed[record_key] = record
    return indexed


def diff_records(
    old_records: list[dict],
    new_records: list[dict],
    key: str | None = None,
    ignore_fields: tuple[str, ...] = (),
) -> dict:
    """Diff two record lists by key and return added/removed/changed rows."""
    old_map = _index_records(old_records, key)
    new_map = _index_records(new_records, key)
    ignored = set(ignore_fields)
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[dict] = []
    unchanged = 0
    for record_key in sorted(set(old_map) & set(new_map)):
        old_record = old_map[record_key]
        new_record = new_map[record_key]
        fields: dict[str, dict] = {}
        for field_name in sorted(set(old_record) | set(new_record)):
            if field_name in ignored:
                continue
            old_value = old_record.get(field_name)
            new_value = new_record.get(field_name)
            if canonical_json(old_value) != canonical_json(new_value):
                fields[field_name] = {
                    "old": old_value,
                    "new": new_value,
                }
        if fields:
            changed.append({"id": record_key, "fields": fields})
        else:
            unchanged += 1
    order_changed = list(old_map) != list(new_map)
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
        "order_changed": bool(order_changed),
        "summary": {
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
            "unchanged": unchanged,
            "total_old": len(old_records),
            "total_new": len(new_records),
            "order_changed": bool(order_changed),
        },
    }


def _normalize_ratios(
    train_ratio: float, val_ratio: float, held_out_ratio: float
) -> tuple[float, float, float]:
    ratios = [float(train_ratio), float(val_ratio), float(held_out_ratio)]
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("split ratios must be non-negative")
    total = sum(ratios)
    if total <= 0:
        raise ValueError("split ratios must sum to a positive value")
    return tuple(ratio / total for ratio in ratios)


def _allocate_counts(n: int, ratios: tuple[float, float, float]) -> list[int]:
    if n <= 0:
        return [0, 0, 0]
    if n == 1:
        return [1, 0, 0]
    if n == 2:
        return [1, 1, 0]
    raw = [n * ratio for ratio in ratios]
    counts = [int(math.floor(value)) for value in raw]
    remainder = n - sum(counts)
    order = sorted(
        range(3), key=lambda index: (-(raw[index] - counts[index]), index)
    )
    for index in order[:remainder]:
        counts[index] += 1
    for index in (1, 2):
        if counts[index] == 0:
            donor = max(range(3), key=lambda i: (counts[i], -i))
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[index] += 1
    if counts[0] == 0:
        donor = max(range(1, 3), key=lambda i: counts[i])
        if counts[donor] > 0:
            counts[donor] -= 1
            counts[0] += 1
    return counts


def assign_splits(
    records: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    held_out_ratio: float = 0.15,
    seed: int = 1337,
    stratify_key: str | None = None,
    preserve_existing: bool = True,
) -> list[dict]:
    """Return copies of ``records`` with deterministic train/val/held-out splits.

    Records that already carry a valid ``split`` are preserved when
    ``preserve_existing`` is true. Remaining records are grouped by
    ``stratify_key`` (when present), sorted by record key, shuffled with a
    per-group seed, and allocated with largest-remainder rounding. Groups of
    three or more records always receive at least one val and one held-out
    example.
    """
    ratios = _normalize_ratios(train_ratio, val_ratio, held_out_ratio)
    result: list[dict] = []
    pending: list[tuple[int, dict]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("every record must be a JSON object")
        copied = copy.deepcopy(record)
        existing = copied.get("split")
        if preserve_existing and existing in SPLITS:
            result.append(copied)
        else:
            pending.append((index, copied))
            result.append(copied)
    if not pending:
        return result

    groups: dict[str, list[tuple[int, dict]]] = {}
    for index, record in pending:
        if stratify_key and stratify_key in record:
            group_name = str(record[stratify_key])
        else:
            group_name = "__all__"
        groups.setdefault(group_name, []).append((index, record))

    for group_name in sorted(groups):
        items = sorted(
            groups[group_name],
            key=lambda item: _record_key(item[1]),
        )
        rng = random.Random(f"{int(seed)}:{group_name}")
        rng.shuffle(items)
        counts = _allocate_counts(len(items), ratios)
        cursor = 0
        for split_name, count in zip(SPLITS, counts):
            for _, record in items[cursor : cursor + count]:
                record["split"] = split_name
            cursor += count
    return result


def split_records(
    records: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    held_out_ratio: float = 0.15,
    seed: int = 1337,
    stratify_key: str | None = None,
    preserve_existing: bool = True,
) -> dict[str, list[dict]]:
    """Return ``{"train": [...], "val": [...], "held_out": [...]}``."""
    assigned = assign_splits(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        held_out_ratio=held_out_ratio,
        seed=seed,
        stratify_key=stratify_key,
        preserve_existing=preserve_existing,
    )
    grouped: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for record in assigned:
        split_name = record.get("split")
        if split_name in grouped:
            grouped[split_name].append(record)
    return grouped


def split_counts(records: list[dict]) -> dict[str, int]:
    """Count records per split, including an ``unassigned`` bucket."""
    counts = {name: 0 for name in SPLITS}
    unassigned = 0
    for record in records:
        split_name = record.get("split")
        if split_name in counts:
            counts[split_name] += 1
        else:
            unassigned += 1
    if unassigned:
        counts["unassigned"] = unassigned
    return counts


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text))
    return _WHITESPACE_RE.sub(" ", normalized).strip().lower()


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(_normalize_text(text)))


def near_duplicate_similarity(left: str, right: str) -> float:
    """Return token-set Jaccard similarity in ``[0, 1]``."""
    left_norm = _normalize_text(left)
    right_norm = _normalize_text(right)
    if left_norm == right_norm:
        return 1.0
    left_tokens = _tokens(left_norm)
    right_tokens = _tokens(right_norm)
    if not left_tokens or not right_tokens:
        return 0.0
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def _record_text(record: dict, text_field: str | None = None) -> str:
    if text_field is not None:
        value = record.get(text_field, "")
        return value if isinstance(value, str) else str(value)
    for field_name in DEFAULT_TEXT_FIELDS:
        value = record.get(field_name)
        if isinstance(value, str) and value.strip():
            return value
    return canonical_json(record)


def check_leakage(
    records: list[dict],
    train_split: str = "train",
    eval_splits: tuple[str, ...] = ("val", "held_out"),
    near_dup_threshold: float = 0.8,
    text_field: str | None = None,
    key: str | None = None,
) -> dict:
    """Check exact and near-duplicate leakage between train and eval splits."""
    if not 0.0 <= float(near_dup_threshold) <= 1.0:
        raise ValueError("near_dup_threshold must be between 0 and 1")
    threshold = float(near_dup_threshold)
    eval_set = set(eval_splits)
    train_rows: list[tuple[str, str, str]] = []
    eval_rows: list[tuple[str, str, str]] = []
    unassigned = 0
    for record in records:
        split_name = record.get("split")
        record_key = _record_key(record, key)
        text = _record_text(record, text_field)
        normalized = _normalize_text(text)
        if split_name == train_split:
            train_rows.append((record_key, text, normalized))
        elif split_name in eval_set:
            eval_rows.append((record_key, text, normalized))
        else:
            unassigned += 1

    exact_duplicates: list[dict] = []
    near_duplicates: list[dict] = []
    exact_pairs: set[tuple[str, str]] = set()
    for train_key, train_text, train_norm in train_rows:
        if not train_norm:
            continue
        for eval_key, eval_text, eval_norm in eval_rows:
            if not eval_norm:
                continue
            if train_norm == eval_norm:
                exact_pairs.add((train_key, eval_key))
                exact_duplicates.append(
                    {
                        "train_id": train_key,
                        "eval_id": eval_key,
                        "text": train_norm[:160],
                    }
                )
    for train_key, train_text, train_norm in train_rows:
        if not train_norm:
            continue
        train_tokens = _tokens(train_text)
        if not train_tokens:
            continue
        for eval_key, eval_text, eval_norm in eval_rows:
            if not eval_norm or (train_key, eval_key) in exact_pairs:
                continue
            eval_tokens = _tokens(eval_text)
            if not eval_tokens:
                continue
            union = train_tokens | eval_tokens
            similarity = len(train_tokens & eval_tokens) / len(union)
            if similarity >= threshold:
                near_duplicates.append(
                    {
                        "train_id": train_key,
                        "eval_id": eval_key,
                        "similarity": round(similarity, 4),
                        "train_text": train_norm[:120],
                        "eval_text": eval_norm[:120],
                    }
                )
    exact_duplicates.sort(
        key=lambda row: (row["train_id"], row["eval_id"])
    )
    near_duplicates.sort(
        key=lambda row: (
            -row["similarity"],
            row["train_id"],
            row["eval_id"],
        )
    )
    leakage_count = len(exact_duplicates) + len(near_duplicates)
    return {
        "train_split": train_split,
        "eval_splits": list(eval_splits),
        "near_dup_threshold": threshold,
        "checked": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "unassigned": unassigned,
        },
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "leakage_count": leakage_count,
        "has_leakage": leakage_count > 0,
    }


def _value_counts(records: list[dict], field_name: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        value = record.get(field_name)
        if value is None:
            continue
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return {name: counts[name] for name in sorted(counts)}


def build_manifest(
    name: str,
    version: int,
    records: list[dict],
    content_hash_value: str | None = None,
    description: str = "",
    metadata: dict | None = None,
    created_at: str = "",
    jsonl_file: str | None = None,
    leakage: dict | None = None,
) -> dict:
    """Build a manifest describing one dataset version."""
    fields: set[str] = set()
    for record in records:
        fields.update(record.keys())
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "version": int(version),
        "content_hash": content_hash_value or content_hash(records),
        "num_records": len(records),
        "splits": split_counts(records),
        "categories": _value_counts(records, "category"),
        "sources": _value_counts(records, "source"),
        "fields": sorted(fields),
        "description": description,
        "metadata": dict(metadata or {}),
        "created_at": created_at,
        "jsonl_file": jsonl_file,
    }
    if leakage is not None:
        manifest["leakage"] = {
            "leakage_count": leakage.get("leakage_count", 0),
            "has_leakage": bool(leakage.get("has_leakage", False)),
            "near_dup_threshold": leakage.get("near_dup_threshold"),
            "checked": leakage.get("checked", {}),
        }
    return manifest


@dataclass
class DatasetVersion:
    """One immutable, content-hashed JSONL dataset version."""

    name: str
    version: int
    content_hash: str
    num_records: int
    splits: dict = field(default_factory=dict)
    description: str = ""
    created_at: str = ""
    metadata: dict = field(default_factory=dict)
    jsonl_file: str = ""
    manifest_file: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("dataset name must be non-empty")
        self.name = self.name.strip()
        self.version = int(self.version)
        if self.version < 1:
            raise ValueError("dataset version must be >= 1")
        if not isinstance(self.content_hash, str) or not self.content_hash:
            raise ValueError("dataset content_hash must be non-empty")
        self.num_records = int(self.num_records)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": int(self.version),
            "content_hash": self.content_hash,
            "num_records": int(self.num_records),
            "splits": dict(self.splits),
            "description": self.description,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
            "jsonl_file": self.jsonl_file,
            "manifest_file": self.manifest_file,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetVersion":
        if not isinstance(data, dict):
            raise ValueError("dataset version must be a JSON object")
        return cls(
            name=str(data.get("name", "")),
            version=int(data.get("version", 0)),
            content_hash=str(data.get("content_hash", "")),
            num_records=int(data.get("num_records", 0)),
            splits=dict(data.get("splits") or {}),
            description=str(data.get("description", "")),
            created_at=str(data.get("created_at", "")),
            metadata=dict(data.get("metadata") or {}),
            jsonl_file=str(data.get("jsonl_file", "")),
            manifest_file=str(data.get("manifest_file", "")),
        )


class DatasetRegistry:
    """Versioned JSONL dataset store backed by an optional registry file."""

    def __init__(
        self,
        path: str | Path | None = None,
        store_dir: str | Path | None = None,
        clock=None,
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        if store_dir is not None:
            self.store_dir: Path = Path(store_dir)
        elif self.path is not None:
            self.store_dir = self.path.parent / "datasets"
        else:
            self.store_dir = Path(
                tempfile.mkdtemp(prefix="tiny_llm_datasets_")
            )
        self._clock = clock or _utc_now
        self._datasets: dict[str, dict] = {}
        self._history: list[dict] = []
        if self.path is not None and self.path.exists():
            self.load()

    def names(self) -> list[str]:
        return sorted(self._datasets)

    def versions(self, name: str) -> list[int]:
        if name not in self._datasets:
            raise KeyError(f"unknown dataset: {name!r}")
        return [
            int(entry["version"])
            for entry in self._datasets[name]["versions"]
        ]

    def active_version(self, name: str) -> int:
        if name not in self._datasets:
            raise KeyError(f"unknown dataset: {name!r}")
        active = self._datasets[name].get("active")
        if active is None:
            raise KeyError(f"dataset {name!r} has no active version")
        return int(active)

    def _version_paths(self, name: str, version: int) -> tuple[Path, Path]:
        jsonl_path = self.store_dir / f"{name}_v{int(version)}.jsonl"
        manifest_path = (
            self.store_dir / f"{name}_v{int(version)}.manifest.json"
        )
        return jsonl_path, manifest_path

    def register(
        self,
        name: str,
        records: list[dict],
        version: int | None = None,
        description: str = "",
        metadata: dict | None = None,
        activate: bool = True,
    ) -> DatasetVersion:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("dataset name must be a non-empty string")
        name = name.strip()
        if not isinstance(records, list):
            raise ValueError("records must be a list of JSON objects")
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("every record must be a JSON object")
        if version is not None:
            version = int(version)
            if version < 1:
                raise ValueError("dataset version must be >= 1")
        digest = content_hash(records)
        entry = self._datasets.setdefault(
            name, {"active": None, "versions": []}
        )
        for existing in entry["versions"]:
            if existing["content_hash"] == digest:
                version_obj = DatasetVersion.from_dict(existing)
                if activate:
                    self.activate(name, version_obj.version)
                return version_obj
        existing_versions = {
            int(existing["version"]) for existing in entry["versions"]
        }
        if version is None:
            version = max(existing_versions, default=0) + 1
        elif version in existing_versions:
            raise ValueError(
                f"dataset {name!r} version {version} already exists "
                "with different content"
            )
        created_at = self._clock()
        jsonl_path, manifest_path = self._version_paths(name, version)
        write_jsonl(jsonl_path, records)
        manifest = build_manifest(
            name=name,
            version=version,
            records=records,
            content_hash_value=digest,
            description=description,
            metadata=metadata,
            created_at=created_at,
            jsonl_file=jsonl_path.name,
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        version_obj = DatasetVersion(
            name=name,
            version=version,
            content_hash=digest,
            num_records=len(records),
            splits=split_counts(records),
            description=description,
            created_at=created_at,
            metadata=dict(metadata or {}),
            jsonl_file=jsonl_path.name,
            manifest_file=manifest_path.name,
        )
        entry["versions"].append(version_obj.to_dict())
        entry["versions"].sort(key=lambda item: int(item["version"]))
        if activate or entry.get("active") is None:
            entry["active"] = version_obj.version
        self._history.append(
            {
                "action": "register",
                "name": name,
                "version": version_obj.version,
                "hash": version_obj.content_hash,
                "at": self._clock(),
            }
        )
        self.save()
        return version_obj

    def get(self, name: str, version: int | None = None) -> DatasetVersion:
        if name not in self._datasets:
            raise KeyError(f"unknown dataset: {name!r}")
        entry = self._datasets[name]
        target = entry.get("active") if version is None else int(version)
        if target is None:
            raise KeyError(f"dataset {name!r} has no active version")
        for existing in entry["versions"]:
            if int(existing["version"]) == int(target):
                return DatasetVersion.from_dict(existing)
        raise KeyError(f"dataset {name!r} has no version {target}")

    def activate(self, name: str, version: int) -> DatasetVersion:
        version_obj = self.get(name, version)
        self._datasets[name]["active"] = version_obj.version
        self._history.append(
            {
                "action": "activate",
                "name": name,
                "version": version_obj.version,
                "hash": version_obj.content_hash,
                "at": self._clock(),
            }
        )
        self.save()
        return version_obj

    def history(self, name: str | None = None) -> list[dict]:
        if name is None:
            return [dict(entry) for entry in self._history]
        return [
            dict(entry)
            for entry in self._history
            if entry.get("name") == name
        ]

    def _resolve_jsonl_path(self, version_obj: DatasetVersion) -> Path:
        if version_obj.jsonl_file:
            candidate = Path(version_obj.jsonl_file)
            if not candidate.is_absolute():
                candidate = self.store_dir / candidate
            if candidate.exists():
                return candidate
        jsonl_path, _ = self._version_paths(
            version_obj.name, version_obj.version
        )
        return jsonl_path

    def load_records(
        self, name: str, version: int | None = None, verify: bool = True
    ) -> list[dict]:
        version_obj = self.get(name, version)
        path = self._resolve_jsonl_path(version_obj)
        if not path.exists():
            raise FileNotFoundError(
                f"dataset file not found: {path}"
            )
        records = read_jsonl(path)
        if verify:
            actual = content_hash(records)
            if actual != version_obj.content_hash:
                raise ValueError(
                    f"content hash mismatch for dataset {name!r} "
                    f"v{version_obj.version}: stored "
                    f"{version_obj.content_hash}, computed {actual}"
                )
        return records

    def diff(
        self,
        name: str,
        from_version: int,
        to_version: int,
        key: str | None = None,
        ignore_fields: tuple[str, ...] = (),
    ) -> dict:
        old_records = self.load_records(name, from_version)
        new_records = self.load_records(name, to_version)
        return diff_records(
            old_records, new_records, key=key, ignore_fields=ignore_fields
        )

    def leakage(
        self, name: str, version: int | None = None, **kwargs
    ) -> dict:
        return check_leakage(self.load_records(name, version), **kwargs)

    def manifest(
        self,
        name: str,
        version: int | None = None,
        leakage: dict | None = None,
    ) -> dict:
        version_obj = self.get(name, version)
        records = self.load_records(name, version_obj.version)
        return build_manifest(
            name=version_obj.name,
            version=version_obj.version,
            records=records,
            content_hash_value=version_obj.content_hash,
            description=version_obj.description,
            metadata=version_obj.metadata,
            created_at=version_obj.created_at,
            jsonl_file=version_obj.jsonl_file,
            leakage=leakage,
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "datasets": copy.deepcopy(self._datasets),
            "history": copy.deepcopy(self._history),
        }

    def snapshot(self) -> dict:
        datasets: dict[str, dict] = {}
        for name in self.names():
            entry = self._datasets[name]
            versions = []
            for raw in entry["versions"]:
                version_obj = DatasetVersion.from_dict(raw)
                versions.append(
                    {
                        "version": version_obj.version,
                        "content_hash": version_obj.content_hash,
                        "num_records": version_obj.num_records,
                        "splits": dict(version_obj.splits),
                        "description": version_obj.description,
                        "jsonl_file": version_obj.jsonl_file,
                    }
                )
            datasets[name] = {
                "active": entry.get("active"),
                "versions": versions,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "num_datasets": len(datasets),
            "total_versions": sum(
                len(entry["versions"]) for entry in datasets.values()
            ),
            "datasets": datasets,
            "history_entries": len(self._history),
        }

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        datasets = payload.get("datasets")
        if not isinstance(datasets, dict):
            return
        loaded: dict[str, dict] = {}
        for name, entry in datasets.items():
            if not isinstance(entry, dict):
                continue
            raw_versions = entry.get("versions")
            if not isinstance(raw_versions, list):
                continue
            versions = []
            for raw in raw_versions:
                try:
                    version_obj = DatasetVersion.from_dict(raw)
                except (TypeError, ValueError):
                    continue
                versions.append(version_obj.to_dict())
            if not versions:
                continue
            versions.sort(key=lambda item: int(item["version"]))
            active = entry.get("active")
            valid_versions = {int(item["version"]) for item in versions}
            if active is None or int(active) not in valid_versions:
                active = versions[-1]["version"]
            loaded[str(name)] = {
                "active": int(active),
                "versions": versions,
            }
        self._datasets = loaded
        history = payload.get("history")
        self._history = (
            [dict(item) for item in history if isinstance(item, dict)]
            if isinstance(history, list)
            else []
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Version the Phase 10 golden-v2 dataset, check train/eval "
            "leakage, and write the dataset manifest report."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--near-dup-threshold", type=float, default=0.8)
    parser.add_argument(
        "--store-dir",
        default=None,
        help="Optional directory for JSONL versions and registry files.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .golden_v2 import build_dataset_report

    results = build_dataset_report(
        results_path=args.results,
        seed=args.seed,
        near_dup_threshold=args.near_dup_threshold,
        store_dir=args.store_dir,
    )
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Dataset: {summary['dataset_name']} v{summary['version']} "
        f"({summary['num_records']} records, hash "
        f"{str(summary['content_hash'])[:12]})"
    )
    print(
        "Splits: "
        + ", ".join(
            f"{name}={count}"
            for name, count in summary["splits"].items()
        )
    )
    print(
        f"Diff v1->v2: +{summary['diff_added']} "
        f"-{summary['diff_removed']} ~{summary['diff_changed']} "
        f"={summary['diff_unchanged']}"
    )
    print(
        f"Leakage: {summary['leakage_count']} "
        f"(exact={summary['leakage_exact']}, "
        f"near={summary['leakage_near']}, "
        f"threshold={summary['near_dup_threshold']})"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
