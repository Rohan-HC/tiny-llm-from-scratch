"""Private holdout split, hash commitments, rotation, and Goodhart monitoring.

The Phase 11 golden set is split into a public set (~80%) and a holdout set
(~20%). Holdout cases are excluded from the public golden run and from prompt
tuning; they are evaluated only with ``--holdout``.

Commitment scheme
-----------------
Each holdout case is committed as
``sha256(f"{case_id}|{expected}|{salt}")``. The aggregate commitment is
``sha256`` over the sorted ``case_id:hash`` lines. The salt is read from
``TINY_LLM_HOLDOUT_SALT`` when set, otherwise a documented default salt is
used. The manifest stores the salt hash (never the salt itself) and the
per-case commitments.

Privacy model
-------------
A holdout split committed to the same repository as the cases is an integrity
and process control, not a secrecy boundary: anyone with the repository and
the salt can recompute the split. True privacy requires keeping the holdout
case list and salt in external secret storage (for example a CI secret or a
vault) and not committing the holdout cases to the public tree. The manifest
records this caveat. Holdout cases must not be used for prompt tuning.

Goodhart monitoring
-------------------
Every public and holdout run appends an entry to the history JSON. The gap is
``public_effective_pass_rate - holdout_effective_pass_rate`` (with the raw
pass-rate gap recorded separately). An alert is raised when the gap exceeds
``--gap-threshold`` (default 0.15), which is the signal that the public set
has been overfit relative to the holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

__all__ = [
    "DEFAULT_HOLDOUT_PATH",
    "DEFAULT_HISTORY_PATH",
    "DEFAULT_HOLDOUT_FRACTION",
    "DEFAULT_GAP_THRESHOLD",
    "DEFAULT_SEED",
    "DEFAULT_SALT",
    "SALT_ENV",
    "resolve_salt",
    "case_commitment",
    "aggregate_commitment",
    "split_cases",
    "rotate_holdout",
    "derive_holdout_ids",
    "build_holdout_manifest",
    "load_holdout_manifest",
    "write_holdout_manifest",
    "verify_commitments",
    "manifest_holdout_ids",
    "initialize_holdout",
    "rotate_holdout_manifest",
    "load_history",
    "record_history",
    "goodhart_gap",
    "build_parser",
    "main",
]

DEFAULT_HOLDOUT_PATH = "reports/phase11_private_holdout.json"
DEFAULT_HISTORY_PATH = "reports/phase11_holdout_history.json"
DEFAULT_HOLDOUT_FRACTION = 0.2
DEFAULT_GAP_THRESHOLD = 0.15
DEFAULT_SEED = 1337
DEFAULT_SALT = "tiny-llm-phase11-holdout-v1"
SALT_ENV = "TINY_LLM_HOLDOUT_SALT"

_CAVEATS = [
    (
        "Holdout cases are a deterministic partition of the golden-v3 case "
        "pool; true privacy requires storing the holdout case list and salt "
        "in external secret storage (for example a CI secret or vault) "
        "rather than committing them."
    ),
    (
        "With the default salt the commitment is an integrity and "
        "reproducibility check, not a secrecy guarantee."
    ),
    (
        "Holdout cases are excluded from the public golden set and must not "
        "be used for prompt tuning."
    ),
]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _case_id(case) -> str:
    if isinstance(case, dict):
        return str(case.get("case_id", ""))
    return str(getattr(case, "case_id", ""))


def _case_expected(case) -> str:
    if isinstance(case, dict):
        return str(case.get("expected", ""))
    return str(getattr(case, "expected", ""))


def _case_category(case) -> str:
    if isinstance(case, dict):
        return str(case.get("category", ""))
    return str(getattr(case, "category", ""))


def resolve_salt(salt: str | None = None) -> tuple[str, str]:
    """Return ``(salt, source)`` where source is explicit/env/default."""
    if salt:
        return str(salt), "explicit"
    env_salt = os.environ.get(SALT_ENV)
    if env_salt:
        return env_salt, "env"
    return DEFAULT_SALT, "default"


def case_commitment(case_id: str, expected: str, salt: str) -> str:
    """Return ``sha256(case_id + "|" + expected + "|" + salt)``."""
    payload = f"{case_id}|{expected}|{salt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def aggregate_commitment(case_commitments: dict[str, str]) -> str:
    """Return the aggregate commitment over sorted ``case_id:hash`` lines."""
    lines = [
        f"{case_id}:{case_commitments[case_id]}"
        for case_id in sorted(case_commitments)
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def rank_case(case_id: str, salt: str, seed: int) -> str:
    """Deterministic ranking hash used for splitting and rotation."""
    payload = f"{salt}|{int(seed)}|{case_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_cases(
    cases,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = DEFAULT_SEED,
    salt: str | None = None,
    existing_holdout: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split cases into ``(holdout_ids, public_ids)`` deterministically.

    The target holdout size is ``round(len(cases) * fraction)`` (at least one
    when the pool is non-empty and the fraction is positive). When
    ``existing_holdout`` is supplied, existing holdout ids are preserved and
    the set is filled or trimmed to the target size.
    """
    salt_value, _source = resolve_salt(salt)
    ids = [_case_id(case) for case in cases]
    n = len(ids)
    target = int(round(n * float(fraction)))
    if n and float(fraction) > 0.0 and target == 0:
        target = 1
    target = max(0, min(target, n))
    ranked = sorted(
        ids, key=lambda case_id: (rank_case(case_id, salt_value, seed), case_id)
    )
    if existing_holdout:
        id_set = set(ids)
        holdout = [
            case_id for case_id in existing_holdout if case_id in id_set
        ]
        holdout_set = set(holdout)
        if len(holdout) < target:
            for case_id in ranked:
                if case_id not in holdout_set:
                    holdout.append(case_id)
                    holdout_set.add(case_id)
                if len(holdout) >= target:
                    break
        elif len(holdout) > target:
            holdout = sorted(
                holdout,
                key=lambda case_id: (
                    rank_case(case_id, salt_value, seed),
                    case_id,
                ),
            )[:target]
    else:
        holdout = ranked[:target]
    holdout_set = set(holdout)
    public = [case_id for case_id in ids if case_id not in holdout_set]
    return holdout, public


def rotate_holdout(
    cases,
    holdout_ids: list[str],
    rotate_count: int = 1,
    salt: str | None = None,
    seed: int = DEFAULT_SEED,
    rotation_index: int = 0,
) -> tuple[list[str], list[str], list[str]]:
    """Move ``rotate_count`` cases each way between holdout and public.

    Returns ``(new_holdout_ids, moved_out, moved_in)``. The holdout size is
    preserved and the selection is deterministic for a given rotation index.
    """
    salt_value, _source = resolve_salt(salt)
    ids = [_case_id(case) for case in cases]
    id_set = set(ids)
    holdout = [case_id for case_id in holdout_ids if case_id in id_set]
    holdout_set = set(holdout)
    public = [case_id for case_id in ids if case_id not in holdout_set]
    k = max(1, int(rotate_count))
    k = min(k, len(holdout), len(public))
    if k <= 0:
        return holdout, [], []
    round_seed = int(seed) + int(rotation_index) + 1
    holdout_ranked = sorted(
        holdout,
        key=lambda case_id: (
            rank_case(case_id, salt_value, round_seed),
            case_id,
        ),
    )
    public_ranked = sorted(
        public,
        key=lambda case_id: (
            rank_case(case_id, salt_value, round_seed),
            case_id,
        ),
    )
    moved_out = holdout_ranked[:k]
    moved_in = public_ranked[:k]
    new_holdout_set = (holdout_set - set(moved_out)) | set(moved_in)
    new_holdout = [case_id for case_id in ids if case_id in new_holdout_set]
    return new_holdout, moved_out, moved_in


def derive_holdout_ids(
    cases,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = DEFAULT_SEED,
    salt: str | None = None,
    rotation_index: int = 0,
    rotate_count: int = 1,
) -> list[str]:
    """Recompute the holdout ids from the initial split and rotations."""
    holdout, _public = split_cases(
        cases, fraction=fraction, seed=seed, salt=salt
    )
    for index in range(max(0, int(rotation_index))):
        holdout, _moved_out, _moved_in = rotate_holdout(
            cases,
            holdout,
            rotate_count=rotate_count,
            salt=salt,
            seed=seed,
            rotation_index=index,
        )
    return holdout


def _category_counts(cases, ids: list[str]) -> dict[str, int]:
    by_id = {_case_id(case): case for case in cases}
    counts: dict[str, int] = {}
    for case_id in ids:
        category = _case_category(by_id[case_id]) or "unknown"
        counts[category] = counts.get(category, 0) + 1
    return {name: counts[name] for name in sorted(counts)}


def build_holdout_manifest(
    cases,
    holdout_ids: list[str],
    *,
    salt: str | None = None,
    salt_source: str | None = None,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = DEFAULT_SEED,
    rotation_index: int = 0,
    rotate_count: int = 1,
    rotated_out: list[str] | None = None,
    rotated_in: list[str] | None = None,
    rotation_history: list[dict] | None = None,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
    reveal: bool = True,
) -> dict:
    """Build the holdout manifest with per-case and aggregate commitments."""
    salt_value, resolved_source = resolve_salt(salt)
    source = salt_source or resolved_source
    by_id = {_case_id(case): case for case in cases}
    ordered_ids = [_case_id(case) for case in cases]
    holdout = [
        str(case_id) for case_id in holdout_ids if str(case_id) in by_id
    ]
    holdout_set = set(holdout)
    public = [case_id for case_id in ordered_ids if case_id not in holdout_set]
    commitments = {
        case_id: case_commitment(
            case_id, _case_expected(by_id[case_id]), salt_value
        )
        for case_id in holdout
    }
    commitment = aggregate_commitment(commitments)
    total = len(ordered_ids)
    actual_fraction = len(holdout) / total if total else 0.0
    rotation_history = list(rotation_history or [])
    manifest = {
        "verdict": (
            f"Holdout: {len(holdout)}/{total} cases "
            f"({actual_fraction * 100:.1f}%), commitment "
            f"{commitment[:12]}, rotation {int(rotation_index)}."
        ),
        "config": {
            "holdout_fraction": float(fraction),
            "holdout_fraction_actual": float(actual_fraction),
            "seed": int(seed),
            "salt_source": source,
            "salt_hash": hashlib.sha256(
                salt_value.encode("utf-8")
            ).hexdigest(),
            "gap_threshold": float(gap_threshold),
            "rotation_index": int(rotation_index),
            "rotate_count": int(rotate_count),
            "commitment_scheme": (
                "sha256(case_id|expected|salt); aggregate=sha256("
                "sorted 'case_id:hash' lines)"
            ),
        },
        "commitment": commitment,
        "case_commitments": commitments,
        "holdout_count": len(holdout),
        "public_count": len(public),
        "total_count": total,
        "holdout_by_category": _category_counts(cases, holdout),
        "public_by_category": _category_counts(cases, public),
        "rotation": {
            "index": int(rotation_index),
            "rotate_count": int(rotate_count),
            "rotated_out": list(rotated_out or []),
            "rotated_in": list(rotated_in or []),
        },
        "rotation_history": rotation_history,
        "caveats": list(_CAVEATS),
    }
    if reveal:
        manifest["holdout_case_ids"] = list(holdout)
        manifest["public_case_ids"] = list(public)
    else:
        manifest["holdout_case_ids_hashed"] = {
            case_id: hashlib.sha256(case_id.encode("utf-8")).hexdigest()
            for case_id in holdout
        }
    return manifest


def load_holdout_manifest(path: str | Path | None) -> dict | None:
    """Load a holdout manifest, returning ``None`` when missing or invalid."""
    if path is None:
        return None
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not data.get("commitment"):
        return None
    return data


def write_holdout_manifest(path: str | Path, manifest: dict) -> None:
    _write_json(Path(path), manifest)


def _salt_for_manifest(
    manifest: dict, salt: str | None = None
) -> tuple[str, str]:
    if salt:
        return str(salt), "explicit"
    source = str(manifest.get("config", {}).get("salt_source", "default"))
    if source == "env":
        env_salt = os.environ.get(SALT_ENV)
        if not env_salt:
            raise ValueError(
                f"manifest requires {SALT_ENV} to verify commitments"
            )
        return env_salt, "env"
    if source == "default":
        return DEFAULT_SALT, "default"
    raise ValueError(
        "manifest was built with an explicit salt; pass --salt to verify"
    )


def manifest_holdout_ids(
    cases,
    manifest: dict,
    salt: str | None = None,
) -> list[str]:
    """Return the holdout case ids stored in or derived from a manifest."""
    ids = manifest.get("holdout_case_ids")
    if ids is not None:
        return [str(case_id) for case_id in ids]
    salt_value, _source = _salt_for_manifest(manifest, salt)
    config = manifest.get("config", {})
    return derive_holdout_ids(
        cases,
        fraction=float(
            config.get("holdout_fraction", DEFAULT_HOLDOUT_FRACTION)
        ),
        seed=int(config.get("seed", DEFAULT_SEED)),
        salt=salt_value,
        rotation_index=int(config.get("rotation_index", 0)),
        rotate_count=int(config.get("rotate_count", 1)),
    )


def verify_commitments(
    cases,
    manifest: dict,
    salt: str | None = None,
) -> dict:
    """Verify per-case and aggregate commitments for a holdout manifest."""
    try:
        salt_value, salt_source = _salt_for_manifest(manifest, salt)
    except ValueError as exc:
        return {
            "verified": False,
            "error": str(exc),
            "commitment": manifest.get("commitment"),
            "expected_commitment": manifest.get("commitment"),
            "aggregate_ok": False,
            "mismatches": [],
            "missing": [],
            "extra": [],
            "holdout_count": 0,
            "salt_source": manifest.get("config", {}).get("salt_source"),
        }
    by_id = {_case_id(case): case for case in cases}
    config = manifest.get("config", {})
    holdout_ids = manifest.get("holdout_case_ids")
    if holdout_ids is None:
        holdout_ids = derive_holdout_ids(
            cases,
            fraction=float(
                config.get("holdout_fraction", DEFAULT_HOLDOUT_FRACTION)
            ),
            seed=int(config.get("seed", DEFAULT_SEED)),
            salt=salt_value,
            rotation_index=int(config.get("rotation_index", 0)),
            rotate_count=int(config.get("rotate_count", 1)),
        )
    holdout_ids = [str(case_id) for case_id in holdout_ids]
    expected_commitments = manifest.get("case_commitments") or {}
    actual_commitments: dict[str, str] = {}
    mismatches: list[dict] = []
    missing: list[str] = []
    for case_id in holdout_ids:
        case = by_id.get(case_id)
        if case is None:
            missing.append(case_id)
            continue
        actual = case_commitment(
            case_id, _case_expected(case), salt_value
        )
        actual_commitments[case_id] = actual
        expected = expected_commitments.get(case_id)
        if expected != actual:
            mismatches.append(
                {
                    "case_id": case_id,
                    "expected": expected,
                    "actual": actual,
                }
            )
    holdout_set = set(holdout_ids)
    extra = sorted(
        case_id
        for case_id in expected_commitments
        if case_id not in holdout_set
    )
    actual_aggregate = aggregate_commitment(actual_commitments)
    expected_aggregate = manifest.get("commitment")
    aggregate_ok = actual_aggregate == expected_aggregate
    verified = (
        not mismatches
        and not missing
        and not extra
        and aggregate_ok
        and len(actual_commitments) == len(holdout_ids)
    )
    return {
        "verified": bool(verified),
        "error": None,
        "commitment": actual_aggregate,
        "expected_commitment": expected_aggregate,
        "aggregate_ok": bool(aggregate_ok),
        "mismatches": mismatches,
        "missing": missing,
        "extra": extra,
        "holdout_count": len(holdout_ids),
        "salt_source": salt_source,
    }


def initialize_holdout(
    cases,
    path: str | Path = DEFAULT_HOLDOUT_PATH,
    *,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = DEFAULT_SEED,
    salt: str | None = None,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
    reveal: bool = True,
    force: bool = False,
) -> dict:
    """Create the initial holdout manifest if it does not exist."""
    existing = None if force else load_holdout_manifest(path)
    if existing is not None:
        return existing
    holdout_ids, _public = split_cases(
        cases, fraction=fraction, seed=seed, salt=salt
    )
    manifest = build_holdout_manifest(
        cases,
        holdout_ids,
        salt=salt,
        fraction=fraction,
        seed=seed,
        rotation_index=0,
        rotate_count=1,
        gap_threshold=gap_threshold,
        reveal=reveal,
    )
    write_holdout_manifest(path, manifest)
    return manifest


def rotate_holdout_manifest(
    cases,
    path: str | Path = DEFAULT_HOLDOUT_PATH,
    *,
    rotate_count: int = 1,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = DEFAULT_SEED,
    salt: str | None = None,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
    reveal: bool | None = None,
) -> dict:
    """Rotate a subset between public and holdout and update commitments."""
    manifest = load_holdout_manifest(path)
    if manifest is None:
        manifest = initialize_holdout(
            cases,
            path,
            fraction=fraction,
            seed=seed,
            salt=salt,
            gap_threshold=gap_threshold,
            reveal=True if reveal is None else reveal,
        )
    config = manifest.get("config", {})
    salt_value, _source = _salt_for_manifest(manifest, salt)
    source = str(config.get("salt_source", "default"))
    old_index = int(config.get("rotation_index", 0))
    old_history = list(manifest.get("rotation_history") or [])
    old_holdout = manifest.get("holdout_case_ids")
    if old_holdout is None:
        old_holdout = derive_holdout_ids(
            cases,
            fraction=float(
                config.get("holdout_fraction", DEFAULT_HOLDOUT_FRACTION)
            ),
            seed=int(config.get("seed", DEFAULT_SEED)),
            salt=salt_value,
            rotation_index=old_index,
            rotate_count=int(config.get("rotate_count", 1)),
        )
    new_holdout, moved_out, moved_in = rotate_holdout(
        cases,
        old_holdout,
        rotate_count=rotate_count,
        salt=salt_value,
        seed=int(config.get("seed", DEFAULT_SEED)),
        rotation_index=old_index,
    )
    new_index = old_index + 1
    if reveal is None:
        reveal = "holdout_case_ids" in manifest
    new_manifest = build_holdout_manifest(
        cases,
        new_holdout,
        salt=salt_value,
        salt_source=source,
        fraction=float(
            config.get("holdout_fraction", DEFAULT_HOLDOUT_FRACTION)
        ),
        seed=int(config.get("seed", DEFAULT_SEED)),
        rotation_index=new_index,
        rotate_count=rotate_count,
        rotated_out=moved_out,
        rotated_in=moved_in,
        rotation_history=old_history
        + [
            {
                "index": new_index,
                "rotated_out": list(moved_out),
                "rotated_in": list(moved_in),
                "commitment_before": manifest.get("commitment"),
                "commitment_after": None,
            }
        ],
        gap_threshold=float(
            config.get("gap_threshold", gap_threshold)
        ),
        reveal=reveal,
    )
    new_manifest["rotation_history"][-1]["commitment_after"] = (
        new_manifest["commitment"]
    )
    write_holdout_manifest(path, new_manifest)
    return new_manifest


def goodhart_gap(
    public_pass_rate: float | None,
    holdout_pass_rate: float | None,
) -> float | None:
    """Return ``public - holdout`` when both rates are available."""
    if public_pass_rate is None or holdout_pass_rate is None:
        return None
    return float(public_pass_rate) - float(holdout_pass_rate)


def _empty_history(gap_threshold: float) -> dict:
    return {
        "verdict": "Holdout history: no runs recorded yet.",
        "config": {"gap_threshold": float(gap_threshold)},
        "runs": [],
        "alerts": [],
        "latest": None,
        "caveats": list(_CAVEATS),
    }


def load_history(
    path: str | Path | None = DEFAULT_HISTORY_PATH,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
) -> dict:
    """Load the Goodhart history JSON, returning an empty history if absent."""
    if path is None:
        return _empty_history(gap_threshold)
    history_path = Path(path)
    if not history_path.exists():
        return _empty_history(gap_threshold)
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_history(gap_threshold)
    if not isinstance(data, dict):
        return _empty_history(gap_threshold)
    data.setdefault("config", {"gap_threshold": float(gap_threshold)})
    data["config"].setdefault("gap_threshold", float(gap_threshold))
    data.setdefault("runs", [])
    data.setdefault("alerts", [])
    data.setdefault("latest", None)
    data.setdefault("caveats", list(_CAVEATS))
    return data


def _carry_forward(
    runs: list[dict], entry: dict, field: str, model_mode: str
) -> None:
    if entry.get(field) is not None:
        return
    for previous in reversed(runs):
        previous_mode = previous.get(
            "model_mode", previous.get("mode", "")
        )
        if previous_mode != model_mode:
            continue
        if previous.get(field) is not None:
            entry[field] = previous[field]
            return


def record_history(
    path: str | Path | None,
    entry: dict,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
) -> dict:
    """Append a run to the Goodhart history and raise an alert on a gap."""
    history = load_history(path, gap_threshold=gap_threshold)
    runs = history["runs"]
    record = dict(entry)
    model_mode = str(record.get("model_mode", record.get("mode", "")))
    record.setdefault("model_mode", model_mode)
    for field in (
        "public_pass_rate",
        "public_effective_pass_rate",
        "holdout_pass_rate",
        "holdout_effective_pass_rate",
    ):
        _carry_forward(runs, record, field, model_mode)
        record.setdefault(field, None)
    public_effective = record.get("public_effective_pass_rate")
    holdout_effective = record.get("holdout_effective_pass_rate")
    if public_effective is None:
        public_effective = record.get("public_pass_rate")
    if holdout_effective is None:
        holdout_effective = record.get("holdout_pass_rate")
    gap = goodhart_gap(public_effective, holdout_effective)
    raw_gap = goodhart_gap(
        record.get("public_pass_rate"), record.get("holdout_pass_rate")
    )
    threshold = float(gap_threshold)
    alert = bool(gap is not None and gap > threshold)
    raw_alert = bool(raw_gap is not None and raw_gap > threshold)
    record["gap"] = gap
    record["raw_gap"] = raw_gap
    record["gap_threshold"] = threshold
    record["alert"] = alert
    record["raw_alert"] = raw_alert
    if alert:
        record["alert_reason"] = (
            f"public effective pass rate exceeds holdout by "
            f"{gap:.4f} > {threshold:.4f}"
        )
    else:
        record["alert_reason"] = None
    runs.append(record)
    history["latest"] = record
    history["config"]["gap_threshold"] = threshold
    if alert:
        history["alerts"].append(
            {
                "run_id": record.get("run_id"),
                "timestamp": record.get("timestamp"),
                "mode": record.get("mode"),
                "gap": gap,
                "threshold": threshold,
                "reason": record["alert_reason"],
            }
        )
    if gap is not None:
        history["verdict"] = (
            f"Holdout history: {len(runs)} run(s); latest "
            f"{record.get('mode')} gap {gap:.4f} (threshold "
            f"{threshold:.4f}); alerts {len(history['alerts'])}."
        )
    else:
        history["verdict"] = (
            f"Holdout history: {len(runs)} run(s); latest "
            f"{record.get('mode')} gap pending (need public and holdout "
            f"rates); alerts {len(history['alerts'])}."
        )
    history["caveats"] = list(_CAVEATS)
    if path is not None:
        _write_json(Path(path), history)
    return history


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Manage the Phase 11 private holdout split, hash commitments, "
            "rotation, and Goodhart monitoring."
        )
    )
    parser.add_argument("--holdout-path", default=DEFAULT_HOLDOUT_PATH)
    parser.add_argument("--history-path", default=DEFAULT_HISTORY_PATH)
    parser.add_argument(
        "--fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--salt", default=None)
    parser.add_argument(
        "--gap-threshold", type=float, default=DEFAULT_GAP_THRESHOLD
    )
    parser.add_argument(
        "--rotate-holdout",
        action="store_true",
        help=(
            "Move a subset of cases between public and holdout and update "
            "the commitment."
        ),
    )
    parser.add_argument("--rotate-count", type=int, default=1)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify the stored commitment against the current case pool.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print the holdout manifest summary.",
    )
    parser.add_argument(
        "--no-reveal",
        action="store_true",
        help="Do not store holdout case ids in the manifest.",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help=(
            "Evaluate holdout cases only and verify commitments (delegates "
            "to tiny_llm.golden_v3)."
        ),
    )
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--corpus-dir", default="data/phase7/corpus")
    parser.add_argument(
        "--results",
        default=None,
        help=(
            "Results JSON path (default for --holdout: "
            "reports/phase11_holdout_results.json)."
        ),
    )
    parser.add_argument("--check", action="store_true")
    return parser


def _print_manifest(manifest: dict) -> None:
    print(manifest.get("verdict", "Holdout manifest"))
    config = manifest.get("config", {})
    print(
        f"  commitment={manifest.get('commitment')} "
        f"salt_source={config.get('salt_source')} "
        f"rotation={config.get('rotation_index')}"
    )
    rotation = manifest.get("rotation", {})
    if rotation.get("rotated_out") or rotation.get("rotated_in"):
        print(
            f"  rotated_out={rotation.get('rotated_out')} "
            f"rotated_in={rotation.get('rotated_in')}"
        )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .golden_v3 import ALL_CASES

    if args.rotate_holdout:
        manifest = rotate_holdout_manifest(
            ALL_CASES,
            args.holdout_path,
            rotate_count=args.rotate_count,
            fraction=args.fraction,
            seed=args.seed,
            salt=args.salt,
            gap_threshold=args.gap_threshold,
            reveal=False if args.no_reveal else None,
        )
        _print_manifest(manifest)
        if not args.holdout and not args.verify:
            return 0
    if args.holdout:
        from .golden_v3 import run_golden_v3

        if args.results is not None:
            results_path = args.results
        elif args.no_model:
            results_path = None
        else:
            results_path = "reports/phase11_holdout_results.json"
        results = run_golden_v3(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            corpus_dir=args.corpus_dir,
            seed=args.seed,
            results_path=results_path,
            baseline_path=None,
            mode="stub" if args.no_model else "full",
            holdout=True,
            holdout_path=args.holdout_path,
            history_path=args.history_path,
            gap_threshold=args.gap_threshold,
            salt=args.salt,
            check=args.check,
        )
        print(results["verdict"])
        if args.check and not results["summary"]["gate_passed"]:
            return 1
        return 0
    manifest = load_holdout_manifest(args.holdout_path)
    if manifest is None:
        manifest = initialize_holdout(
            ALL_CASES,
            args.holdout_path,
            fraction=args.fraction,
            seed=args.seed,
            salt=args.salt,
            gap_threshold=args.gap_threshold,
            reveal=not args.no_reveal,
        )
        _print_manifest(manifest)
        return 0
    if args.verify:
        verification = verify_commitments(ALL_CASES, manifest, salt=args.salt)
        print(
            "Holdout commitment verified"
            if verification["verified"]
            else "Holdout commitment verification FAILED"
        )
        print(
            f"  commitment={verification['commitment']} "
            f"expected={verification['expected_commitment']} "
            f"mismatches={len(verification['mismatches'])} "
            f"missing={len(verification['missing'])} "
            f"extra={len(verification['extra'])}"
        )
        if verification.get("error"):
            print(f"  error={verification['error']}")
        if args.results:
            _write_json(
                Path(args.results),
                {
                    "verdict": (
                        "Holdout commitment verified."
                        if verification["verified"]
                        else "Holdout commitment verification failed."
                    ),
                    "verification": verification,
                    "manifest": manifest,
                    "caveats": list(_CAVEATS),
                },
            )
        return 0 if verification["verified"] else 1
    _print_manifest(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
