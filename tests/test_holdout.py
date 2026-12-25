"""Tests for the Phase 11 private holdout split, commitments, and Goodhart."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tiny_llm import golden_v3 as g3
from tiny_llm import holdout as h
from tiny_llm.golden_v2 import GoldenCase


def _small_pool() -> list[GoldenCase]:
    return list(g3.ALL_CASES[:10])


def test_commitment_scheme_is_deterministic_and_salted():
    first = h.case_commitment("case_a", "expected_a", "salt-1")
    assert first == h.case_commitment("case_a", "expected_a", "salt-1")
    assert first == hashlib.sha256(
        b"case_a|expected_a|salt-1"
    ).hexdigest()
    assert first != h.case_commitment("case_a", "expected_a", "salt-2")
    assert first != h.case_commitment("case_a", "expected_b", "salt-1")
    assert first != h.case_commitment("case_b", "expected_a", "salt-1")
    commitments = {"case_a": first, "case_b": "b" * 64}
    aggregate = h.aggregate_commitment(commitments)
    assert aggregate == h.aggregate_commitment(
        {"case_b": "b" * 64, "case_a": first}
    )
    assert aggregate == hashlib.sha256(
        f"case_a:{first}\ncase_b:{'b' * 64}".encode("utf-8")
    ).hexdigest()


def test_split_cases_is_deterministic_disjoint_and_about_twenty_percent():
    cases = list(g3.ALL_CASES)
    holdout_ids, public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    assert len(cases) == 160
    assert len(holdout_ids) == 32
    assert len(public_ids) == 128
    assert len(set(holdout_ids)) == len(holdout_ids)
    assert len(set(public_ids)) == len(public_ids)
    assert set(holdout_ids).isdisjoint(public_ids)
    assert set(holdout_ids) | set(public_ids) == {
        case.case_id for case in cases
    }
    again_holdout, again_public = h.split_cases(
        cases, fraction=0.2, seed=1337
    )
    assert again_holdout == holdout_ids
    assert again_public == public_ids
    other_holdout, _other_public = h.split_cases(
        cases, fraction=0.2, seed=1337, salt="other-salt"
    )
    assert other_holdout != holdout_ids
    assert len(other_holdout) == 32


def test_split_cases_preserves_existing_holdout_and_fills_to_target():
    cases = _small_pool()
    holdout_ids, public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    assert len(holdout_ids) == 2
    assert len(public_ids) == 8
    preserved, filled_public = h.split_cases(
        cases,
        fraction=0.2,
        seed=1337,
        existing_holdout=[holdout_ids[0]],
    )
    assert holdout_ids[0] in preserved
    assert len(preserved) == 2
    assert len(filled_public) == 8
    trimmed, trimmed_public = h.split_cases(
        cases,
        fraction=0.2,
        seed=1337,
        existing_holdout=list(cases[i].case_id for i in range(5)),
    )
    assert len(trimmed) == 2
    assert len(trimmed_public) == 8


def test_rotate_holdout_moves_subset_each_way_and_is_deterministic():
    cases = list(g3.ALL_CASES)
    holdout_ids, public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    new_holdout, moved_out, moved_in = h.rotate_holdout(
        cases, holdout_ids, rotate_count=2, seed=1337, rotation_index=0
    )
    assert len(new_holdout) == len(holdout_ids) == 32
    assert len(moved_out) == 2
    assert len(moved_in) == 2
    assert set(moved_out) <= set(holdout_ids)
    assert set(moved_in) <= set(public_ids)
    assert set(moved_out).isdisjoint(new_holdout)
    assert set(moved_in) <= set(new_holdout)
    assert set(new_holdout) | (
        set(public_ids) - set(moved_in) | set(moved_out)
    ) == {case.case_id for case in cases}
    again, again_out, again_in = h.rotate_holdout(
        cases, holdout_ids, rotate_count=2, seed=1337, rotation_index=0
    )
    assert again == new_holdout
    assert again_out == moved_out
    assert again_in == moved_in
    second, _second_out, _second_in = h.rotate_holdout(
        cases, holdout_ids, rotate_count=2, seed=1337, rotation_index=1
    )
    assert second != new_holdout


def test_manifest_commitments_and_verification(tmp_path: Path):
    cases = list(g3.ALL_CASES)
    holdout_ids, public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    manifest = h.build_holdout_manifest(
        cases, holdout_ids, fraction=0.2, seed=1337
    )
    assert manifest["holdout_count"] == 32
    assert manifest["public_count"] == 128
    assert manifest["total_count"] == 160
    assert manifest["config"]["salt_source"] == "default"
    assert manifest["config"]["salt_hash"] == hashlib.sha256(
        h.DEFAULT_SALT.encode("utf-8")
    ).hexdigest()
    assert manifest["holdout_case_ids"] == holdout_ids
    assert manifest["public_case_ids"] == public_ids
    assert len(manifest["case_commitments"]) == 32
    assert manifest["caveats"]
    verification = h.verify_commitments(cases, manifest)
    assert verification["verified"] is True
    assert verification["commitment"] == manifest["commitment"]
    assert verification["mismatches"] == []
    assert verification["missing"] == []
    assert verification["extra"] == []

    tampered = json.loads(json.dumps(manifest))
    tampered["case_commitments"][holdout_ids[0]] = "0" * 64
    bad = h.verify_commitments(cases, tampered)
    assert bad["verified"] is False
    assert len(bad["mismatches"]) == 1

    tampered_aggregate = json.loads(json.dumps(manifest))
    tampered_aggregate["commitment"] = "1" * 64
    bad_aggregate = h.verify_commitments(cases, tampered_aggregate)
    assert bad_aggregate["verified"] is False
    assert bad_aggregate["aggregate_ok"] is False

    wrong_salt = h.verify_commitments(cases, manifest, salt="wrong")
    assert wrong_salt["verified"] is False

    missing_case = h.verify_commitments(
        [case for case in cases if case.case_id != holdout_ids[0]],
        manifest,
    )
    assert missing_case["verified"] is False
    assert missing_case["missing"] == [holdout_ids[0]]

    extra_manifest = json.loads(json.dumps(manifest))
    extra_manifest["case_commitments"]["not_a_case"] = "2" * 64
    extra = h.verify_commitments(cases, extra_manifest)
    assert extra["verified"] is False
    assert extra["extra"] == ["not_a_case"]


def test_manifest_no_reveal_derives_holdout_ids():
    cases = list(g3.ALL_CASES)
    holdout_ids, _public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    manifest = h.build_holdout_manifest(
        cases, holdout_ids, fraction=0.2, seed=1337, reveal=False
    )
    assert "holdout_case_ids" not in manifest
    assert "public_case_ids" not in manifest
    assert "holdout_case_ids_hashed" in manifest
    assert h.manifest_holdout_ids(cases, manifest) == holdout_ids
    assert h.verify_commitments(cases, manifest)["verified"] is True


def test_env_salt_manifest_requires_env_to_verify(monkeypatch):
    cases = _small_pool()
    monkeypatch.setenv(h.SALT_ENV, "env-secret-salt")
    holdout_ids, _public_ids = h.split_cases(cases, fraction=0.2, seed=1337)
    manifest = h.build_holdout_manifest(
        cases, holdout_ids, fraction=0.2, seed=1337
    )
    assert manifest["config"]["salt_source"] == "env"
    assert manifest["config"]["salt_hash"] == hashlib.sha256(
        b"env-secret-salt"
    ).hexdigest()
    assert h.verify_commitments(cases, manifest)["verified"] is True
    monkeypatch.delenv(h.SALT_ENV)
    missing = h.verify_commitments(cases, manifest)
    assert missing["verified"] is False
    assert h.SALT_ENV in missing["error"]
    assert h.verify_commitments(
        cases, manifest, salt="env-secret-salt"
    )["verified"] is True


def test_initialize_and_rotate_manifest_updates_commitment(tmp_path: Path):
    cases = list(g3.ALL_CASES)
    path = tmp_path / "private_holdout.json"
    manifest = h.initialize_holdout(cases, path)
    assert path.exists()
    assert manifest["holdout_count"] == 32
    assert manifest["config"]["rotation_index"] == 0
    assert h.verify_commitments(cases, manifest)["verified"] is True
    rotated = h.rotate_holdout_manifest(
        cases, path, rotate_count=2
    )
    assert rotated["config"]["rotation_index"] == 1
    assert rotated["commitment"] != manifest["commitment"]
    assert len(rotated["rotation"]["rotated_out"]) == 2
    assert len(rotated["rotation"]["rotated_in"]) == 2
    assert len(rotated["rotation_history"]) == 1
    assert rotated["rotation_history"][0]["commitment_before"] == (
        manifest["commitment"]
    )
    assert rotated["rotation_history"][0]["commitment_after"] == (
        rotated["commitment"]
    )
    assert h.verify_commitments(cases, rotated)["verified"] is True
    loaded = h.load_holdout_manifest(path)
    assert loaded["commitment"] == rotated["commitment"]
    assert h.manifest_holdout_ids(cases, loaded) == (
        rotated["holdout_case_ids"]
    )


def test_rotate_manifest_no_reveal_preserves_derivation(tmp_path: Path):
    cases = list(g3.ALL_CASES)
    path = tmp_path / "private_holdout.json"
    manifest = h.initialize_holdout(cases, path, reveal=False)
    assert "holdout_case_ids" not in manifest
    rotated = h.rotate_holdout_manifest(
        cases, path, rotate_count=1, reveal=None
    )
    assert "holdout_case_ids" not in rotated
    assert rotated["config"]["rotation_index"] == 1
    derived = h.derive_holdout_ids(
        cases, fraction=0.2, seed=1337, rotation_index=1, rotate_count=1
    )
    assert h.manifest_holdout_ids(cases, rotated) == derived
    assert h.verify_commitments(cases, rotated)["verified"] is True


def test_goodhart_history_gap_and_alert(tmp_path: Path):
    path = tmp_path / "history.json"
    history = h.record_history(
        path,
        {
            "run_id": "public-1",
            "mode": "full-public",
            "model_mode": "full",
            "public_pass_rate": 0.9,
            "public_effective_pass_rate": 0.95,
        },
    )
    assert history["latest"]["gap"] is None
    assert history["latest"]["alert"] is False
    history = h.record_history(
        path,
        {
            "run_id": "holdout-1",
            "mode": "full-holdout",
            "model_mode": "full",
            "holdout_pass_rate": 0.7,
            "holdout_effective_pass_rate": 0.75,
        },
    )
    latest = history["latest"]
    assert latest["public_pass_rate"] == 0.9
    assert latest["public_effective_pass_rate"] == 0.95
    assert latest["gap"] == pytest.approx(0.2)
    assert latest["raw_gap"] == pytest.approx(0.2)
    assert latest["alert"] is True
    assert len(history["alerts"]) == 1
    assert "exceeds holdout" in latest["alert_reason"]
    loaded = h.load_history(path)
    assert len(loaded["runs"]) == 2
    assert loaded["latest"]["run_id"] == "holdout-1"

    no_alert_path = tmp_path / "history_no_alert.json"
    h.record_history(
        no_alert_path,
        {
            "run_id": "public-2",
            "mode": "full-public",
            "model_mode": "full",
            "public_pass_rate": 0.8,
            "public_effective_pass_rate": 0.8,
        },
    )
    no_alert = h.record_history(
        no_alert_path,
        {
            "run_id": "holdout-2",
            "mode": "full-holdout",
            "model_mode": "full",
            "holdout_pass_rate": 0.7,
            "holdout_effective_pass_rate": 0.7,
        },
    )
    assert no_alert["latest"]["gap"] == pytest.approx(0.1)
    assert no_alert["latest"]["alert"] is False
    assert no_alert["alerts"] == []


def test_history_does_not_carry_rates_across_model_modes(tmp_path: Path):
    path = tmp_path / "history.json"
    h.record_history(
        path,
        {
            "run_id": "full-public",
            "mode": "full-public",
            "model_mode": "full",
            "public_pass_rate": 0.9,
            "public_effective_pass_rate": 0.9,
        },
    )
    history = h.record_history(
        path,
        {
            "run_id": "stub-holdout",
            "mode": "stub-holdout",
            "model_mode": "stub",
            "holdout_pass_rate": 0.8,
            "holdout_effective_pass_rate": 0.8,
        },
    )
    assert history["latest"]["public_pass_rate"] is None
    assert history["latest"]["gap"] is None
    assert history["latest"]["alert"] is False


def test_holdout_cli_verify_and_rotate(tmp_path: Path):
    parser = h.build_parser()
    args = parser.parse_args(
        ["--rotate-holdout", "--rotate-count", "2", "--verify"]
    )
    assert args.rotate_holdout is True
    assert args.rotate_count == 2
    assert args.verify is True
    path = tmp_path / "private_holdout.json"
    results = tmp_path / "verify.json"
    assert h.main(["--holdout-path", str(path)]) == 0
    assert path.exists()
    assert h.main(["--holdout-path", str(path), "--verify"]) == 0
    assert (
        h.main(
            [
                "--holdout-path",
                str(path),
                "--verify",
                "--results",
                str(results),
            ]
        )
        == 0
    )
    payload = json.loads(results.read_text(encoding="utf-8"))
    assert payload["verification"]["verified"] is True
    before = json.loads(path.read_text(encoding="utf-8"))
    assert (
        h.main(
            [
                "--holdout-path",
                str(path),
                "--rotate-holdout",
                "--rotate-count",
                "2",
            ]
        )
        == 0
    )
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["commitment"] != before["commitment"]
    assert after["config"]["rotation_index"] == 1
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["case_commitments"][tampered["holdout_case_ids"][0]] = "0" * 64
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert (
        h.main(
            [
                "--holdout-path",
                str(path),
                "--verify",
                "--results",
                str(tmp_path / "tampered_verify.json"),
            ]
        )
        == 1
    )


def test_golden_v3_holdout_mode_evaluates_only_holdout(tmp_path: Path):
    pool = _small_pool()
    holdout_path = tmp_path / "private_holdout.json"
    results = g3.run_golden_v3(
        mode="stub",
        case_pool=pool,
        holdout=False,
        holdout_path=holdout_path,
        history_path=tmp_path / "history.json",
        results_path=tmp_path / "public.json",
        baseline_path=tmp_path / "baseline.json",
        update_baseline=True,
        record_history_entry=False,
    )
    assert results["summary"]["total"] == 8
    assert all(record["split"] == "public" for record in results["cases"])
    assert results["holdout"]["verification"]["verified"] is True
    holdout_results = g3.run_golden_v3(
        mode="stub",
        case_pool=pool,
        holdout=True,
        holdout_path=holdout_path,
        history_path=tmp_path / "history.json",
        results_path=tmp_path / "holdout.json",
        baseline_path=None,
        record_history_entry=False,
    )
    assert holdout_results["summary"]["total"] == 2
    assert all(
        record["split"] == "holdout" for record in holdout_results["cases"]
    )
    assert holdout_results["holdout"]["verification"]["verified"] is True
    assert holdout_results["summary"]["gate_passed"] is True
    assert (tmp_path / "holdout.json").exists()
