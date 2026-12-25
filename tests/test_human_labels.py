"""Tests for the Phase 11 human annotation workflow."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from tiny_llm.human_labels import (
    DEFAULT_SEED,
    adjudicate_labels,
    blind_order,
    compute_iaa,
    export_annotation_sheet,
    generate_annotation_draft,
    judge_vs_human_metrics,
    krippendorff_alpha,
    load_annotations,
    load_items_from_phase10,
    main,
    model_model_agreement,
    render_annotation_html,
    run_human_label_pipeline,
    silver_standard_metrics,
)
from tiny_llm.llm_judge import calibration_metrics, cohen_kappa


def _write_phase10(path: Path, n_items: int = 6) -> None:
    samples = []
    for index in range(1, n_items + 1):
        samples.append(
            {
                "id": f"gen_{index:03d}",
                "prompt": f"Prompt {index}.",
                "continuation": f"Continuation {index}.",
                "rubric_score": 3.0 + (index % 3),
                "phase8_llm_score": 3.0,
                "human_score": None,
                "local_score": 4.0,
                "local_passed": True,
                "local_dimensions": {"relevance": 4.0},
                "local_reasoning": "synthetic",
                "binary_rubric_passed": True,
                "binary_rubric_score": 4.0,
                "binary_rubric_criteria": {"on_topic": True},
                "binary_rubric_reasoning": "synthetic",
            }
        )
    payload = {
        "verdict": "synthetic",
        "summary": {"n_generations": len(samples)},
        "config": {"labels_path": "reports/phase8_judge_labels.csv"},
        "samples": samples,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_phase11(
    path: Path,
    *,
    n_items: int = 6,
    scores_4b=None,
    scores_17b=None,
    scores_05b=None,
) -> None:
    scores_4b = scores_4b or [4.0, 3.0, 5.0, 2.0, 4.0, 3.0]
    scores_17b = scores_17b or [4.0, 3.0, 4.0, 2.0, 4.0, 3.0]
    scores_05b = scores_05b or [4.0, 2.0, 5.0, 2.0, 4.0, 3.0]
    samples = []
    for index in range(1, n_items + 1):
        samples.append(
            {
                "id": f"gen_{index:03d}",
                "prompt": f"Prompt {index}.",
                "continuation": f"Continuation {index}.",
                "rubric_score": 3.0 + (index % 3),
                "phase8_llm_score": 3.0,
                "human_score": None,
                "judges": {
                    "qwen2.5-0.5b": {
                        "score": scores_05b[index - 1],
                        "passed": scores_05b[index - 1] >= 3.0,
                        "dimensions": {"relevance": scores_05b[index - 1]},
                        "criteria": {},
                        "reasoning": "synthetic 0.5B",
                        "error": None,
                    },
                    "qwen3:1.7b": {
                        "score": scores_17b[index - 1],
                        "passed": scores_17b[index - 1] >= 3.0,
                        "dimensions": {"relevance": scores_17b[index - 1]},
                        "criteria": {"on_topic": True},
                        "reasoning": "synthetic 1.7B",
                        "error": None,
                    },
                    "qwen3:4b": {
                        "score": scores_4b[index - 1],
                        "passed": scores_4b[index - 1] >= 3.0,
                        "dimensions": {"relevance": scores_4b[index - 1]},
                        "criteria": {"on_topic": True},
                        "reasoning": "synthetic 4B",
                        "error": None,
                    },
                },
            }
        )
    payload = {
        "verdict": "synthetic",
        "summary": {},
        "samples": samples,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


# --- blind export ----------------------------------------------------------


def test_blind_order_deterministic_and_strips_scores():
    items = [
        {
            "id": f"gen_{index:03d}",
            "prompt": f"P{index}",
            "continuation": f"C{index}",
            "local_score": 4.0,
            "rubric_score": 3.0,
        }
        for index in range(1, 9)
    ]
    first = blind_order(items, seed=7)
    second = blind_order(items, seed=7)
    assert first == second
    assert [item["id"] for item in first] != [
        item["id"] for item in items
    ]
    assert sorted(item["id"] for item in first) == sorted(
        item["id"] for item in items
    )
    assert [item["order"] for item in first] == list(range(1, 9))
    for item in first:
        assert set(item) == {"order", "id", "prompt", "continuation"}
    assert blind_order(items, seed=8) != first


def test_export_annotation_sheet_files(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    _write_phase10(phase10_path, n_items=6)
    html_path = tmp_path / "sheet.html"
    csv_path = tmp_path / "sheet.csv"
    jsonl_path = tmp_path / "sheet.jsonl"
    meta = export_annotation_sheet(
        phase10_path,
        html_path,
        csv_path,
        jsonl_path,
        seed=1337,
    )
    assert meta["n_items"] == 6
    assert meta["seed"] == 1337
    assert meta["blind"] is True
    assert meta["suggestions_embedded"] == 0
    assert len(meta["order"]) == 6

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert list(rows[0].keys()) == [
        "order",
        "id",
        "prompt",
        "continuation",
        "human_score",
        "human_notes",
        "annotator_id",
    ]
    assert [row["id"] for row in rows] == meta["order"]
    assert all(row["human_score"] == "" for row in rows)
    assert all(row["human_notes"] == "" for row in rows)
    assert all(row["annotator_id"] == "" for row in rows)
    assert "rubric_score" not in rows[0]
    assert "local_score" not in rows[0]

    lines = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 6
    assert [line["id"] for line in lines] == meta["order"]
    for line in lines:
        assert set(line) == {"order", "id", "prompt", "continuation"}

    html_text = html_path.read_text(encoding="utf-8")
    assert "const ITEMS =" in html_text
    assert "const SUGGESTIONS = {};" in html_text
    assert "localStorage" in html_text
    assert "keydown" in html_text
    assert 'event.key >= "1"' in html_text
    assert "downloadJSONL" in html_text
    assert "downloadCSV" in html_text
    assert "progress-fill" in html_text
    assert "__N_ITEMS__" not in html_text
    assert "__ITEMS_JSON__" not in html_text
    assert "rubric_score" not in html_text
    assert "local_score" not in html_text
    for item_id in meta["order"]:
        assert item_id in html_text


def test_render_annotation_html_escapes_script_close():
    items = [
        {
            "order": 1,
            "id": "gen_001",
            "prompt": "P",
            "continuation": "</script><script>alert(1)</script>",
        }
    ]
    html_text = render_annotation_html(items, {}, seed=1)
    assert html_text.count("</script>") == 1
    assert "<\\/script>" in html_text
    assert "alert(1)" in html_text


def test_export_annotation_sheet_embeds_draft_suggestions(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    _write_phase10(phase10_path, n_items=3)
    draft_path = tmp_path / "draft.jsonl"
    _write_jsonl(
        draft_path,
        [
            {
                "id": "gen_001",
                "suggested_score": 4.33,
                "suggested_reasoning": "Model thinks it is good.",
                "model": "qwen3:4b",
                "source": "model_draft",
                "confirmed": False,
            }
        ],
    )
    html_path = tmp_path / "sheet.html"
    csv_path = tmp_path / "sheet.csv"
    jsonl_path = tmp_path / "sheet.jsonl"
    meta = export_annotation_sheet(
        phase10_path,
        html_path,
        csv_path,
        jsonl_path,
        seed=1337,
        draft_path=draft_path,
    )
    assert meta["suggestions_embedded"] == 1
    html_text = html_path.read_text(encoding="utf-8")
    assert "const SUGGESTIONS = {" in html_text
    assert "suggested_score" in html_text
    assert "Model thinks it is good." in html_text
    assert "model_draft" in html_text
    assert "Reveal model suggestion" in html_text
    # Suggestions are not embedded in the blind ITEMS array.
    items_start = html_text.index("const ITEMS = ")
    items_end = html_text.index(";\nconst SUGGESTIONS", items_start)
    items_json = html_text[items_start + len("const ITEMS = ") : items_end]
    items = json.loads(items_json)
    assert all("suggested_score" not in item for item in items)


# --- import ----------------------------------------------------------------


def test_load_annotations_jsonl_csv_and_drafts(tmp_path):
    jsonl_path = tmp_path / "labels.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "id": "gen_001",
                "annotator_id": "alice",
                "human_score": 4,
                "human_notes": "good",
                "source": "human",
                "confirmed": True,
            },
            {
                "id": "gen_002",
                "annotator_id": "bob",
                "score": 2,
                "notes": "weak",
            },
            {
                "id": "gen_003",
                "annotator_id": "alice",
                "human_score": None,
            },
            {
                "id": "gen_004",
                "annotator_id": "alice",
                "human_score": 9,
            },
            {
                "id": "gen_005",
                "annotator_id": "alice",
                "human_score": None,
                "suggested_score": 5,
                "source": "model_draft",
                "confirmed": False,
            },
            {
                "id": "gen_006",
                "annotator_id": "alice",
                "human_score": 4,
                "source": "human",
                "confirmed": False,
            },
            {
                "id": "gen_001",
                "annotator_id": "alice",
                "human_score": 5,
                "human_notes": "updated",
            },
        ],
    )
    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "order",
                "id",
                "annotator_id",
                "human_score",
                "human_notes",
                "source",
                "confirmed",
            ]
        )
        writer.writerow([1, "gen_001", "carol", 3, "ok", "human", "true"])
        writer.writerow([2, "gen_002", "carol", "", "", "human", "true"])
        writer.writerow([3, "gen_003", "carol", "bad", "", "human", "true"])
        writer.writerow(
            [4, "gen_004", "carol", "", "draft", "model_draft", "false"]
        )

    loaded = load_annotations([jsonl_path, csv_path])
    human = {
        (record["id"], record["annotator_id"]): record
        for record in loaded["human_labels"]
    }
    assert set(human) == {
        ("gen_001", "alice"),
        ("gen_002", "bob"),
        ("gen_001", "carol"),
    }
    assert human[("gen_001", "alice")]["human_score"] == 5.0
    assert human[("gen_001", "alice")]["human_notes"] == "updated"
    assert human[("gen_002", "bob")]["human_score"] == 2.0
    assert human[("gen_002", "bob")]["human_notes"] == "weak"
    assert human[("gen_001", "carol")]["human_score"] == 3.0
    assert len(loaded["duplicates"]) == 1
    assert len(loaded["missing_score_rows"]) == 2
    assert len(loaded["invalid_score_rows"]) == 2
    assert len(loaded["model_drafts"]) == 3
    assert loaded["files"] == [str(jsonl_path), str(csv_path)]
    assert loaded["n_records"] == 10

    empty = load_annotations(None)
    assert empty["human_labels"] == []
    assert empty["files"] == []
    missing = load_annotations(tmp_path / "does_not_exist.jsonl")
    assert missing["human_labels"] == []


def test_load_annotations_json_array(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "gen_001",
                    "annotator_id": "alice",
                    "human_score": 4,
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_annotations(path)
    assert len(loaded["human_labels"]) == 1
    assert loaded["human_labels"][0]["human_score"] == 4.0


# --- IAA and Krippendorff --------------------------------------------------


def test_krippendorff_alpha_known_examples():
    perfect = {
        "alice": {"i1": 4, "i2": 3, "i3": 5},
        "bob": {"i1": 4, "i2": 3, "i3": 5},
    }
    assert krippendorff_alpha(perfect, "ordinal") == pytest.approx(1.0)
    assert krippendorff_alpha(perfect, "nominal") == pytest.approx(1.0)

    known = {
        "alice": {"i1": 1, "i2": 2, "i3": 3, "i4": 4},
        "bob": {"i1": 1, "i2": 2, "i3": 3, "i4": 5},
    }
    assert krippendorff_alpha(known, "nominal") == pytest.approx(0.72)
    assert krippendorff_alpha(known, "ordinal") == pytest.approx(
        0.9783950617
    )

    single = {"alice": {"i1": 4, "i2": 3}}
    assert krippendorff_alpha(single, "ordinal") is None
    same = {
        "alice": {"i1": 4, "i2": 4},
        "bob": {"i1": 4, "i2": 4},
    }
    assert krippendorff_alpha(same, "ordinal") is None
    with pytest.raises(ValueError):
        krippendorff_alpha(perfect, "interval")


def test_compute_iaa_pairwise_and_missing_data():
    labels = [
        {"id": "i1", "annotator_id": "alice", "human_score": 4},
        {"id": "i2", "annotator_id": "alice", "human_score": 3},
        {"id": "i3", "annotator_id": "alice", "human_score": 5},
        {"id": "i1", "annotator_id": "bob", "human_score": 4},
        {"id": "i2", "annotator_id": "bob", "human_score": 4},
        {"id": "i2", "annotator_id": "carol", "human_score": 3},
        {"id": "i3", "annotator_id": "carol", "human_score": 5},
    ]
    iaa = compute_iaa(labels)
    assert iaa is not None
    assert iaa["n_annotators"] == 3
    assert iaa["annotators"] == ["alice", "bob", "carol"]
    assert iaa["n_items_labeled"] == 3
    assert iaa["n_items_multi_annotator"] == 3
    assert iaa["n_pairs"] == 3
    pair = iaa["pairwise"]["alice__vs__bob"]
    assert pair["n_common"] == 2
    assert pair["percent_agreement"] == pytest.approx(0.5)
    assert pair["within_one_agreement"] == pytest.approx(1.0)
    assert pair["cohen_kappa"] == pytest.approx(
        cohen_kappa([4, 3], [4, 4])
    )
    assert pair["quadratic_weighted_kappa"] == pytest.approx(
        cohen_kappa([4, 3], [4, 4], weights="quadratic")
    )
    assert iaa["mean_cohen_kappa"] is not None
    assert iaa["mean_quadratic_weighted_kappa"] is not None
    assert iaa["krippendorff_alpha"]["ordinal"] is not None
    assert iaa["krippendorff_alpha"]["nominal"] is not None

    assert compute_iaa([]) is None
    assert (
        compute_iaa(
            [{"id": "i1", "annotator_id": "alice", "human_score": 4}]
        )
        is None
    )
    no_overlap = [
        {"id": "i1", "annotator_id": "alice", "human_score": 4},
        {"id": "i2", "annotator_id": "bob", "human_score": 3},
    ]
    assert compute_iaa(no_overlap) is None


def test_compute_iaa_perfect_agreement():
    labels = [
        {
            "id": f"i{index}",
            "annotator_id": annotator,
            "human_score": 3 if index % 2 else 4,
        }
        for annotator in ("alice", "bob")
        for index in range(1, 5)
    ]
    iaa = compute_iaa(labels)
    assert iaa["mean_cohen_kappa"] == pytest.approx(1.0)
    assert iaa["mean_quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert iaa["mean_percent_agreement"] == pytest.approx(1.0)
    assert iaa["mean_within_one_agreement"] == pytest.approx(1.0)
    assert iaa["unanimous_agreement_rate"] == pytest.approx(1.0)
    assert iaa["krippendorff_alpha"]["ordinal"] == pytest.approx(1.0)
    assert iaa["krippendorff_alpha"]["nominal"] == pytest.approx(1.0)


# --- adjudication ----------------------------------------------------------


def test_adjudicate_labels_mean_majority_and_disagreements():
    labels = [
        {"id": "i1", "annotator_id": "alice", "human_score": 4},
        {"id": "i1", "annotator_id": "bob", "human_score": 4},
        {"id": "i2", "annotator_id": "alice", "human_score": 2},
        {"id": "i2", "annotator_id": "bob", "human_score": 4},
        {"id": "i3", "annotator_id": "alice", "human_score": 3},
        {"id": "i3", "annotator_id": "bob", "human_score": 3},
        {"id": "i3", "annotator_id": "carol", "human_score": 4},
    ]
    adjudication = adjudicate_labels(
        labels, all_item_ids=["i1", "i2", "i3", "i4"]
    )
    assert adjudication["n_items"] == 4
    assert adjudication["n_labeled"] == 3
    assert adjudication["n_unlabeled"] == 1
    assert adjudication["unlabeled_item_ids"] == ["i4"]
    assert adjudication["n_disagreed"] == 2
    assert adjudication["n_major_disagreement"] == 1

    item1 = adjudication["items"]["i1"]
    assert item1["mean"] == pytest.approx(4.0)
    assert item1["majority"] == pytest.approx(4.0)
    assert item1["adjudicated"] == pytest.approx(4.0)
    assert item1["disagreed"] is False

    item2 = adjudication["items"]["i2"]
    assert item2["mean"] == pytest.approx(3.0)
    assert item2["majority"] is None
    assert item2["adjudicated"] == pytest.approx(3.0)
    assert item2["spread"] == pytest.approx(2.0)
    assert item2["disagreed"] is True
    assert item2["major_disagreement"] is True

    item3 = adjudication["items"]["i3"]
    assert item3["mean"] == pytest.approx(10.0 / 3.0)
    assert item3["majority"] == pytest.approx(3.0)
    assert item3["adjudicated"] == pytest.approx(3.0)
    assert item3["spread"] == pytest.approx(1.0)
    assert item3["disagreed"] is True
    assert item3["major_disagreement"] is False

    assert adjudication["items"]["i4"]["n_annotators"] == 0
    assert adjudication["items"]["i4"]["adjudicated"] is None
    assert [entry["id"] for entry in adjudication["disagreement_list"]] == [
        "i2",
        "i3",
    ]


# --- judge-vs-human and silver standard -----------------------------------


def test_judge_vs_human_metrics_perfect_and_shifted():
    human = {f"i{i}": score for i, score in enumerate([5, 4, 3, 2, 1], 1)}
    perfect = judge_vs_human_metrics(dict(human), human)
    assert perfect["n"] == 5
    assert perfect["binary"]["kappa"] == pytest.approx(1.0)
    assert perfect["binary"]["precision"] == pytest.approx(1.0)
    assert perfect["binary"]["recall"] == pytest.approx(1.0)
    assert perfect["binary"]["f1"] == pytest.approx(1.0)
    assert perfect["quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert perfect["likert"]["pearson_r"] == pytest.approx(1.0)
    assert perfect["likert"]["spearman_rho"] == pytest.approx(1.0)
    assert perfect["likert"]["mean_abs_diff"] == pytest.approx(0.0)
    assert perfect["likert"]["within_one_rate"] == pytest.approx(1.0)
    assert perfect["ece_brier"]["ece"] == pytest.approx(0.2)
    assert perfect["ece_brier"]["brier"] == pytest.approx(0.075)
    two_item = judge_vs_human_metrics(
        {"i1": 1, "i2": 5}, {"i1": 1, "i2": 5}
    )
    assert two_item["ece_brier"]["ece"] == pytest.approx(0.0)
    assert two_item["ece_brier"]["brier"] == pytest.approx(0.0)

    shifted = {f"i{i}": score for i, score in enumerate([4, 4, 3, 2, 2], 1)}
    metrics = judge_vs_human_metrics(shifted, human)
    expected = calibration_metrics(
        [5, 4, 3, 2, 1], [4, 4, 3, 2, 2], 3.0
    )
    assert metrics["binary"] == expected["binary"]
    assert metrics["quadratic_weighted_kappa"] == pytest.approx(
        expected["quadratic_weighted_kappa"]
    )
    assert metrics["likert"] == expected["likert"]
    assert metrics["ece_brier"]["n"] == 5

    partial = judge_vs_human_metrics(
        {"i1": 5, "i2": None, "i3": 3},
        {"i1": 5, "i2": 4, "i3": 3, "i4": 2},
    )
    assert partial["n"] == 2
    assert judge_vs_human_metrics({}, human) is None
    assert judge_vs_human_metrics({"x": 3}, human) is None


def test_model_model_agreement_and_silver_standard():
    scores = {
        "qwen2.5-0.5b": {"i1": 4, "i2": 2, "i3": 5, "i4": 2},
        "qwen3:1.7b": {"i1": 4, "i2": 3, "i3": 4, "i4": 2},
        "qwen3:4b": {"i1": 4, "i2": 3, "i3": 5, "i4": 2},
    }
    agreement = model_model_agreement(scores)
    assert agreement["models"] == [
        "qwen2.5-0.5b",
        "qwen3:1.7b",
        "qwen3:4b",
    ]
    assert agreement["n_pairs"] == 3
    assert set(agreement["pairs"]) == {
        "qwen2.5-0.5b__vs__qwen3:1.7b",
        "qwen2.5-0.5b__vs__qwen3:4b",
        "qwen3:1.7b__vs__qwen3:4b",
    }
    pair = agreement["pairs"]["qwen3:1.7b__vs__qwen3:4b"]
    assert pair["n"] == 4
    assert pair["reference_model"] == "qwen3:1.7b"
    assert pair["judge_model"] == "qwen3:4b"
    assert pair["binary"] is not None
    assert pair["binary_reverse"] is not None
    assert pair["likert"]["pearson_r"] is not None
    assert pair["ece_brier"]["n"] == 4

    silver = silver_standard_metrics(scores, reference_model="qwen3:4b")
    assert silver["available"] is True
    assert silver["is_human"] is False
    assert silver["reference_model"] == "qwen3:4b"
    assert "NOT human" in silver["note"]
    assert set(silver["judges"]) == {"qwen2.5-0.5b", "qwen3:1.7b"}
    assert silver["judges"]["qwen3:1.7b"]["n"] == 4
    assert silver["judges"]["qwen3:1.7b"]["likert"][
        "mean_abs_diff"
    ] == pytest.approx(0.25)

    missing = silver_standard_metrics(scores, reference_model="missing")
    assert missing["available"] is False
    assert missing["is_human"] is False
    assert "unavailable" in missing["error"]


# --- draft and pipeline ----------------------------------------------------


def test_generate_annotation_draft_and_importer_ignores_it(tmp_path):
    phase11_path = tmp_path / "phase11.json"
    _write_phase11(phase11_path, n_items=4)
    draft_path = tmp_path / "draft.jsonl"
    meta = generate_annotation_draft(
        phase11_path, draft_path, model="qwen3:4b", seed=1337
    )
    assert meta["available"] is True
    assert meta["n_items"] == 4
    assert meta["n_with_suggestions"] == 4
    assert meta["source"] == "model_draft"
    assert meta["confirmed"] is False

    records = [
        json.loads(line)
        for line in draft_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 4
    assert sorted(record["id"] for record in records) == [
        "gen_001",
        "gen_002",
        "gen_003",
        "gen_004",
    ]
    for record in records:
        assert record["source"] == "model_draft"
        assert record["confirmed"] is False
        assert record["human_score"] is None
        assert record["model"] == "qwen3:4b"
        assert record["suggested_score"] is not None
        assert "NOT a human label" in record["note"]

    loaded = load_annotations(draft_path)
    assert loaded["human_labels"] == []
    assert len(loaded["model_drafts"]) == 4
    assert loaded["missing_score_rows"] == []


def test_run_human_label_pipeline_pending(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    phase11_path = tmp_path / "phase11.json"
    _write_phase10(phase10_path, n_items=6)
    _write_phase11(phase11_path, n_items=6)
    html_path = tmp_path / "sheet.html"
    csv_path = tmp_path / "sheet.csv"
    jsonl_path = tmp_path / "sheet.jsonl"
    draft_path = tmp_path / "draft.jsonl"
    results_path = tmp_path / "results.json"
    payload = run_human_label_pipeline(
        phase10_path,
        phase11_path,
        html_path,
        csv_path,
        jsonl_path,
        draft_path,
        results_path,
        seed=1337,
    )
    assert results_path.exists()
    assert payload["human_labels_pending"] == 6
    assert payload["human_labels_labeled"] == 0
    assert payload["human_labels_status"] == "pending"
    assert payload["human_metrics"] is None
    assert payload["iaa"] is None
    assert payload["summary"]["human_labels_pending"] == 6
    assert payload["summary"]["human_labels_labeled"] == 0
    assert payload["summary"]["iaa_available"] is False
    assert payload["adjudication"]["n_labeled"] == 0
    assert payload["adjudication"]["n_unlabeled"] == 6

    silver = payload["silver_standard"]
    assert silver["available"] is True
    assert silver["is_human"] is False
    assert silver["reference_model"] == "qwen3:4b"
    assert set(silver["judges"]) == {"qwen2.5-0.5b", "qwen3:1.7b"}
    assert silver["judges"]["qwen3:1.7b"]["n"] == 6
    assert silver["judges"]["qwen2.5-0.5b"]["n"] == 6
    assert "NOT human" in silver["note"]

    agreement = payload["model_model_agreement"]
    assert agreement["n_pairs"] == 3
    assert agreement["pairs"]["qwen3:1.7b__vs__qwen3:4b"]["n"] == 6

    assert payload["annotation_sheet"]["n_items"] == 6
    assert payload["annotation_sheet"]["suggestions_embedded"] == 6
    assert payload["annotation_draft"]["available"] is True
    assert payload["annotation_draft"]["n_with_suggestions"] == 6
    assert html_path.exists() and csv_path.exists() and jsonl_path.exists()
    assert draft_path.exists()
    assert "pending" in payload["verdict"]
    assert payload["caveats"]
    assert payload["blocked"] is False
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    assert saved["human_labels_pending"] == 6
    assert saved["human_metrics"] is None
    assert saved["iaa"] is None


def test_run_human_label_pipeline_with_human_labels(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    phase11_path = tmp_path / "phase11.json"
    _write_phase10(phase10_path, n_items=6)
    _write_phase11(phase11_path, n_items=6)
    labels_path = tmp_path / "human_labels.jsonl"
    records = []
    for index in range(1, 7):
        score = 4 if index % 2 else 3
        for annotator in ("alice", "bob"):
            records.append(
                {
                    "id": f"gen_{index:03d}",
                    "annotator_id": annotator,
                    "human_score": score,
                    "human_notes": f"note {annotator}",
                    "source": "human",
                    "confirmed": True,
                }
            )
    _write_jsonl(labels_path, records)
    results_path = tmp_path / "results.json"
    payload = run_human_label_pipeline(
        phase10_path,
        phase11_path,
        tmp_path / "sheet.html",
        tmp_path / "sheet.csv",
        tmp_path / "sheet.jsonl",
        tmp_path / "draft.jsonl",
        results_path,
        label_paths=[labels_path],
        seed=1337,
    )
    assert payload["human_labels_pending"] == 0
    assert payload["human_labels_labeled"] == 6
    assert payload["human_labels_status"] == "complete"
    assert payload["human_metrics"] is not None
    assert set(payload["human_metrics"]) == {
        "qwen2.5-0.5b",
        "qwen3:1.7b",
        "qwen3:4b",
    }
    for model, metrics in payload["human_metrics"].items():
        assert metrics is not None
        assert metrics["n"] == 6
        assert metrics["binary"]["kappa"] is not None
        assert metrics["likert"]["pearson_r"] is not None
        assert metrics["ece_brier"]["n"] == 6
    assert payload["iaa"] is not None
    assert payload["iaa"]["n_annotators"] == 2
    assert payload["iaa"]["mean_cohen_kappa"] == pytest.approx(1.0)
    assert payload["iaa"]["mean_quadratic_weighted_kappa"] == pytest.approx(
        1.0
    )
    assert payload["iaa"]["mean_percent_agreement"] == pytest.approx(1.0)
    assert payload["adjudication"]["n_labeled"] == 6
    assert payload["adjudication"]["n_disagreed"] == 0
    assert payload["summary"]["human_labels_status"] == "complete"
    assert payload["summary"]["iaa_available"] is True


def test_run_human_label_pipeline_partial_single_annotator(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    phase11_path = tmp_path / "phase11.json"
    _write_phase10(phase10_path, n_items=4)
    _write_phase11(phase11_path, n_items=4)
    labels_path = tmp_path / "partial.jsonl"
    _write_jsonl(
        labels_path,
        [
            {
                "id": "gen_001",
                "annotator_id": "alice",
                "human_score": 4,
            },
            {
                "id": "gen_002",
                "annotator_id": "alice",
                "human_score": 3,
            },
        ],
    )
    payload = run_human_label_pipeline(
        phase10_path,
        phase11_path,
        tmp_path / "sheet.html",
        tmp_path / "sheet.csv",
        tmp_path / "sheet.jsonl",
        tmp_path / "draft.jsonl",
        tmp_path / "results.json",
        label_paths=[labels_path],
    )
    assert payload["human_labels_labeled"] == 2
    assert payload["human_labels_pending"] == 2
    assert payload["human_labels_status"] == "partial"
    assert payload["human_metrics"] is not None
    assert payload["human_metrics"]["qwen3:4b"]["n"] == 2
    assert payload["iaa"] is None
    assert payload["iaa_note"] is not None
    assert payload["adjudication"]["n_labeled"] == 2
    assert payload["adjudication"]["n_unlabeled"] == 2


def test_run_human_label_pipeline_ignores_draft_as_human(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    phase11_path = tmp_path / "phase11.json"
    _write_phase10(phase10_path, n_items=4)
    _write_phase11(phase11_path, n_items=4)
    draft_path = tmp_path / "draft.jsonl"
    generate_annotation_draft(phase11_path, draft_path)
    payload = run_human_label_pipeline(
        phase10_path,
        phase11_path,
        tmp_path / "sheet.html",
        tmp_path / "sheet.csv",
        tmp_path / "sheet.jsonl",
        draft_path,
        tmp_path / "results.json",
        label_paths=[draft_path],
    )
    assert payload["human_labels_labeled"] == 0
    assert payload["human_labels_pending"] == 4
    assert payload["human_metrics"] is None
    assert payload["iaa"] is None
    assert payload["summary"]["model_draft_records_ignored"] == 4


def test_real_phase10_export(tmp_path):
    path = Path("reports/phase10_judge_results.json")
    if not path.exists():
        pytest.skip("phase10 results not present")
    items = load_items_from_phase10(path)
    assert len(items) == 48
    assert all(set(item) == {"id", "prompt", "continuation"} for item in items)
    meta = export_annotation_sheet(
        path,
        tmp_path / "sheet.html",
        tmp_path / "sheet.csv",
        tmp_path / "sheet.jsonl",
        seed=DEFAULT_SEED,
    )
    assert meta["n_items"] == 48
    assert len(set(meta["order"])) == 48
    html_text = (tmp_path / "sheet.html").read_text(encoding="utf-8")
    assert "48 blind story continuations" in html_text
    assert "local_score" not in html_text
    assert "rubric_score" not in html_text


def test_cli_export_and_run(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    phase11_path = tmp_path / "phase11.json"
    _write_phase10(phase10_path, n_items=3)
    _write_phase11(phase11_path, n_items=3)
    assert (
        main(
            [
                "export",
                "--phase10-results",
                str(phase10_path),
                "--html",
                str(tmp_path / "sheet.html"),
                "--csv",
                str(tmp_path / "sheet.csv"),
                "--jsonl",
                str(tmp_path / "sheet.jsonl"),
                "--seed",
                "5",
            ]
        )
        == 0
    )
    assert (tmp_path / "sheet.html").exists()
    assert (
        main(
            [
                "run",
                "--phase10-results",
                str(phase10_path),
                "--phase11-results",
                str(phase11_path),
                "--html",
                str(tmp_path / "run.html"),
                "--csv",
                str(tmp_path / "run.csv"),
                "--jsonl",
                str(tmp_path / "run.jsonl"),
                "--draft",
                str(tmp_path / "run_draft.jsonl"),
                "--out",
                str(tmp_path / "run_results.json"),
            ]
        )
        == 0
    )
    payload = json.loads(
        (tmp_path / "run_results.json").read_text(encoding="utf-8")
    )
    assert payload["human_labels_pending"] == 3
    assert payload["human_metrics"] is None
    assert payload["iaa"] is None
