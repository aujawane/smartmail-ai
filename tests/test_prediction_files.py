"""Tests for loading and validating prediction CSVs (MASTER_PLAN 4.2)."""
import json

import pandas as pd
import pytest

from src.evaluation.metrics import (
    check_against_manifest,
    check_against_reference,
    evaluate_file,
    validate_predictions,
)

GOOD = pd.DataFrame({
    "email_id": ["a", "b", "c", "d", "e"],
    "label": [1, 1, 0, 0, 1],
    "spam_probability": [0.9, 0.2, 0.1, 0.7, 0.95],
    "predicted_label": [1, 0, 0, 1, 1],
})

MANIFEST = {
    "data_version": "TEST",
    "seed": 42,
    "files": {"test": {"rows": 5, "spam": 3, "legitimate": 2, "sha256": "x"}},
}


def broken(**changes):
    """Copy GOOD and overwrite one column to make a deliberately bad file."""
    df = GOOD.copy()
    for col, values in changes.items():
        df[col] = values
    return df


def test_good_file_passes():
    validate_predictions(GOOD, threshold=0.5)


def test_missing_column():
    with pytest.raises(ValueError, match="columns"):
        validate_predictions(GOOD.drop(columns=["spam_probability"]))


def test_wrong_column_order():
    with pytest.raises(ValueError, match="columns"):
        validate_predictions(GOOD[["label", "email_id", "spam_probability", "predicted_label"]])


def test_probability_above_one():
    with pytest.raises(ValueError, match="spam_probability"):
        validate_predictions(broken(spam_probability=[0.9, 0.2, 0.1, 1.5, 0.95]))


def test_probability_negative():
    with pytest.raises(ValueError, match="spam_probability"):
        validate_predictions(broken(spam_probability=[0.9, -0.1, 0.1, 0.7, 0.95]))


def test_probability_not_a_number():
    with pytest.raises(ValueError):
        validate_predictions(broken(spam_probability=[0.9, float("nan"), 0.1, 0.7, 0.95]))


def test_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        validate_predictions(broken(email_id=["a", "a", "c", "d", "e"]))


def test_label_not_binary():
    with pytest.raises(ValueError, match="'label'"):
        validate_predictions(broken(label=[1, 2, 0, 0, 1]))


def test_predicted_label_disagrees_with_threshold():
    # 0.7 >= 0.5 should be predicted spam (1), not 0
    with pytest.raises(ValueError, match="threshold|>="):
        validate_predictions(broken(predicted_label=[1, 0, 0, 0, 1]), threshold=0.5)


def test_manifest_counts_match():
    check_against_manifest(GOOD, MANIFEST, "test")


def test_manifest_row_count_mismatch():
    with pytest.raises(ValueError, match="rows"):
        check_against_manifest(GOOD.iloc[:4], MANIFEST, "test")


def test_reference_missing_and_extra_ids():
    reference = pd.DataFrame({"email_id": ["a", "b", "c", "d", "z"],
                              "label": [1, 1, 0, 0, 1]})
    with pytest.raises(ValueError, match="missing"):
        check_against_reference(GOOD, reference)


def test_reference_label_mismatch():
    reference = GOOD[["email_id", "label"]].copy()
    reference.loc[0, "label"] = 0
    with pytest.raises(ValueError, match="gold"):
        check_against_reference(GOOD, reference)


def test_evaluate_file_end_to_end(tmp_path):
    preds = tmp_path / "preds.csv"
    GOOD.to_csv(preds, index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(MANIFEST))

    report = evaluate_file(preds, "toy_model", "test", manifest_path=manifest)

    # Same five emails as test_confusion_matrix_small: TP=2, FN=1, TN=1, FP=1
    assert (report["tp"], report["fp"], report["tn"], report["fn"]) == (2, 1, 1, 1)
    assert report["accuracy"] == pytest.approx(3 / 5)
    assert report["metric_details"]["spam_recall"] == {"numerator": 2, "denominator": 3}
    assert report["data_version"] == "TEST"
    assert report["is_mock"] is False
    assert len(report["run"]["predictions_sha256"]) == 64


def test_email_ids_stay_text(tmp_path):
    # IDs like "007" must not turn into the number 7
    df = GOOD.copy()
    df["email_id"] = ["001", "002", "003", "004", "005"]
    preds = tmp_path / "preds.csv"
    df.to_csv(preds, index=False)
    reference = tmp_path / "ref.csv"
    df[["email_id", "label"]].assign(text="x").to_csv(reference, index=False)
    evaluate_file(preds, "toy_model", "test", reference_path=reference)
