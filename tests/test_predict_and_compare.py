"""Tests for predict.py and compare.py using a fake model."""
import json

import pandas as pd
import pytest

from src.evaluation.compare import paired_table, summarize
from src.evaluation.metrics import file_sha256
from src.evaluation.predict import predict_split, verify_split_hash

SPLIT = pd.DataFrame({
    "email_id": ["001", "002", "003", "004"],
    "text": ["win cash now", "meeting at 3", "free prize", "lunch?"],
    "label": [1, 0, 1, 0],
})


def fake_predict(texts):
    """Says spam whenever the text contains 'free' or 'cash'."""
    return [0.9 if ("free" in t or "cash" in t) else 0.1 for t in texts]


def test_predict_split_follows_contract():
    preds = predict_split(fake_predict, SPLIT, threshold=0.5)
    assert list(preds.columns) == ["email_id", "label", "spam_probability", "predicted_label"]
    assert preds["email_id"].tolist() == ["001", "002", "003", "004"]  # text, order kept
    assert preds["predicted_label"].tolist() == [1, 0, 1, 0]


def test_threshold_is_applied():
    preds = predict_split(fake_predict, SPLIT, threshold=0.95)
    assert preds["predicted_label"].tolist() == [0, 0, 0, 0]


def test_wrong_output_length_is_caught():
    with pytest.raises(ValueError, match="probabilities"):
        predict_split(lambda texts: [0.5], SPLIT)


def test_split_hash_must_match_manifest(tmp_path):
    split = tmp_path / "test.csv"
    SPLIT.to_csv(split, index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {"test": {"sha256": file_sha256(split)}}}))
    verify_split_hash(split, manifest, "test")  # passes

    SPLIT.iloc[:3].to_csv(split, index=False)   # file changed after freezing
    with pytest.raises(ValueError, match="does not match"):
        verify_split_hash(split, manifest, "test")


def test_paired_check_and_summary():
    a = predict_split(fake_predict, SPLIT)                    # all 4 right
    b = predict_split(lambda t: [0.9, 0.9, 0.1, 0.1], SPLIT)  # right on 001, 004
    s = summarize(paired_table(a, b, "nb", "db"), "nb", "db")
    assert s["n_emails"] == 4
    assert s["both_correct"] == 2
    assert s["only_nb_correct"] == 2
    assert s["only_db_correct"] == 0
    assert s["both_wrong"] == 0


def test_paired_check_rejects_different_ids():
    a = predict_split(fake_predict, SPLIT)
    b = predict_split(fake_predict, SPLIT.iloc[:3])
    with pytest.raises(ValueError, match="missing"):
        paired_table(a, b, "nb", "db")
