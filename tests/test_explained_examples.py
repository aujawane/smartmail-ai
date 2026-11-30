from pathlib import Path

import pandas as pd
import pytest

from src.analysis import explained_examples, report_privacy
from src.analysis.explained_examples import (SYNTHETIC_CHECKS, VALIDATION_CASES, main,
                                             masking_table, recheck_synthetic)
from src.analysis.report_privacy import SIGNATURE, private_words


def toy_predict(texts):
    return [0.9 if "prize" in t.lower() else 0.2 for t in texts]


def test_counts_every_visible_occurrence_and_ignores_the_hidden_tail():
    text = "Subject: prize\nBody: Prize prize. Later prize"
    _, rows = masking_table(toy_predict, text, visible_end=text.index("Later") + 5, label=0)
    by_word = {r["word"]: r for r in rows}
    assert by_word["prize"]["occurrences_masked"] == 3
    assert by_word["later"]["occurrences_masked"] == 1
    assert "subject" not in by_word and "body" not in by_word


def test_false_positive_shift_is_measured_downward_and_flags_a_flip():
    text = "Subject: Free prize\nBody: claim it"
    base, rows = masking_table(toy_predict, text, len(text), label=0)
    assert base == 0.9
    assert rows[0]["word"] == "prize"
    assert rows[0]["change"] == pytest.approx(-0.7)
    assert rows[0]["shift_toward_correct_label"] == pytest.approx(0.7)
    assert rows[0]["flips_prediction"] is True
    assert all(r["flips_prediction"] is False for r in rows[1:])


def test_false_negative_shift_is_measured_upward():
    predict = lambda texts: [0.1 if "meeting" in t.lower() else 0.8 for t in texts]
    text = "Subject: meeting notes\nBody: cheap pills"
    _, rows = masking_table(predict, text, len(text), label=1)
    assert rows[0]["word"] == "meeting"
    assert rows[0]["shift_toward_correct_label"] == pytest.approx(0.7)
    assert rows[0]["flips_prediction"] is True


def test_synthetic_recheck_compares_with_reported_scores():
    reported = {}
    for _, _, original, perturbed, reported_original, reported_perturbed in SYNTHETIC_CHECKS:
        reported[original] = reported_original
        reported[perturbed] = reported_perturbed
    rows = recheck_synthetic(lambda texts: [reported[t] for t in texts])
    assert len(rows) == len(SYNTHETIC_CHECKS)
    assert all(r["matches_reported"] for r in rows)
    assert all(r["source"].startswith("synthetic") for r in rows)
    shifted = recheck_synthetic(lambda texts: [reported[t] + 1e-3 for t in texts])
    assert not any(r["matches_reported"] for r in shifted)


def test_private_words_is_the_last_visible_word_of_signed_cases_only():
    signed = next(iter(report_privacy.SIGNED_CASES))
    assert private_words(signed, ["please", "reply", "Zed"]) == {"zed"}
    assert private_words("other/case", ["please", "reply", "Zed"]) == frozenset()
    assert private_words(signed, []) == frozenset()


class FakeModel:
    max_length = 256
    threshold = 0.5

    @staticmethod
    def tokenizer(text, **kwargs):
        return {"input_ids": text.split(), "offset_mapping": [(0, len(text))]}

    @staticmethod
    def predict_spam_probability(texts):
        return [0.9 - 0.5 * ("please" not in t) - 0.1 * ("Zed" not in t) for t in texts]


def test_masking_report_shows_the_sign_off_as_signature_with_its_measurement(tmp_path, monkeypatch):
    ids = ("case/signed", "case/unsigned")
    text = "Subject: Hi\nBody: please reply. Zed"
    pd.DataFrame({"email_id": ids, "text": text, "label": 0}).to_csv(tmp_path / "val.csv", index=False)
    pd.DataFrame({"email_id": ids, "label": 0, "predicted_label": 1, "spam_probability": 0.9}).to_csv(
        tmp_path / "preds.csv", index=False)
    monkeypatch.setattr(explained_examples, "VALIDATION_CASES", ids)
    monkeypatch.setattr(report_privacy, "SIGNED_CASES", frozenset({"case/signed"}))
    monkeypatch.setattr(explained_examples, "verify_val", lambda path: None)
    monkeypatch.setattr(explained_examples, "load_split",
                        lambda path: pd.read_csv(path, dtype={"email_id": str}))
    monkeypatch.setattr(explained_examples, "load_model", lambda *a, **k: FakeModel())
    output = tmp_path / "masking.csv"
    main(["--val", str(tmp_path / "val.csv"), "--predictions", str(tmp_path / "preds.csv"),
          "--masking-output", str(output), "--recheck-output", str(tmp_path / "recheck.csv")])
    report = pd.read_csv(output)
    signed = report[report["email_id"] == "case/signed"].drop(columns="email_id").reset_index(drop=True)
    unsigned = report[report["email_id"] == "case/unsigned"].drop(columns="email_id").reset_index(drop=True)
    assert list(signed["word"]) == ["please", SIGNATURE, "reply"]
    assert list(unsigned["word"]) == ["please", "zed", "reply"]
    pd.testing.assert_frame_equal(signed.drop(columns="word"), unsigned.drop(columns="word"))
    assert signed.loc[1, "change"] == pytest.approx(-0.1)


def test_cases_are_distinct_validation_ids():
    assert len(set(VALIDATION_CASES)) == 3
    assert all("test" not in case for case in VALIDATION_CASES)


@pytest.mark.parametrize("flag", ["--val", "--predictions"])
def test_refuses_test_split(tmp_path: Path, flag):
    path = tmp_path / "test.csv"
    path.write_text("email_id,text,label\n")
    with pytest.raises(SystemExit, match="validation data only"):
        main([flag, str(path)])
