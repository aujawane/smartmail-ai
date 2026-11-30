from pathlib import Path

import pandas as pd
import pytest

from src.analysis import report_privacy, validation_error_supplement
from src.analysis.report_privacy import SIGNATURE
from src.analysis.validation_error_supplement import main, mask_word, word_sensitivity


def toy_predict(texts):
    return [0.9 if "prize" in t.lower() else 0.2 for t in texts]


def test_mask_word_is_whole_word_case_insensitive_and_respects_visible_end():
    text = "Prize prizes prize. Later prize"
    assert mask_word(text, "prize", visible_end=19) == "[MASK] prizes [MASK]. Later prize"


def test_field_labels_are_not_masked_or_tested():
    text = "Subject: body check\nBody: the body"
    assert mask_word(text, "body", len(text)) == "Subject: [MASK] check\nBody: the [MASK]"
    result = word_sensitivity(toy_predict, text, len(text), label=0, top_k=10)
    assert sorted(w for w, _ in result["top"]) == ["body", "check", "the"]


def test_false_positive_ranks_words_that_lower_the_spam_score():
    text = "Subject: Free prize\nBody: claim it"
    result = word_sensitivity(toy_predict, text, len(text), label=0, top_k=2)
    assert result["base_probability"] == 0.9
    assert result["top"][0][0] == "prize"
    assert result["top"][0][1] == pytest.approx(0.7)
    assert result["flips"] is True


def test_words_beyond_visible_end_are_not_tested():
    text = "Subject: hello\nBody: prize"
    result = word_sensitivity(toy_predict, text, text.index("prize"), label=0)
    assert "prize" not in [w for w, _ in result["top"]]
    assert result["max_shift"] == 0.0
    assert result["flips"] is False


def test_false_negative_ranks_words_that_raise_the_spam_score():
    predict = lambda texts: [0.1 if "meeting" in t.lower() else 0.8 for t in texts]
    text = "Subject: meeting notes\nBody: cheap pills"
    result = word_sensitivity(predict, text, len(text), label=1)
    assert result["top"][0] == ("meeting", pytest.approx(0.7))
    assert result["flips"] is True


SIGNED_TEXT = "Subject: Hi\nBody: please reply. Zed"


class FakeModel:
    max_length = 256
    threshold = 0.5

    @staticmethod
    def tokenizer(text, **kwargs):
        return {"input_ids": text.split(), "offset_mapping": [(0, len(text))]}

    @staticmethod
    def predict_spam_probability(texts):
        return [0.9 - 0.5 * ("please" not in t) - 0.1 * ("Zed" not in t) for t in texts]


def test_report_shows_the_sign_off_as_signature_only_for_signed_cases(tmp_path, monkeypatch):
    ids = ["case/signed", "case/unsigned"]
    pd.DataFrame({"email_id": ids, "text": SIGNED_TEXT, "label": 0}).to_csv(tmp_path / "val.csv", index=False)
    pd.DataFrame({"email_id": ids, "label": 0, "predicted_label": 1, "spam_probability": 0.9}).to_csv(
        tmp_path / "preds.csv", index=False)
    monkeypatch.setattr(report_privacy, "SIGNED_CASES", frozenset({"case/signed"}))
    monkeypatch.setattr(validation_error_supplement, "verify_val", lambda path: None)
    monkeypatch.setattr(validation_error_supplement, "load_split",
                        lambda path: pd.read_csv(path, dtype={"email_id": str}))
    monkeypatch.setattr(validation_error_supplement, "load_model", lambda *a, **k: FakeModel())
    output = tmp_path / "report.csv"
    main(["--val", str(tmp_path / "val.csv"), "--predictions", str(tmp_path / "preds.csv"),
          "--output", str(output)])
    report = pd.read_csv(output).set_index("email_id")
    assert report.loc["case/signed", "top_words_toward_correct_label"] == (
        f"please:+0.5000; {SIGNATURE}:+0.1000; reply:+0.0000")
    assert report.loc["case/unsigned", "top_words_toward_correct_label"] == (
        "please:+0.5000; zed:+0.1000; reply:+0.0000")
    numeric = ["spam_probability", "recomputed_spam_probability", "max_shift_toward_correct_label"]
    assert (report.loc["case/signed", numeric] == report.loc["case/unsigned", numeric]).all()


@pytest.mark.parametrize("flag", ["--val", "--predictions"])
def test_refuses_test_split(tmp_path: Path, flag):
    path = tmp_path / "test.csv"
    path.write_text("email_id,text,label\n")
    with pytest.raises(SystemExit, match="validation data only"):
        main([flag, str(path)])
