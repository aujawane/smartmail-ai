from pathlib import Path

import pytest

from src.analysis.explained_examples import (SIGNATURE, SYNTHETIC_CHECKS, VALIDATION_CASES, main,
                                             masking_table, recheck_synthetic, redact_signature)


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


def test_redacts_only_the_last_visible_word_and_keeps_its_measurement():
    text = "Subject: hello\nBody: please reply. Alice\nhidden tail"
    _, rows = masking_table(toy_predict, text, len(text), label=0)
    redacted = redact_signature(text, text.index("hidden") - 1, rows)
    words = [r["word"] for r in redacted]
    assert "alice" not in words and words.count(SIGNATURE) == 1
    assert "hidden" in words and "please" in words
    original = next(r for r in rows if r["word"] == "alice")
    assert next(r for r in redacted if r["word"] == SIGNATURE) == {**original, "word": SIGNATURE}


def test_cases_are_distinct_validation_ids():
    assert len(set(VALIDATION_CASES)) == 3
    assert all("test" not in case for case in VALIDATION_CASES)


@pytest.mark.parametrize("flag", ["--val", "--predictions"])
def test_refuses_test_split(tmp_path: Path, flag):
    path = tmp_path / "test.csv"
    path.write_text("email_id,text,label\n")
    with pytest.raises(SystemExit, match="validation data only"):
        main([flag, str(path)])
