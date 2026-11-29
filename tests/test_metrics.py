import pytest

from src.evaluation.metrics import (
    accuracy,
    confusion_matrix,
    false_positive_rate,
    legitimate_f1,
    macro_f1,
    spam_f1,
    spam_precision,
    spam_recall,
)


def test_accuracy_smoke():
    assert accuracy([1, 0, 1, 0], [1, 0, 0, 0]) == 0.75


def test_confusion_matrix_small():
    # pairs: (1,1)=TP, (1,0)=FN, (0,0)=TN, (0,1)=FP, (1,1)=TP
    cm = confusion_matrix([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert cm == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}


def test_confusion_matrix_rejects_length_mismatch():
    with pytest.raises(ValueError):
        confusion_matrix([1, 0, 1], [1, 0])


def test_confusion_matrix_rejects_bad_labels():
    with pytest.raises(ValueError):
        confusion_matrix([1, 0, 2], [1, 0, 1])


# Hand-checkable example: TP=36, FP=3, TN=57, FN=4 (same as the mock JSON)
CM = {"tp": 36, "fp": 3, "tn": 57, "fn": 4}


def test_spam_precision():
    assert spam_precision(CM) == pytest.approx(36 / 39)


def test_spam_recall():
    assert spam_recall(CM) == pytest.approx(36 / 40)


def test_spam_f1():
    assert spam_f1(CM) == pytest.approx(72 / 79)


def test_legitimate_f1():
    assert legitimate_f1(CM) == pytest.approx(114 / 121)


def test_macro_f1():
    assert macro_f1(CM) == pytest.approx((72 / 79 + 114 / 121) / 2)


def test_false_positive_rate():
    assert false_positive_rate(CM) == pytest.approx(3 / 60)


def test_no_spam_predicted_does_not_crash():
    # The model never says spam, so precision would be 0/0.
    cm = {"tp": 0, "fp": 0, "tn": 5, "fn": 3}
    assert spam_precision(cm) == 0.0
    assert spam_recall(cm) == 0.0
    assert spam_f1(cm) == 0.0


def test_matches_naive_bayes_reported_numbers():
    # Cross-check against Dion's naive_bayes_preliminary.json
    cm = {"tp": 174, "fp": 3, "tn": 408, "fn": 7}
    assert spam_precision(cm) == pytest.approx(0.9830508474576272)
    assert spam_recall(cm) == pytest.approx(0.9613259668508287)
    assert spam_f1(cm) == pytest.approx(0.9720670391061452)
    assert macro_f1(cm) == pytest.approx(0.9799802507879394)
    assert false_positive_rate(cm) == pytest.approx(0.0072992700729927005)