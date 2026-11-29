import pytest

from src.evaluation.metrics import accuracy, confusion_matrix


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