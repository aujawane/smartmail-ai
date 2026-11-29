def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return correct / len(y_true)


def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict:
    """Count TP, FP, TN, FN with 1 = spam as the positive class."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}"
        )

    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t not in (0, 1) or p not in (0, 1):
            raise ValueError(f"labels must be 0 or 1, got true={t}, pred={p}")
        if t == 1 and p == 1:
            tp += 1  # spam, caught
        elif t == 0 and p == 1:
            fp += 1  # legit, wrongly flagged as spam
        elif t == 0 and p == 0:
            tn += 1  # legit, correctly let through
        else:
            fn += 1  # spam, missed
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_divide(numerator: int, denominator: int) -> float:
    """Return numerator / denominator, or 0.0 when the denominator is 0."""
    return numerator / denominator if denominator else 0.0


def spam_precision(cm: dict) -> float:
    """Of the emails flagged as spam, how many really were spam?"""
    return _safe_divide(cm["tp"], cm["tp"] + cm["fp"])


def spam_recall(cm: dict) -> float:
    """Of the real spam emails, how many did the model catch?"""
    return _safe_divide(cm["tp"], cm["tp"] + cm["fn"])


def spam_f1(cm: dict) -> float:
    """Harmonic mean of spam precision and recall: 2TP / (2TP + FP + FN)."""
    return _safe_divide(2 * cm["tp"], 2 * cm["tp"] + cm["fp"] + cm["fn"])


def legitimate_f1(cm: dict) -> float:
    """F1 with legitimate (0) as the positive class: 2TN / (2TN + FN + FP)."""
    return _safe_divide(2 * cm["tn"], 2 * cm["tn"] + cm["fn"] + cm["fp"])


def macro_f1(cm: dict) -> float:
    """Unweighted average of the spam F1 and legitimate F1."""
    return (spam_f1(cm) + legitimate_f1(cm)) / 2


def false_positive_rate(cm: dict) -> float:
    """Of the legitimate emails, how many were wrongly flagged as spam?"""
    return _safe_divide(cm["fp"], cm["fp"] + cm["tn"])