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