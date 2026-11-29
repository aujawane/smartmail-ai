"""Shared evaluation metrics and prediction-file checks for SmartMail AI (owner: Luis)."""

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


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


# ---------------------------------------------------------------------------
# Prediction files: loading, validation, and the metrics JSON report
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = ["email_id", "label", "spam_probability", "predicted_label"]
SCHEMA_VERSION = "1.0"


def file_sha256(path) -> str:
    """SHA256 hash of a file, used to prove which exact file was evaluated."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_predictions(path) -> pd.DataFrame:
    """Read a prediction CSV, keeping email_id as text (never as a number)."""
    return pd.read_csv(path, dtype={"email_id": str})


def validate_predictions(df: pd.DataFrame, threshold: float | None = None) -> None:
    """Check a prediction table follows the shared contract (MASTER_PLAN 4.2).

    Collects every problem it finds, then raises one ValueError listing them,
    so a teammate can fix their whole file in one pass.
    """
    problems = []

    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"columns must be exactly {REQUIRED_COLUMNS}, got {list(df.columns)}"
        )
    if len(df) == 0:
        raise ValueError("prediction file has no rows")

    for col in REQUIRED_COLUMNS:
        missing = int(df[col].isna().sum())
        if missing:
            problems.append(f"{missing} missing value(s) in '{col}'")

    duplicates = df.loc[df["email_id"].duplicated(), "email_id"].tolist()
    if duplicates:
        problems.append(f"{len(duplicates)} duplicate email_id(s), e.g. {duplicates[:3]}")

    for col in ["label", "predicted_label"]:
        bad = df.loc[~df[col].isin([0, 1]), col].tolist()
        if bad:
            problems.append(f"'{col}' must be 0 or 1; found {bad[:3]}")

    probs = pd.to_numeric(df["spam_probability"], errors="coerce")
    finite = probs.apply(lambda p: isinstance(p, float) and math.isfinite(p))
    out_of_range = ~finite | (probs < 0) | (probs > 1)
    if out_of_range.any():
        bad = df.loc[out_of_range, "spam_probability"].tolist()
        problems.append(
            f"{int(out_of_range.sum())} spam_probability value(s) not a finite "
            f"number in [0, 1], e.g. {bad[:3]}"
        )

    # Only check the threshold rule if everything above was fine.
    if threshold is not None and not problems:
        expected = (probs >= threshold).astype(int)
        mismatched = int((expected != df["predicted_label"]).sum())
        if mismatched:
            problems.append(
                f"{mismatched} row(s) where predicted_label does not equal "
                f"spam_probability >= {threshold}"
            )

    if problems:
        raise ValueError("invalid prediction file:\n  - " + "\n  - ".join(problems))


def check_against_manifest(df: pd.DataFrame, manifest: dict, split: str) -> None:
    """Row and class counts must match the frozen split in the manifest."""
    info = manifest["files"][split]
    n_spam = int((df["label"] == 1).sum())
    n_legit = int((df["label"] == 0).sum())
    problems = []
    if len(df) != info["rows"]:
        problems.append(f"{len(df)} rows, manifest says {info['rows']}")
    if n_spam != info["spam"]:
        problems.append(f"{n_spam} spam labels, manifest says {info['spam']}")
    if n_legit != info["legitimate"]:
        problems.append(f"{n_legit} legitimate labels, manifest says {info['legitimate']}")
    if problems:
        raise ValueError(f"does not match the frozen '{split}' split:\n  - "
                         + "\n  - ".join(problems))


def check_against_reference(df: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Predictions must cover exactly the reference IDs, with the gold labels."""
    pred_ids = set(df["email_id"])
    ref_ids = set(reference["email_id"])
    missing = sorted(ref_ids - pred_ids)
    extra = sorted(pred_ids - ref_ids)
    problems = []
    if missing:
        problems.append(f"{len(missing)} reference email(s) missing, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} email(s) not in the reference, e.g. {extra[:3]}")
    if not problems:
        merged = df.merge(reference[["email_id", "label"]], on="email_id",
                          suffixes=("", "_gold"))
        wrong = int((merged["label"] != merged["label_gold"]).sum())
        if wrong:
            problems.append(f"{wrong} row(s) whose label differs from the gold label")
    if problems:
        raise ValueError("does not match the reference split:\n  - "
                         + "\n  - ".join(problems))


def compute_report(df: pd.DataFrame, model_name: str, split: str,
                   threshold: float = 0.5, is_mock: bool = False) -> dict:
    """Build the metrics report from a validated prediction table.

    Top-level keys are flat (spam_f1, tp, data_version, ...) because
    Madeline's plots.py reads them that way. Numerators and denominators
    are kept under "metric_details" so every number can be checked by hand.
    """
    cm = confusion_matrix(df["label"].astype(int).tolist(),
                          df["predicted_label"].astype(int).tolist())
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    n = tp + fp + tn + fn

    return {
        "schema_version": SCHEMA_VERSION,
        "is_mock": is_mock,
        "model": model_name,
        "split": split,
        "threshold": threshold,
        "count": n,
        "n_spam": tp + fn,
        "n_legitimate": tn + fp,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "confusion_matrix": cm,
        "accuracy": _safe_divide(tp + tn, n),
        "spam_precision": spam_precision(cm),
        "spam_recall": spam_recall(cm),
        "spam_f1": spam_f1(cm),
        "legitimate_f1": legitimate_f1(cm),
        "macro_f1": macro_f1(cm),
        "false_positive_rate": false_positive_rate(cm),
        "metric_details": {
            "accuracy": {"numerator": tp + tn, "denominator": n},
            "spam_precision": {"numerator": tp, "denominator": tp + fp},
            "spam_recall": {"numerator": tp, "denominator": tp + fn},
            "spam_f1": {"numerator": 2 * tp, "denominator": 2 * tp + fp + fn},
            "legitimate_f1": {"numerator": 2 * tn, "denominator": 2 * tn + fn + fp},
            "false_positive_rate": {"numerator": fp, "denominator": fp + tn},
            "macro_f1": "mean of spam_f1 and legitimate_f1",
        },
    }


def environment_info() -> dict:
    import numpy
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
    }


def evaluate_file(predictions_path, model_name: str, split: str,
                  manifest_path=None, reference_path=None,
                  threshold: float = 0.5, is_mock: bool = False) -> dict:
    """Load, validate, score, and document one prediction file."""
    df = load_predictions(predictions_path)
    validate_predictions(df, threshold=threshold)

    manifest = None
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        check_against_manifest(df, manifest, split)

    reference_sha = None
    if reference_path:
        reference_sha = file_sha256(reference_path)
        if manifest and reference_sha != manifest["files"][split]["sha256"]:
            raise ValueError(f"{reference_path} hash does not match the manifest; "
                             "it is not the frozen split")
        check_against_reference(df, load_predictions_reference(reference_path))

    report = compute_report(df, model_name, split, threshold, is_mock)
    report["data_version"] = manifest["data_version"] if manifest else None
    report["seed"] = manifest["seed"] if manifest else None
    report["run"] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "predictions_file": str(predictions_path),
        "predictions_sha256": file_sha256(predictions_path),
        "split_sha256_manifest": manifest["files"][split]["sha256"] if manifest else None,
        "reference_file": str(reference_path) if reference_path else None,
        "reference_sha256": reference_sha,
        "checks": {
            "schema": True,
            "manifest_counts": manifest is not None,
            "exact_ids_and_labels": reference_path is not None,
        },
    }
    report["environment"] = environment_info()
    return report


def load_predictions_reference(path) -> pd.DataFrame:
    """Read a frozen split CSV (email_id, text, label)."""
    return pd.read_csv(path, dtype={"email_id": str}, usecols=["email_id", "label"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a prediction CSV and write its metrics JSON.")
    parser.add_argument("--predictions", required=True, help="prediction CSV to score")
    parser.add_argument("--model-name", required=True, help="e.g. naive_bayes, distilbert")
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--manifest", default="data/processed/manifest.json")
    parser.add_argument("--reference", help="frozen split CSV, e.g. data/processed/test.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", required=True, help="where to write the JSON")
    args = parser.parse_args(argv)

    try:
        report = evaluate_file(args.predictions, args.model_name, args.split,
                               args.manifest, args.reference, args.threshold)
    except ValueError as err:
        print(f"FAILED: {err}", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}: {report['model']} on {report['split']} "
          f"({report['count']} emails) spam F1 = {report['spam_f1']:.4f}, "
          f"FPR = {report['false_positive_rate']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
