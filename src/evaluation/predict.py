"""Generate a prediction CSV for one model on one frozen split (owner: Luis).

Output follows MASTER_PLAN 4.2 exactly:
    email_id,label,spam_probability,predicted_label

The file is validated before it is written, and the split CSV's SHA256 is
checked against the manifest so predictions can only come from the frozen data.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import REQUIRED_COLUMNS, file_sha256, validate_predictions


def load_split(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"email_id": str})
    missing = {"email_id", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s) {sorted(missing)}")
    return df


def verify_split_hash(split_path, manifest_path, split: str) -> str:
    """Refuse to predict on a file that is not the frozen split."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = manifest["files"][split]["sha256"]
    actual = file_sha256(split_path)
    if actual != expected:
        raise ValueError(f"{split_path} SHA256 {actual[:12]}... does not match the "
                         f"manifest's frozen '{split}' split ({expected[:12]}...)")
    return actual


def predict_split(predict_fn, split_df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Run a model on every email and build the shared prediction table.

    predict_fn: list[str] -> list[float], e.g. model.predict_spam_probability
    """
    texts = split_df["text"].astype(str).tolist()
    probs = predict_fn(texts)
    if len(probs) != len(texts):
        raise ValueError(f"model returned {len(probs)} probabilities for {len(texts)} emails")
    out = pd.DataFrame({
        "email_id": split_df["email_id"].tolist(),
        "label": split_df["label"].astype(int).tolist(),
        "spam_probability": [float(p) for p in probs],
    })
    out["predicted_label"] = (out["spam_probability"] >= threshold).astype(int)
    out = out[REQUIRED_COLUMNS]
    validate_predictions(out, threshold=threshold)
    return out


def load_model(model: str, model_path: str, device: str):
    """Return (predict_fn, threshold) using each owner's own loader."""
    if model == "naive_bayes":
        from src.models.naive_bayes import load_model as load_nb
        return load_nb(model_path).predict_spam_probability, 0.5
    if model == "distilbert":
        from src.models.distilbert_train import load_model as load_db
        clf = load_db(model_path, device=device)
        return clf.predict_spam_probability, clf.threshold
    raise ValueError(f"unknown model '{model}'")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write a model's prediction CSV for a split.")
    parser.add_argument("--model", required=True, choices=["naive_bayes", "distilbert"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--split-file", required=True, help="e.g. data/processed/test.csv")
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--manifest", default="data/processed/manifest.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the model's saved threshold (record why!)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    try:
        verify_split_hash(args.split_file, args.manifest, args.split)
        split_df = load_split(args.split_file)
        predict_fn, model_threshold = load_model(args.model, args.model_path, args.device)
        threshold = args.threshold if args.threshold is not None else model_threshold
        preds = predict_split(predict_fn, split_df, threshold)
    except ValueError as err:
        print(f"FAILED: {err}", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out, index=False)
    print(f"Wrote {out}: {len(preds)} rows, threshold {threshold}, "
          f"{int(preds['predicted_label'].sum())} predicted spam")
    return 0


if __name__ == "__main__":
    sys.exit(main())
