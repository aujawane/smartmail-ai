"""List every DistilBERT validation error with word-masking sensitivity.

Integration supplement added by Aditya. It is separate from Srishti's original
analysis (``src/analysis/explainability.py``, ``docs/distilbert_analysis.md``,
``reports/analysis/error_cases.csv``), which it does not modify.

For each misclassified validation email, every distinct word in the part of the
email the model actually sees (the first ``max_length`` tokens) is replaced by
``[MASK]``, one word at a time, and the change in spam probability is recorded.
This is perturbation sensitivity, not a causal explanation of the prediction.

Validation data only: the script refuses ``test.csv`` and checks ``val.csv``
against ``data/processed/manifest.json`` before loading it.

    python -m src.analysis.validation_error_supplement
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable

import pandas as pd

from src.analysis.report_privacy import display_word, private_words
from src.models.distilbert_train import (DatasetVerificationError, load_model, load_split,
                                         sha256_file)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "distilbert" / "base_seed42"
DEFAULT_VAL = REPO_ROOT / "data" / "processed" / "val.csv"
DEFAULT_OUTPUT = REPO_ROOT / "reports" / "analysis" / "validation_error_supplement.csv"
MASK = "[MASK]"
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
FIELD_LABELS = re.compile(r"^(?:Subject|Body):", re.MULTILINE)
OUTPUT_COLUMNS = [
    "email_id", "label", "predicted_label", "error_type", "spam_probability",
    "recomputed_spam_probability", "n_chars", "n_tokens", "truncated", "words_tested",
    "top_words_toward_correct_label", "max_shift_toward_correct_label",
    "single_mask_flips_prediction",
]


def mask_word(text: str, word: str, visible_end: int) -> str:
    """Replace every whole-word, case-insensitive occurrence of ``word`` before ``visible_end``.

    The ``Subject:`` and ``Body:`` field labels of the dataset format are left intact.
    """
    visible = text[:visible_end]
    protected = {m.start() for m in FIELD_LABELS.finditer(visible)}
    pattern = re.compile(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", re.IGNORECASE)
    masked = pattern.sub(lambda m: m.group(0) if m.start() in protected else MASK, visible)
    return masked + text[visible_end:]


def visible_words(text: str, visible_end: int) -> list[str]:
    """Words before ``visible_end`` in order, excluding the ``Subject:``/``Body:`` labels."""
    return WORD_PATTERN.findall(FIELD_LABELS.sub("", text[:visible_end]))


def format_top_words(top: list[tuple[str, float]], private: frozenset[str] = frozenset()) -> str:
    return "; ".join(f"{display_word(w, private)}:{s:+.4f}" for w, s in top)


def word_sensitivity(predict: Callable[[list[str]], list[float]], text: str, visible_end: int,
                     label: int, threshold: float = 0.5, top_k: int = 3) -> dict:
    """Mask each visible word once and rank words by how far masking moves the score
    toward the true label (down for legitimate mail, up for spam)."""
    words = sorted({w.lower() for w in visible_words(text, visible_end)})
    scores = predict([text] + [mask_word(text, w, visible_end) for w in words])
    base = scores[0]
    shifts = [(w, (s - base) if label == 1 else (base - s)) for w, s in zip(words, scores[1:])]
    shifts.sort(key=lambda item: (-item[1], item[0]))
    flips = any(int(s >= threshold) == label for s in scores[1:])
    return {
        "base_probability": base,
        "words_tested": len(words),
        "top": shifts[:top_k],
        "max_shift": shifts[0][1] if shifts else 0.0,
        "flips": flips,
    }


def verify_val(val_path: Path) -> None:
    manifest_path = val_path.parent / "manifest.json"
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]["val"]["sha256"]
    actual = sha256_file(val_path)
    if actual != expected:
        raise DatasetVerificationError(f"{val_path} SHA256 {actual} != manifest {expected}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--predictions", type=Path, default=None,
                        help="defaults to <model-dir>/val_predictions.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    predictions_path = args.predictions or args.model_dir / "val_predictions.csv"
    for path in (args.val, predictions_path):
        if "test" in path.name:
            raise SystemExit(f"Refusing {path}: this analysis uses validation data only.")
    verify_val(args.val)
    val = load_split(args.val)
    preds = pd.read_csv(predictions_path, dtype={"email_id": str}, keep_default_na=False)
    merged = preds.merge(val, on="email_id", suffixes=("", "_val"), validate="one_to_one")
    if len(merged) != len(val) or len(preds) != len(val):
        raise SystemExit("val_predictions.csv does not cover val.csv one-to-one")
    if (merged["label"] != merged["label_val"]).any():
        raise SystemExit("labels in val_predictions.csv differ from val.csv")
    errors = merged[merged["label"] != merged["predicted_label"]]

    model = load_model(args.model_dir, device=args.device)
    rows = []
    for row in errors.itertuples(index=False):
        n_tokens = len(model.tokenizer(row.text, truncation=False, verbose=False)["input_ids"])
        offsets = model.tokenizer(row.text, truncation=True, max_length=model.max_length,
                                  return_offsets_mapping=True)["offset_mapping"]
        visible_end = max(end for _, end in offsets)
        result = word_sensitivity(model.predict_spam_probability, row.text, visible_end,
                                  int(row.label), model.threshold, args.top_k)
        private = private_words(row.email_id, visible_words(row.text, visible_end))
        rows.append({
            "email_id": row.email_id,
            "label": int(row.label),
            "predicted_label": int(row.predicted_label),
            "error_type": "false_positive" if row.label == 0 else "false_negative",
            "spam_probability": float(row.spam_probability),
            "recomputed_spam_probability": result["base_probability"],
            "n_chars": len(row.text),
            "n_tokens": n_tokens,
            "truncated": n_tokens > model.max_length,
            "words_tested": result["words_tested"],
            "top_words_toward_correct_label": format_top_words(result["top"], private),
            "max_shift_toward_correct_label": round(result["max_shift"], 6),
            "single_mask_flips_prediction": result["flips"],
        })
    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS).sort_values(
        ["error_type", "spam_probability"], ascending=[False, False])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    drift = (out["spam_probability"] - out["recomputed_spam_probability"]).abs().max()
    print(f"{len(out)} validation errors "
          f"({(out['error_type'] == 'false_positive').sum()} FP, "
          f"{(out['error_type'] == 'false_negative').sum()} FN) -> {args.output}")
    print(f"max |saved - recomputed| probability: {drift:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
