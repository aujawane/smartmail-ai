"""Measurements behind the supplementary explained examples.

Integration supplement added by Aditya for ``docs/distilbert_explained_examples.md``.
It is separate from Srishti's original analysis (``src/analysis/explainability.py``,
``docs/distilbert_analysis.md``, ``reports/analysis/error_cases.csv``), which it does
not modify.

1. Rechecks Srishti's published perturbations of her two synthetic emails with the
   frozen checkpoint and compares them with the scores reported in her analysis.
2. For three DistilBERT validation errors, masks every distinct word in the part of
   the email the model sees (the first ``max_length`` tokens), one word at a time,
   and records the score change and how many occurrences were masked.

This is perturbation sensitivity, not a causal explanation of the predictions.
Validation data only: the script refuses ``test.csv`` and checks ``val.csv`` against
``data/processed/manifest.json`` before loading it.

    python -m src.analysis.explained_examples
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import pandas as pd

from src.analysis.validation_error_supplement import (FIELD_LABELS, MASK, WORD_PATTERN,
                                                      mask_word, verify_val)
from src.models.distilbert_train import load_model, load_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "distilbert" / "base_seed42"
DEFAULT_VAL = REPO_ROOT / "data" / "processed" / "val.csv"
DEFAULT_MASKING_OUTPUT = REPO_ROOT / "reports" / "analysis" / "explained_examples_masking.csv"
DEFAULT_RECHECK_OUTPUT = REPO_ROOT / "reports" / "analysis" / "synthetic_examples_recheck.csv"
# Saved probabilities were computed on MPS; CPU and MPS differ by up to about 3e-6.
TOLERANCE = 1e-5

VALIDATION_CASES = (
    "20030228_easy_ham/00377.6adf708637c5f1dac1822d80ad0a5740",
    "20050311_spam_2/01337.e490c19d9987a1532dd2e8f1a2e76fdc",
    "20050311_spam_2/00047.3c90d41f59137916d6b80e6f8e16ccba",
)
# Cases whose last visible word is the sender's personal sign-off; it is written to the
# CSV as SIGNATURE so the name is not republished. The measurement itself is unchanged.
SIGNED_CASES = {"20030228_easy_ham/00377.6adf708637c5f1dac1822d80ad0a5740"}
SIGNATURE = "[signature]"

MEETING = "Subject: Project meeting\nBody: Can we meet tomorrow at 3 pm to discuss the assignment?"
PRIZE = "Subject: Free prize\nBody: Click now to claim your reward."
# (example, perturbation, original text, perturbed text, scores reported in docs/distilbert_analysis.md)
SYNTHETIC_CHECKS = (
    ("Project meeting", "remove 'Project'", MEETING, MEETING.replace("Project", "", 1), 0.981846, 0.986961),
    ("Project meeting", "replace 'assignment' with 'project'", MEETING,
     MEETING.replace("assignment", "project", 1), 0.981846, 0.986821),
    ("Project meeting", "mask 'Project'", MEETING, MEETING.replace("Project", MASK, 1), 0.981846, 0.835093),
    ("Project meeting", "mask 'assignment'", MEETING, MEETING.replace("assignment", MASK, 1), 0.981846, 0.925446),
    ("Free prize", "remove 'Free'", PRIZE, PRIZE.replace("Free", "", 1), 0.997090, 0.997019),
    ("Free prize", "mask 'Free'", PRIZE, PRIZE.replace("Free", MASK, 1), 0.997090, 0.991357),
    ("Free prize", "mask 'Click'", PRIZE, PRIZE.replace("Click", MASK, 1), 0.997090, 0.995830),
    ("Free prize", "mask 'reward'", PRIZE, PRIZE.replace("reward", MASK, 1), 0.997090, 0.994152),
)


def masking_table(predict: Callable[[list[str]], list[float]], text: str, visible_end: int,
                  label: int, threshold: float = 0.5) -> tuple[float, list[dict]]:
    """Mask each distinct visible word (all of its visible occurrences) once.

    Returns the unmasked spam probability and one row per word, sorted by how far
    masking moves the score toward the true label (down for legitimate, up for spam).
    """
    content = FIELD_LABELS.sub("", text[:visible_end])
    words = sorted({w.lower() for w in WORD_PATTERN.findall(content)})
    masked_texts = [mask_word(text, w, visible_end) for w in words]
    scores = predict([text] + masked_texts)
    base = float(scores[0])
    hidden_tail = len(text) - visible_end
    already_masked = text[:visible_end].count(MASK)
    rows = []
    for word, masked, score in zip(words, masked_texts, scores[1:]):
        score = float(score)
        visible_masked = masked[:len(masked) - hidden_tail]
        rows.append({
            "word": word,
            "occurrences_masked": visible_masked.count(MASK) - already_masked,
            "masked_spam_probability": score,
            "change": score - base,
            "shift_toward_correct_label": (score - base) if label == 1 else (base - score),
            "flips_prediction": int(score >= threshold) == label,
        })
    rows.sort(key=lambda r: (-r["shift_toward_correct_label"], r["word"]))
    return base, rows


def redact_signature(text: str, visible_end: int, rows: list[dict]) -> list[dict]:
    """Replace the last visible word (the sender's sign-off) with SIGNATURE in the rows."""
    signature = WORD_PATTERN.findall(FIELD_LABELS.sub("", text[:visible_end]))[-1].lower()
    return [{**row, "word": SIGNATURE} if row["word"] == signature else row for row in rows]


def recheck_synthetic(predict: Callable[[list[str]], list[float]]) -> list[dict]:
    """Rerun Srishti's synthetic perturbations and compare them with her reported scores."""
    texts = [t for check in SYNTHETIC_CHECKS for t in (check[2], check[3])]
    scores = [float(s) for s in predict(texts)]
    rows = []
    for i, (example, perturbation, _, _, reported_original, reported_perturbed) in enumerate(SYNTHETIC_CHECKS):
        original, perturbed = scores[2 * i], scores[2 * i + 1]
        rows.append({
            "example": example,
            "source": "synthetic (not from the dataset)",
            "perturbation": perturbation,
            "original_spam_probability": original,
            "perturbed_spam_probability": perturbed,
            "change": perturbed - original,
            "reported_original": reported_original,
            "reported_perturbed": reported_perturbed,
            "matches_reported": abs(original - reported_original) <= TOLERANCE
            and abs(perturbed - reported_perturbed) <= TOLERANCE,
        })
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--predictions", type=Path, default=None,
                        help="defaults to <model-dir>/val_predictions.csv")
    parser.add_argument("--masking-output", type=Path, default=DEFAULT_MASKING_OUTPUT)
    parser.add_argument("--recheck-output", type=Path, default=DEFAULT_RECHECK_OUTPUT)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    predictions_path = args.predictions or args.model_dir / "val_predictions.csv"
    for path in (args.val, predictions_path):
        if "test" in path.name:
            raise SystemExit(f"Refusing {path}: this analysis uses validation data only.")
    verify_val(args.val)
    val = load_split(args.val).set_index("email_id")
    preds = pd.read_csv(predictions_path, dtype={"email_id": str},
                        keep_default_na=False).set_index("email_id")

    model = load_model(args.model_dir, device=args.device)
    rows = []
    for email_id in VALIDATION_CASES:
        text, label = val.loc[email_id, "text"], int(val.loc[email_id, "label"])
        saved = preds.loc[email_id]
        if int(saved["label"]) != label or int(saved["predicted_label"]) == label:
            raise SystemExit(f"{email_id} is not a validation error of the frozen model")
        offsets = model.tokenizer(text, truncation=True, max_length=model.max_length,
                                  return_offsets_mapping=True)["offset_mapping"]
        visible_end = max(end for _, end in offsets)
        base, table = masking_table(model.predict_spam_probability, text, visible_end, label,
                                    model.threshold)
        if abs(base - float(saved["spam_probability"])) > TOLERANCE:
            raise SystemExit(f"{email_id}: recomputed probability {base} differs from the saved "
                             f"{saved['spam_probability']}")
        if email_id in SIGNED_CASES:
            table = redact_signature(text, visible_end, table)
        for row in table:
            rows.append({
                "email_id": email_id,
                "label": label,
                "predicted_label": int(saved["predicted_label"]),
                "error_type": "false_positive" if label == 0 else "false_negative",
                "spam_probability": float(saved["spam_probability"]),
                **row,
            })

    args.masking_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.masking_output, index=False)
    recheck = pd.DataFrame(recheck_synthetic(model.predict_spam_probability))
    recheck.to_csv(args.recheck_output, index=False)
    print(f"{len(rows)} word masks over {len(VALIDATION_CASES)} validation errors -> "
          f"{args.masking_output}")
    print(f"{int(recheck['matches_reported'].sum())} of {len(recheck)} synthetic perturbations match "
          f"Srishti's reported scores -> {args.recheck_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
