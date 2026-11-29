"""Paired check and side-by-side summary of two models (owner: Luis).

Success gate (MASTER_PLAN section 5, Luis): both prediction files must have
exactly the same test IDs, no missing or extra rows, and the same gold labels.
This script checks that, then lists the emails where the models disagree,
which is a starting point for the error analysis.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import check_against_reference, load_predictions, validate_predictions


def paired_table(preds_a: pd.DataFrame, preds_b: pd.DataFrame,
                 name_a: str, name_b: str) -> pd.DataFrame:
    """Validate both files, confirm they cover the same emails, and join them."""
    validate_predictions(preds_a)
    validate_predictions(preds_b)
    # Treat file A as the reference: same IDs and same gold labels required.
    check_against_reference(preds_b, preds_a[["email_id", "label"]])
    return preds_a.merge(preds_b, on=["email_id", "label"],
                         suffixes=(f"_{name_a}", f"_{name_b}"))


def summarize(paired: pd.DataFrame, name_a: str, name_b: str) -> dict:
    pa, pb = paired[f"predicted_label_{name_a}"], paired[f"predicted_label_{name_b}"]
    right_a, right_b = pa == paired["label"], pb == paired["label"]
    return {
        "models": [name_a, name_b],
        "n_emails": len(paired),
        "both_correct": int((right_a & right_b).sum()),
        "both_wrong": int((~right_a & ~right_b).sum()),
        f"only_{name_a}_correct": int((right_a & ~right_b).sum()),
        f"only_{name_b}_correct": int((~right_a & right_b).sum()),
        "note": "Counts of emails, from the same test IDs for both models.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Paired check of two prediction files.")
    parser.add_argument("--a", required=True, help="first prediction CSV")
    parser.add_argument("--b", required=True, help="second prediction CSV")
    parser.add_argument("--name-a", default="naive_bayes")
    parser.add_argument("--name-b", default="distilbert")
    parser.add_argument("--output", required=True, help="summary JSON")
    parser.add_argument("--disagreements", help="optional CSV of emails the models disagree on")
    args = parser.parse_args(argv)

    try:
        paired = paired_table(load_predictions(args.a), load_predictions(args.b),
                              args.name_a, args.name_b)
    except ValueError as err:
        print(f"FAILED: {err}", file=sys.stderr)
        return 1

    summary = summarize(paired, args.name_a, args.name_b)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASSED paired check: {summary['n_emails']} identical test IDs. Wrote {out}")

    if args.disagreements:
        differ = paired[paired[f"predicted_label_{args.name_a}"]
                        != paired[f"predicted_label_{args.name_b}"]]
        differ.to_csv(args.disagreements, index=False)
        print(f"Wrote {len(differ)} disagreement(s) to {args.disagreements}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
