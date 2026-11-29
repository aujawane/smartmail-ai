import csv
import json
from pathlib import Path


HISTORY_PATH = Path("models/distilbert/base_seed42/history.json")
OUTPUT_PATH = Path("reports/analysis/ablation.csv")


def main():
    with HISTORY_PATH.open("r") as file:
        history = json.load(file)

    epoch_results = history["epochs"]
    best_f1 = max(result["val_spam_f1"] for result in epoch_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment",
                "epochs",
                "validation_loss",
                "validation_accuracy",
                "spam_precision",
                "spam_recall",
                "spam_f1",
                "false_positive_rate",
                "selection",
            ],
        )

        writer.writeheader()

        for result in epoch_results:
            writer.writerow(
                {
                    "experiment": f"epoch_{result['epoch']}",
                    "epochs": result["epoch"],
                    "validation_loss": result["val_loss"],
                    "validation_accuracy": result["val_accuracy"],
                    "spam_precision": result["val_spam_precision"],
                    "spam_recall": result["val_spam_recall"],
                    "spam_f1": result["val_spam_f1"],
                    "false_positive_rate": result[
                        "val_false_positive_rate"
                    ],
                    "selection": (
                        "selected"
                        if result["val_spam_f1"] == best_f1
                        else "not_selected"
                    ),
                }
            )

    print(f"Wrote ablation results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()