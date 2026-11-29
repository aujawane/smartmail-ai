"""SmartMail AI charts. Owner: Madeline.

Every chart in the final demo comes from a function in this file. Each
function reads a saved results file (JSON or CSV) written by a teammate and
returns a matplotlib Figure. Nothing here trains a model or computes final
results; the numbers always come from the files.

Inputs, by owner:
  Eduardo  data/processed/manifest.json             -> plot_dataset_split
  Aditya   models/distilbert/base_seed42/history.json -> plot_training_history
  Luis     reports/metrics/{naive_bayes,distilbert}.json
                                                      -> plot_confusion_matrices
                                                      -> plot_metric_comparison
  Sristi   reports/analysis/ablation.csv              -> plot_ablation

Sristi's ablation and error-case files are delivered and used as real data.
Until Luis publishes the final test metrics, the demo uses make_mock_metrics()
for the two test-set charts. make_mock_ablation() is only a fallback if
Sristi's file is missing. Mock data is marked with "is_mock": True, and every
chart drawn from it gets a red "MOCK DATA" banner so it can never be mistaken
for a real result.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# One color per model, used on every chart so the audience can follow them.
MODEL_COLORS = {
    "Naive Bayes": "#4C72B0",
    "DistilBERT": "#DD8452",
}
FALLBACK_COLORS = ["#55A868", "#8172B3", "#937860", "#DA8BC3"]

# Metric keys in the metrics JSON, mapped to the label shown on charts.
# These match the keys in Dion's preliminary metrics file. If Luis's final
# JSON uses different names, change them here and every chart follows.
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "spam_precision": "Spam precision",
    "spam_recall": "Spam recall",
    "spam_f1": "Spam F1",
    "macro_f1": "Macro F1",
}

MOCK_BANNER = "MOCK DATA - NOT REAL RESULTS"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_json(path):
    """Read a JSON results file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_mock(results):
    return bool(results.get("is_mock", False))


def confusion_counts(metrics):
    """Return {"tn", "fp", "fn", "tp"} from a metrics JSON.

    Accepts the counts at the top level (Dion's format) or inside a
    "confusion_matrix" object (a likely format for Luis's file).
    """
    if "confusion_matrix" in metrics:
        source = metrics["confusion_matrix"]
    else:
        source = metrics
    counts = {}
    for key in ["tn", "fp", "fn", "tp"]:
        if key not in source:
            raise KeyError(f"metrics file is missing the confusion-matrix count '{key}'")
        counts[key] = int(source[key])
    return counts


def model_color(name, index=0):
    return MODEL_COLORS.get(name, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


# ---------------------------------------------------------------------------
# Mock data (only until the real files exist)
# ---------------------------------------------------------------------------

def make_mock_metrics(model, n_legit=411, n_spam=181):
    """Fake metrics with the right shape, for building charts early.

    The values are invented placeholders. They are marked is_mock=True and
    every chart drawn from them shows the MOCK banner.
    """
    fp, fn = (20, 30) if model == "Naive Bayes" else (10, 15)
    tn, tp = n_legit - fp, n_spam - fn
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    legit_precision = tn / (tn + fn)
    legit_recall = tn / (tn + fp)
    spam_f1 = 2 * precision * recall / (precision + recall)
    legit_f1 = 2 * legit_precision * legit_recall / (legit_precision + legit_recall)
    return {
        "is_mock": True,
        "model": model,
        "split": "test (MOCK)",
        "data_version": "MOCK",
        "count": n_legit + n_spam,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / (n_legit + n_spam),
        "spam_precision": precision,
        "spam_recall": recall,
        "spam_f1": spam_f1,
        "macro_f1": (spam_f1 + legit_f1) / 2,
        "false_positive_rate": fp / n_legit,
    }


def make_mock_ablation():
    """Fake ablation table in the same shape as Sristi's CSV."""
    return pd.DataFrame({
        "experiment": ["setting_A_MOCK", "setting_B_MOCK"],
        "spam_precision": [0.90, 0.93],
        "spam_recall": [0.92, 0.91],
        "spam_f1": [0.91, 0.92],
        "false_positive_rate": [0.04, 0.03],
        "selection": ["not_selected", "selected"],
        "is_mock": [True, True],
    })


# ---------------------------------------------------------------------------
# Shared chart styling
# ---------------------------------------------------------------------------

def _add_footer(fig, data_version, split, mock):
    """Label the chart with its data source; add a red banner if it is mock."""
    parts = []
    if split:
        parts.append(f"Split: {split}")
    if data_version:
        parts.append(f"Dataset version: {data_version}")
    if parts:
        fig.text(0.99, 0.005, " | ".join(parts), ha="right", va="bottom",
                 fontsize=8, color="#555555")
    if mock:
        fig.text(0.5, 0.5, MOCK_BANNER, ha="center", va="center", fontsize=26,
                 color="red", alpha=0.25, rotation=20, fontweight="bold",
                 transform=fig.transFigure, zorder=10)
        fig.text(0.01, 0.005, MOCK_BANNER, ha="left", va="bottom", fontsize=9,
                 color="red", fontweight="bold")


def _versions(results):
    """List the dataset version(s) of the results, for the chart footer."""
    versions = []
    for r in results:
        version = r.get("data_version")
        if version and str(version) not in versions:
            versions.append(str(version))
    if not versions:
        return None
    return ", ".join(versions)


def save_figure(fig, path, dpi=200):
    """Save a chart as PNG (creates the folder if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_dataset_split(manifest):
    """Stacked bars: legitimate vs spam emails in train, validation and test."""
    splits = [("train", "Train"), ("val", "Validation"), ("test", "Test")]
    files = manifest["files"]
    legit = [files[key]["legitimate"] for key, _ in splits]
    spam = [files[key]["spam"] for key, _ in splits]
    labels = [label for _, label in splits]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(labels, legit, color="#8DA0CB", label="Legitimate (0)")
    ax.bar(labels, spam, bottom=legit, color="#E78AC3", label="Spam (1)")
    for i, (l, s) in enumerate(zip(legit, spam)):
        total = l + s
        ax.text(i, total + max(legit) * 0.02, f"{total:,}\n({s / total:.0%} spam)",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Number of emails")
    tallest = max(legit[i] + spam[i] for i in range(len(legit)))
    ax.set_ylim(0, tallest * 1.2)
    ax.set_title(f"Dataset split: {manifest.get('dataset', 'email corpus')}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _add_footer(fig, manifest.get("data_version"), "train / val / test",
                is_mock(manifest))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_confusion_matrices(metrics_by_model):
    """One confusion matrix per model, side by side, with counts and row %."""
    names = list(metrics_by_model)
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.3), squeeze=False)
    classes = ["Legitimate", "Spam"]
    for ax, name in zip(axes[0], names):
        c = confusion_counts(metrics_by_model[name])
        grid = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
        ax.imshow([[c["tn"] / (c["tn"] + c["fp"]), c["fp"] / (c["tn"] + c["fp"])],
                   [c["fn"] / (c["fn"] + c["tp"]), c["tp"] / (c["fn"] + c["tp"])]],
                  cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            row_total = sum(grid[row])
            for col in range(2):
                share = grid[row][col] / row_total if row_total else 0
                ax.text(col, row, f"{grid[row][col]}\n({share:.1%})", ha="center",
                        va="center", fontsize=12,
                        color="white" if share > 0.5 else "black")
        ax.set_xticks([0, 1], [f"Predicted\n{k}" for k in classes])
        ax.set_yticks([0, 1], [f"Actual\n{k}" for k in classes])
        total = sum(c.values())
        ax.set_title(f"{name}\n({total} emails)")
    fig.suptitle("Confusion matrices on the held-out test set", fontweight="bold")
    results = list(metrics_by_model.values())
    _add_footer(fig, _versions(results), results[0].get("split", "test"),
                any(is_mock(r) for r in results))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_metric_comparison(metrics_by_model, metric_labels=None):
    """Grouped bars comparing the two models on each metric."""
    if metric_labels is None:
        metric_labels = METRIC_LABELS
    names = list(metrics_by_model)

    # Keep only the metrics that every model's file has.
    keys = []
    for key in metric_labels:
        if all(key in metrics_by_model[name] for name in names):
            keys.append(key)
    if not keys:
        raise KeyError(f"none of {list(metric_labels)} found in every metrics file")

    # Lowest score on the chart, used to zoom the y-axis.
    lowest = 1.0
    for name in names:
        for key in keys:
            lowest = min(lowest, metrics_by_model[name][key])

    width = 0.8 / len(names)   # each group of bars takes 80% of the space
    fig, ax = plt.subplots(figsize=(1.7 * len(keys) + 2, 4.5))
    for i, name in enumerate(names):
        values = [metrics_by_model[name][k] for k in keys]
        # Shift this model's bars left or right so the groups sit side by side.
        offset = (i - (len(names) - 1) / 2) * width
        xs = [j + offset for j in range(len(keys))]
        bars = ax.bar(xs, values, width, label=name, color=model_color(name, i))
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], fontsize=8, padding=2)
    ax.set_xticks(range(len(keys)), [metric_labels[k] for k in keys])
    # Zoom the y-axis so small differences are visible, and say so on the axis.
    floor = max(0.0, round(lowest - 0.05, 1))
    ax.set_ylim(floor, 1.06)
    ax.set_yticks([t for t in ax.get_yticks() if floor <= t <= 1.0])   # no ticks above 1
    ax.set_ylabel("Score" + (f" (axis starts at {floor:.1f})" if floor > 0 else ""))
    ax.set_title("Model comparison on the held-out test set", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", ncol=len(names))
    ax.spines[["top", "right"]].set_visible(False)
    results = list(metrics_by_model.values())
    _add_footer(fig, _versions(results), results[0].get("split", "test"),
                any(is_mock(r) for r in results))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_training_history(history, data_version=None,
                          selected_epoch=None, smooth=50):
    """DistilBERT training: loss per step (left) and per-epoch losses (right)."""
    steps = history["steps"]
    epochs = history["epochs"]
    x = [s["step"] for s in steps]
    loss = [s["train_loss"] for s in steps]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(x, loss, color="#BBBBBB", linewidth=0.6, label="Each step")
    left.plot(x, pd.Series(loss).rolling(smooth, min_periods=1).mean(), color=MODEL_COLORS["DistilBERT"],
              linewidth=2, label=f"Average of last {smooth} steps")
    for e in epochs[:-1]:
        left.axvline(e["step"], color="black", linestyle=":", linewidth=1)
        left.text(e["step"], max(loss) * 0.55, f" end of epoch {e['epoch']}",
                  fontsize=8, va="top")
    left.set_xlabel("Training step (batch of 8 emails)")
    left.set_ylabel("Training loss")
    left.set_title("Training loss by step")
    left.legend(frameon=False, loc="upper right")

    ep = [e["epoch"] for e in epochs]
    right.plot(ep, [e["train_loss"] for e in epochs], "o-", label="Training loss")
    right.plot(ep, [e["val_loss"] for e in epochs], "s-", label="Validation loss")
    for e in epochs:
        right.annotate(f"val F1 {e['val_spam_f1']:.3f}", (e["epoch"], e["val_loss"]),
                       textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    if selected_epoch is not None:
        right.axvline(selected_epoch, color="green", linestyle="--", linewidth=1)
        right.text(selected_epoch, right.get_ylim()[1], " selected checkpoint",
                   color="green", fontsize=8, va="top")
    right.set_xticks(ep)
    right.set_xlabel("Epoch")
    right.set_ylabel("Loss")
    right.set_title("Loss after each epoch")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("DistilBERT fine-tuning", fontweight="bold")
    _add_footer(fig, data_version, "train + validation", is_mock(history))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# Columns that may appear in Sristi's ablation table, with chart labels.
ABLATION_METRICS = {
    "spam_precision": "Spam precision",
    "spam_recall": "Spam recall",
    "spam_f1": "Spam F1",
    "val_spam_f1": "Spam F1",
    "validation_accuracy": "Accuracy",
}


def plot_ablation(table, setting_col=None, data_version=None):
    """Sristi's controlled experiment: one group of bars per metric, one bar per setting.

    Reads reports/analysis/ablation.csv (columns: experiment, spam_precision,
    spam_recall, spam_f1, validation_accuracy, false_positive_rate, selection).
    """
    if setting_col is None:
        if "experiment" in table.columns:
            setting_col = "experiment"
        else:
            setting_col = "setting"
    keys = [c for c in ABLATION_METRICS if c in table.columns]
    mock = "is_mock" in table.columns and bool(table["is_mock"].any())
    palette = ["#A1C9F4", "#FFB482", "#8DE5A1", "#FF9F9B"]
    width = 0.8 / len(table)

    fig, ax = plt.subplots(figsize=(1.9 * len(keys) + 2.5, 4.4))
    for i, (_, row) in enumerate(table.iterrows()):
        label = str(row[setting_col]).replace("_", " ")
        if "false_positive_rate" in table.columns:
            label += f" (false positive rate {row['false_positive_rate']:.1%})"
        if str(row.get("selection", "")) == "selected":
            label += ", selected"
        values = [row[k] for k in keys]
        offset = (i - (len(table) - 1) / 2) * width
        xs = [j + offset for j in range(len(keys))]
        bars = ax.bar(xs, values, width, label=label, color=palette[i % len(palette)])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], fontsize=8, padding=2)
    lowest = float(table[keys].min().min())
    floor = max(0.0, round(lowest - 0.05, 1))
    ax.set_xticks(range(len(keys)), [ABLATION_METRICS[k] for k in keys])
    ax.set_ylim(floor, 1.01)
    ax.set_ylabel("Validation score" + (f" (axis starts at {floor:.1f})" if floor else ""))
    ax.set_title("DistilBERT controlled experiment (validation set)", fontweight="bold")
    ax.legend(frameon=False, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.3))
    ax.spines[["top", "right"]].set_visible(False)
    _add_footer(fig, data_version, "validation", mock)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
