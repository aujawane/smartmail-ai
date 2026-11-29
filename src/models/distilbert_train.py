"""Fine-tune DistilBERT for binary email spam classification (SmartMail AI).

Owner: Aditya. Contracts follow MASTER_PLAN.md v1.0:
  * Input CSVs: email_id (str), text (str), label (int; 1 = spam, 0 = legitimate).
  * Train fits parameters, validation selects the checkpoint and threshold.
    The test split is never read here; ``load_split`` refuses files named ``test.csv``.
  * Loadable model exposes ``predict_spam_probability(texts) -> list[float]``.
  * Prediction CSVs use the columns ``email_id,label,spam_probability,predicted_label``.

Run from the repository root:

  python -m src.models.distilbert_train --train data/processed/train.csv \\
      --val data/processed/val.csv --output models/distilbert/base_seed42 \\
      --seed 42 --max-length 256 --epochs 2 --batch-size 8

  python -m src.models.distilbert_train --smoke-test        # SYNTHETIC data only
  python -m src.models.distilbert_train --truncation-report # train/val token lengths

Load a saved checkpoint (for evaluation, ablation and the demo notebook):

  from src.models.distilbert_train import load_model
  model = load_model("models/distilbert/base_seed42/model")
  model.predict_spam_probability(["Subject: Hi\\nBody: Lunch tomorrow?"])

Output directory layout:

  <output>/model/                 selected checkpoint: weights, tokenizer, smartmail_config.json
  <output>/history.json           per-step training loss and per-epoch validation metrics
  <output>/run_metadata.json      command, resolved config, versions, dataset hashes, device
  <output>/val_predictions.csv    validation predictions from the selected checkpoint
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "distilbert_base.json"
MODEL_SUBDIR = "model"
SMARTMAIL_CONFIG_NAME = "smartmail_config.json"
MODEL_DIR_ENV = "SMARTMAIL_DISTILBERT_MODEL"

REQUIRED_COLUMNS = ["email_id", "text", "label"]
PREDICTION_COLUMNS = ["email_id", "label", "spam_probability", "predicted_label"]
ID2LABEL = {0: "legitimate", 1: "spam"}
LABEL2ID = {name: idx for idx, name in ID2LABEL.items()}
SPAM_LABEL = 1

NONDETERMINISM_NOTE = (
    "Seeds are fixed for Python, NumPy and PyTorch, and the shuffle order is seeded. "
    "GPU kernels (CUDA and MPS) are not guaranteed to be bitwise deterministic, so "
    "losses and metrics can differ slightly between runs and devices."
)


# ---------------------------------------------------------------------------
# Configuration and CLI
# ---------------------------------------------------------------------------


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for spam classification (SmartMail AI).",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                        help="JSON config; CLI flags override its values.")
    parser.add_argument("--train", help="Training CSV (email_id,text,label).")
    parser.add_argument("--val", help="Validation CSV (email_id,text,label).")
    parser.add_argument("--output", help="Run directory; created if missing.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-length", type=int, dest="max_length")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, dest="batch_size")
    parser.add_argument("--learning-rate", type=float, dest="learning_rate")
    parser.add_argument("--eval-batch-size", type=int, dest="eval_batch_size")
    parser.add_argument("--max-train-samples", type=int, dest="max_train_samples",
                        help="Stratified, seeded subset of the training split (for quick runs).")
    parser.add_argument("--max-val-samples", type=int, dest="max_val_samples",
                        help="Stratified, seeded subset of the validation split (smoke runs only).")
    parser.add_argument("--max-steps", type=int, dest="max_steps",
                        help="Stop after this many optimizer steps in total.")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow writing into a non-empty output directory.")
    parser.add_argument("--allow-unverified-data", action="store_true",
                        help="Skip the manifest SHA256 check (synthetic/scratch data only; "
                             "recorded in run_metadata.json).")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run end-to-end checks on SYNTHETIC emails, then exit.")
    parser.add_argument("--truncation-report", action="store_true",
                        help="Report the fraction of train/val emails longer than --max-length.")
    return parser


CONFIG_OVERRIDE_KEYS = [
    "train", "val", "output", "seed", "max_length", "epochs", "batch_size",
    "learning_rate", "eval_batch_size", "max_train_samples", "max_val_samples",
    "max_steps", "device",
]


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge the JSON config with CLI overrides (CLI wins when a flag is given)."""
    config = load_config(args.config)
    for key in CONFIG_OVERRIDE_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    config["overwrite"] = bool(getattr(args, "overwrite", False))
    config["require_manifest_match"] = (
        bool(config.get("require_manifest_match", True))
        and not getattr(args, "allow_unverified_data", False)
    )
    config["config_path"] = str(args.config)
    return config


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_split(path: str | Path) -> pd.DataFrame:
    """Load a frozen split and enforce the dataset contract.

    Raises ValueError for the held-out test split, missing columns, labels other
    than 0/1, empty text, or duplicate email IDs.
    """
    path = Path(path)
    if path.name == "test.csv":
        raise ValueError(
            f"Refusing to load {path}: the test split is reserved for the final "
            "held-out evaluation and must not be used for training or selection."
        )
    df = pd.read_csv(path, dtype={"email_id": str, "text": str}, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{path} has labels other than 0 (legitimate) and 1 (spam)")
    df["label"] = labels.astype(int)
    if (df["text"].str.strip() == "").any():
        raise ValueError(f"{path} contains empty text")
    if (df["email_id"].str.strip() == "").any() or df["email_id"].duplicated().any():
        raise ValueError(f"{path} has empty or duplicate email_id values")
    return df.reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Return a seeded subset of about n rows that keeps the label proportions."""
    if n is None or n >= len(df):
        return df
    if n <= 0:
        raise ValueError("subset size must be positive")
    parts = []
    for _, group in df.groupby("label", sort=True):
        k = max(1, round(n * len(group) / len(df)))
        parts.append(group.sample(n=min(k, len(group)), random_state=seed))
    return pd.concat(parts).sort_index().reset_index(drop=True)


class TokenizedEmails(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        encodings = tokenizer(df["text"].tolist(), truncation=True, max_length=max_length)
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = df["label"].astype(int).tolist()
        self.email_ids = df["email_id"].tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def make_collate_fn(tokenizer):
    def collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        batch = tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding="longest",
            return_tensors="pt",
        )
        batch["labels"] = labels
        return dict(batch)

    return collate


def truncation_stats(tokenizer, texts: list[str], max_length: int,
                     labels: list[int] | None = None) -> dict[str, Any]:
    """Token-length statistics including special tokens, and the share above max_length."""
    lengths = np.array(
        [len(ids) for ids in tokenizer(texts, truncation=False, verbose=False)["input_ids"]]
    )

    def summarize(mask: np.ndarray) -> dict[str, Any]:
        subset = lengths[mask]
        truncated = int((subset > max_length).sum())
        return {
            "emails": int(len(subset)),
            "truncated": truncated,
            "truncated_fraction": truncated / len(subset) if len(subset) else 0.0,
            "median_tokens": float(np.median(subset)) if len(subset) else 0.0,
            "p90_tokens": float(np.percentile(subset, 90)) if len(subset) else 0.0,
            "max_tokens": int(subset.max()) if len(subset) else 0,
        }

    stats = {"max_length": max_length, **summarize(np.ones(len(lengths), dtype=bool))}
    if labels is not None:
        label_arr = np.asarray(labels)
        stats["by_label"] = {ID2LABEL[k]: summarize(label_arr == k) for k in sorted(ID2LABEL)}
    return stats


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(preference)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetVerificationError(ValueError):
    """The train/val files do not match the frozen manifest."""


def dataset_provenance(train_path: Path, val_path: Path,
                       require_manifest_match: bool = True) -> dict[str, Any]:
    """Hash train/val and check them against ``manifest.json`` beside the training CSV.

    Fail-closed by default: raises DatasetVerificationError if the manifest is
    missing or unreadable, lacks a train/val SHA256, or either hash differs.
    ``require_manifest_match=False`` (CLI ``--allow-unverified-data``) is only for
    synthetic or scratch data; the run metadata records that verification was skipped.
    """
    train_path, val_path = Path(train_path), Path(val_path)
    info: dict[str, Any] = {
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "manifest_verification": "enforced" if require_manifest_match else "skipped",
        "data_version": None,
        "train_matches_manifest": None,
        "val_matches_manifest": None,
    }
    manifest_path = train_path.parent / "manifest.json"
    problems: list[str] = []
    manifest: dict[str, Any] = {}
    if not manifest_path.exists():
        problems.append(f"no manifest found at {manifest_path}")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"cannot read {manifest_path}: {exc}")
    if manifest:
        files = manifest.get("files", {})
        info["manifest_path"] = str(manifest_path)
        info["data_version"] = manifest.get("data_version")
        info["dataset"] = manifest.get("dataset")
        for split in ("train", "val"):
            expected = files.get(split, {}).get("sha256")
            actual = info[f"{split}_sha256"]
            info[f"{split}_matches_manifest"] = expected == actual
            if not expected:
                problems.append(f"manifest has no files.{split}.sha256")
            elif expected != actual:
                problems.append(f"{split} SHA256 {actual} != manifest {expected}")
    if problems and require_manifest_match:
        raise DatasetVerificationError(
            "Dataset verification failed (frozen-data contract): " + "; ".join(problems)
            + ". Use Eduardo's frozen files, or --allow-unverified-data for synthetic data only."
        )
    info["manifest_problems"] = problems
    return info


def software_versions() -> dict[str, str]:
    import tokenizers
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain", "--", "src", "configs")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "code_uncommitted_changes": bool(status) if status is not None else None,
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def binary_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    """Validation metrics with spam (1) as the positive class."""
    y = np.asarray(labels)
    p = np.asarray(predictions)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "spam_precision": precision,
        "spam_recall": recall,
        "spam_f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support": {"legitimate": tn + fp, "spam": tp + fn},
    }


def spam_probabilities_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"expected logits of shape (batch, 2), got {tuple(logits.shape)}")
    return torch.softmax(logits.float(), dim=-1)[:, SPAM_LABEL]


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, threshold: float) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    labels: list[int] = []
    probabilities: list[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        if not torch.isfinite(outputs.loss):
            raise FloatingPointError("non-finite validation loss")
        total_loss += outputs.loss.item() * batch["labels"].shape[0]
        labels.extend(batch["labels"].tolist())
        probabilities.extend(spam_probabilities_from_logits(outputs.logits).cpu().tolist())
    probs = np.asarray(probabilities)
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise FloatingPointError("validation produced probabilities outside [0, 1]")
    predictions = (probs >= threshold).astype(int).tolist()
    return {
        "loss": total_loss / len(labels),
        "metrics": binary_metrics(labels, predictions),
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def build_model(model_name: str, revision: str | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=revision, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )
    return model, tokenizer


def resolve_hub_commit(model_name: str, revision: str | None) -> str | None:
    """Commit hash of the base model files actually used (read from the local HF cache)."""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(model_name, "config.json", revision=revision)).parent.name
    except Exception:
        return None


def build_optimizer(model, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate)


def save_checkpoint(model, tokenizer, model_dir: Path, smartmail_config: dict[str, Any]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    write_json(model_dir / SMARTMAIL_CONFIG_NAME, smartmail_config)


def prepare_output_dir(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"{output} is not empty; choose a new --output or pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Fine-tune, select the best epoch on validation, and write all run artifacts."""
    from transformers import get_linear_schedule_with_warmup

    started = time.time()
    output = Path(config["output"])
    train_path, val_path = Path(config["train"]), Path(config["val"])
    provenance = dataset_provenance(train_path, val_path,
                                    bool(config.get("require_manifest_match", True)))
    prepare_output_dir(output, config.get("overwrite", False))
    seed = int(config["seed"])
    set_seed(seed)
    device = select_device(config.get("device", "auto"))

    train_full, val_full = load_split(train_path), load_split(val_path)
    overlap = set(train_full["email_id"]) & set(val_full["email_id"])
    if overlap:
        raise ValueError(f"{len(overlap)} email_id values appear in both train and val")
    train_df = stratified_subset(train_full, config.get("max_train_samples"), seed)
    val_df = stratified_subset(val_full, config.get("max_val_samples"), seed)

    model, tokenizer = build_model(config["model_name"], config.get("model_revision"))
    model.to(device)
    max_length = int(config["max_length"])

    truncation = {
        "train": truncation_stats(tokenizer, train_df["text"].tolist(), max_length,
                                  train_df["label"].tolist()),
        "val": truncation_stats(tokenizer, val_df["text"].tolist(), max_length,
                                val_df["label"].tolist()),
    }
    collate = make_collate_fn(tokenizer)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TokenizedEmails(train_df, tokenizer, max_length),
                              batch_size=int(config["batch_size"]), shuffle=True,
                              generator=generator, collate_fn=collate)
    val_dataset = TokenizedEmails(val_df, tokenizer, max_length)
    val_loader = DataLoader(val_dataset, batch_size=int(config["eval_batch_size"]),
                            shuffle=False, collate_fn=collate)

    epochs = int(config["epochs"])
    total_steps = epochs * len(train_loader)
    if config.get("max_steps"):
        total_steps = min(total_steps, int(config["max_steps"]))
    optimizer = build_optimizer(model, float(config["learning_rate"]),
                                float(config["weight_decay"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(float(config["warmup_ratio"]) * total_steps), total_steps
    )
    threshold = float(config["threshold"])
    model_dir = output / MODEL_SUBDIR

    metadata: dict[str, Any] = {
        "command": " ".join(shlex.quote(a) for a in sys.orig_argv),
        "working_directory": os.getcwd(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "device": str(device),
        "software": software_versions(),
        "git": git_state(),
        "base_model": {
            "name": config["model_name"],
            "requested_revision": config.get("model_revision"),
            "hub_commit": resolve_hub_commit(config["model_name"], config.get("model_revision")),
        },
        "dataset": {
            **provenance,
            "train_rows_available": len(train_full),
            "val_rows_available": len(val_full),
            "train_rows_used": len(train_df),
            "val_rows_used": len(val_df),
            "train_label_counts": {ID2LABEL[k]: int(v) for k, v in
                                   train_df["label"].value_counts().sort_index().items()},
            "val_label_counts": {ID2LABEL[k]: int(v) for k, v in
                                 val_df["label"].value_counts().sort_index().items()},
            "is_subset": len(train_df) < len(train_full) or len(val_df) < len(val_full),
        },
        "truncation": truncation,
        "label_mapping": ID2LABEL,
        "threshold": threshold,
        "total_optimizer_steps": total_steps,
        "nondeterminism_note": NONDETERMINISM_NOTE,
    }
    write_json(output / "run_metadata.json", metadata)

    history: dict[str, Any] = {"steps": [], "epochs": []}
    best: dict[str, Any] | None = None
    step = 0
    print(f"[distilbert] device={device} train={len(train_df)} val={len(val_df)} "
          f"steps={total_steps} truncated(train)={truncation['train']['truncated_fraction']:.3f}",
          flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, epoch_examples = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            if outputs.logits.shape != (batch["labels"].shape[0], 2):
                raise ValueError(f"unexpected logits shape {tuple(outputs.logits.shape)}")
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            n = batch["labels"].shape[0]
            epoch_loss += loss.item() * n
            epoch_examples += n
            history["steps"].append({"step": step, "epoch": epoch, "train_loss": loss.item(),
                                     "learning_rate": scheduler.get_last_lr()[0]})
            if step % int(config["log_every"]) == 0 or step == total_steps:
                print(f"[distilbert] epoch {epoch} step {step}/{total_steps} "
                      f"loss {loss.item():.4f}", flush=True)
            if step >= total_steps:
                break

        result = evaluate(model, val_loader, device, threshold)
        record = {
            "epoch": epoch,
            "step": step,
            "train_loss": epoch_loss / epoch_examples,
            "val_loss": result["loss"],
            **{f"val_{k}": v for k, v in result["metrics"].items()},
        }
        history["epochs"].append(record)
        write_json(output / "history.json", history)
        print(f"[distilbert] epoch {epoch}: train_loss {record['train_loss']:.4f} "
              f"val_loss {record['val_loss']:.4f} val_spam_f1 {record['val_spam_f1']:.4f}",
              flush=True)

        is_better = best is None or (
            (record["val_spam_f1"], -record["val_loss"]) > (best["val_spam_f1"], -best["val_loss"])
        )
        if is_better:
            best = record
            save_checkpoint(model, tokenizer, model_dir, {
                "model_name": config["model_name"],
                "model_revision": config.get("model_revision"),
                "max_length": max_length,
                "threshold": threshold,
                "label_mapping": ID2LABEL,
                "positive_label": SPAM_LABEL,
                "selected_epoch": epoch,
                "selected_by": "highest val_spam_f1, ties broken by lower val_loss",
                "data_version": provenance.get("data_version"),
                "train_sha256": provenance["train_sha256"],
                "val_sha256": provenance["val_sha256"],
                "seed": seed,
            })
            pd.DataFrame({
                "email_id": val_dataset.email_ids,
                "label": result["labels"],
                "spam_probability": result["probabilities"],
                "predicted_label": result["predictions"],
            })[PREDICTION_COLUMNS].to_csv(output / "val_predictions.csv", index=False)
        if step >= total_steps:
            break

    metadata.update({
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - started, 1),
        "optimizer_steps_completed": step,
        "selected_epoch": best["epoch"],
        "selected_metrics": best,
        "checkpoint_dir": str(model_dir),
    })
    write_json(output / "run_metadata.json", metadata)
    return {"output": str(output), "model_dir": str(model_dir), "best": best,
            "history": history, "truncation": truncation, "device": str(device)}


# ---------------------------------------------------------------------------
# Inference interface (used by evaluation, ablation, and the demo notebook)
# ---------------------------------------------------------------------------


class DistilBertSpamClassifier:
    """A saved SmartMail DistilBERT checkpoint ready for inference."""

    def __init__(self, model, tokenizer, max_length: int = 256, threshold: float = 0.5,
                 device: torch.device | None = None, batch_size: int = 32,
                 metadata: dict[str, Any] | None = None):
        self.device = device or select_device("auto")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.threshold = threshold
        self.batch_size = batch_size
        self.metadata = metadata or {}

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device: str = "auto",
                        batch_size: int = 32) -> "DistilBertSpamClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        if (model_dir / MODEL_SUBDIR / SMARTMAIL_CONFIG_NAME).exists():
            model_dir = model_dir / MODEL_SUBDIR
        meta_path = model_dir / SMARTMAIL_CONFIG_NAME
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return cls(model, tokenizer,
                   max_length=int(metadata.get("max_length", 256)),
                   threshold=float(metadata.get("threshold", 0.5)),
                   device=select_device(device), batch_size=batch_size, metadata=metadata)

    @torch.no_grad()
    def predict_spam_probability(self, texts: list[str]) -> list[float]:
        """Return one finite spam probability in [0, 1] per input email, in input order.

        The value is softmax(logits)[spam]; it is a probability estimate, not a
        calibrated confidence. Texts longer than ``max_length`` tokens are truncated.
        """
        if isinstance(texts, str):
            raise TypeError("pass a list of strings, not a single string")
        if not all(isinstance(t, str) for t in texts):
            raise TypeError("every email text must be a string")
        probabilities: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(texts[start:start + self.batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            logits = self.model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"]).logits
            probabilities.extend(spam_probabilities_from_logits(logits).cpu().tolist())
        if not all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probabilities):
            raise FloatingPointError("model produced a probability outside [0, 1]")
        return probabilities

    def predict_labels(self, texts: list[str]) -> list[int]:
        return [int(p >= self.threshold) for p in self.predict_spam_probability(texts)]


_LOADED: dict[str, DistilBertSpamClassifier] = {}


def load_model(model_dir: str | Path, device: str = "auto") -> DistilBertSpamClassifier:
    """Load a checkpoint saved by ``train`` (accepts the run dir or its ``model/`` subdir)."""
    return DistilBertSpamClassifier.from_pretrained(model_dir, device=device)


def predict_spam_probability(texts: list[str], model_dir: str | Path | None = None) -> list[float]:
    """Contract function: one spam probability in [0, 1] per email.

    Uses ``model_dir`` if given, otherwise the ``SMARTMAIL_DISTILBERT_MODEL``
    environment variable. The loaded model is cached per directory.
    """
    model_dir = model_dir or os.environ.get(MODEL_DIR_ENV)
    if not model_dir:
        raise ValueError(f"pass model_dir or set {MODEL_DIR_ENV} to a saved checkpoint")
    key = str(Path(model_dir).resolve())
    if key not in _LOADED:
        _LOADED[key] = load_model(key)
    return _LOADED[key].predict_spam_probability(texts)


# ---------------------------------------------------------------------------
# Smoke test (SYNTHETIC / MOCK data only)
# ---------------------------------------------------------------------------

SYNTHETIC_EMAILS = [
    ("SYNTHETIC-001", "Subject: Claim your prize now\nBody: You won a cash reward. "
                      "Send a processing fee to release the funds today.", 1),
    ("SYNTHETIC-002", "Subject: Study group moved\nBody: We will meet in the library "
                      "at 4pm instead of the lab.", 0),
    ("SYNTHETIC-003", "Subject: Cheap meds online\nBody: No prescription needed, "
                      "limited offer, click the link to order.", 1),
    ("SYNTHETIC-004", "Subject: Notes from Monday\nBody: Attached are the lecture notes "
                      "and the reading list for next week.", 0),
    ("SYNTHETIC-005", "Subject: Your account is suspended\nBody: Verify your password "
                      "within 24 hours or lose access.", 1),
    ("SYNTHETIC-006", "Subject: Dinner on Friday?\nBody: Are you free for dinner with "
                      "the team this Friday evening?", 0),
    ("SYNTHETIC-007", "Subject: Work from home income\nBody: Earn thousands per week "
                      "with no experience required.", 1),
    ("SYNTHETIC-008", "Subject: Draft report review\nBody: Could you review section two "
                      "of the draft before our meeting?", 0),
]


def run_smoke_test(config: dict[str, Any]) -> None:
    """End-to-end checks on SYNTHETIC / MOCK emails. Raises AssertionError on failure."""
    results: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"SMOKE FAIL: {name} {detail}")
        results.append(name)
        print(f"[smoke] PASS {name} {detail}".rstrip(), flush=True)

    print("[smoke] Using SYNTHETIC / MOCK emails only; no real data or test split.", flush=True)
    seed = int(config["seed"])
    max_length = int(config["max_length"])
    set_seed(seed)
    device = select_device(config.get("device", "auto"))
    workdir = Path(tempfile.mkdtemp(prefix="smartmail_distilbert_smoke_"))
    synthetic = pd.DataFrame(SYNTHETIC_EMAILS, columns=REQUIRED_COLUMNS)

    parsed = resolve_config(build_arg_parser().parse_args([
        "--config", config["config_path"], "--train", "a.csv", "--val", "b.csv",
        "--output", "out", "--seed", "7", "--max-length", "128", "--epochs", "3",
        "--batch-size", "4",
    ]))
    check("cli_overrides", (parsed["train"], parsed["val"], parsed["output"], parsed["seed"],
                            parsed["max_length"], parsed["epochs"], parsed["batch_size"])
          == ("a.csv", "b.csv", "out", 7, 128, 3, 4))
    defaults = resolve_config(build_arg_parser().parse_args(["--config", config["config_path"]]))
    check("config_defaults", (defaults["learning_rate"], defaults["epochs"], defaults["batch_size"],
                              defaults["max_length"], defaults["seed"])
          == (2e-5, 2, 8, 256, 42),
          f"lr={defaults['learning_rate']} epochs={defaults['epochs']} "
          f"batch={defaults['batch_size']} max_len={defaults['max_length']} seed={defaults['seed']}")

    synthetic.to_csv(workdir / "test.csv", index=False)
    try:
        load_split(workdir / "test.csv")
        refused = False
    except ValueError:
        refused = True
    check("refuses_test_split", refused)

    fixture = workdir / "manifest_fixture"
    fixture.mkdir()
    synthetic.iloc[:6].to_csv(fixture / "train.csv", index=False)
    synthetic.iloc[6:].to_csv(fixture / "val.csv", index=False)
    good_hashes = {s: sha256_file(fixture / f"{s}.csv") for s in ("train", "val")}

    def write_manifest(files: dict[str, Any]) -> None:
        write_json(fixture / "manifest.json",
                   {"data_version": "SYNTHETIC-fixture", "files": files})

    def verification_raises(**kwargs: Any) -> bool:
        try:
            dataset_provenance(fixture / "train.csv", fixture / "val.csv", **kwargs)
        except DatasetVerificationError:
            return True
        return False

    check("manifest_missing_fails_closed", verification_raises())
    write_manifest({s: {"sha256": h} for s, h in good_hashes.items()})
    info = dataset_provenance(fixture / "train.csv", fixture / "val.csv")
    check("manifest_match_passes", info["train_matches_manifest"] and info["val_matches_manifest"]
          and info["manifest_verification"] == "enforced")
    write_manifest({"train": {"sha256": good_hashes["train"]}, "val": {"sha256": "0" * 64}})
    check("manifest_hash_mismatch_fails_closed", verification_raises())
    write_manifest({"val": {"sha256": good_hashes["val"]}})
    check("manifest_missing_entry_fails_closed", verification_raises())
    (fixture / "manifest.json").write_text("{not json", encoding="utf-8")
    check("manifest_unreadable_fails_closed", verification_raises())
    write_manifest({"train": {"sha256": good_hashes["train"]}, "val": {"sha256": "0" * 64}})
    skipped = dataset_provenance(fixture / "train.csv", fixture / "val.csv",
                                 require_manifest_match=False)
    check("allow_unverified_records_skip", skipped["manifest_verification"] == "skipped"
          and skipped["val_matches_manifest"] is False and bool(skipped["manifest_problems"]))
    blocked_output = workdir / "blocked_run"
    blocked_config = copy.deepcopy(config)
    blocked_config.update({"train": str(fixture / "train.csv"), "val": str(fixture / "val.csv"),
                           "output": str(blocked_output), "require_manifest_match": True})
    try:
        train(blocked_config)
        blocked = False
    except DatasetVerificationError:
        blocked = True
    check("train_stops_before_output_on_mismatch", blocked and not blocked_output.exists())
    unverified_flag = resolve_config(build_arg_parser().parse_args(
        ["--config", config["config_path"], "--allow-unverified-data"]))
    check("cli_allow_unverified_flag", unverified_flag["require_manifest_match"] is False
          and defaults["require_manifest_match"] is True)

    model, tokenizer = build_model(config["model_name"], config.get("model_revision"))
    model.to(device)
    long_text = "Subject: Long synthetic email\nBody: " + "lorem ipsum dolor " * 400
    texts = synthetic["text"].tolist() + [long_text]
    batch = tokenizer(texts, truncation=True, max_length=max_length, padding=True,
                      return_tensors="pt")
    ids, mask = batch["input_ids"], batch["attention_mask"]
    check("tokenization", ids.shape[0] == len(texts) and ids.shape[1] <= max_length
          and int(ids.max()) < tokenizer.vocab_size and int(ids.min()) >= 0
          and set(mask.unique().tolist()) <= {0, 1}
          and int(mask[-1].sum()) == max_length,
          f"shape={tuple(ids.shape)} long_email_tokens={int(mask[-1].sum())}")

    labels = torch.tensor(synthetic["label"].tolist() + [1])
    model.train()
    outputs = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                    labels=labels.to(device))
    check("forward_pass", outputs.logits.shape == (len(texts), 2)
          and bool(torch.isfinite(outputs.loss)),
          f"logits={tuple(outputs.logits.shape)} loss={outputs.loss.item():.4f}")

    optimizer = build_optimizer(model, float(config["learning_rate"]),
                                float(config["weight_decay"]))
    before = model.classifier.weight.detach().clone()
    outputs.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    after = model.classifier.weight.detach()
    check("optimizer_step", not torch.equal(before, after) and bool(torch.isfinite(after).all()),
          f"max_param_change={float((after - before).abs().max()):.2e}")

    manual_dir = workdir / "manual_checkpoint"
    save_checkpoint(model, tokenizer, manual_dir, {"max_length": max_length,
                                                   "threshold": float(config["threshold"]),
                                                   "label_mapping": ID2LABEL,
                                                   "note": "SYNTHETIC smoke checkpoint"})
    check("save", all((manual_dir / f).exists() for f in
                      ["config.json", "model.safetensors", "tokenizer_config.json",
                       SMARTMAIL_CONFIG_NAME]))

    in_memory = DistilBertSpamClassifier(model, tokenizer, max_length=max_length, device=device)
    reloaded = load_model(manual_dir, device=str(device.type))
    probe = texts[:5]
    p_mem = in_memory.predict_spam_probability(probe)
    p_disk = reloaded.predict_spam_probability(probe)
    max_diff = max(abs(a - b) for a, b in zip(p_mem, p_disk))
    check("reload_matches_saved_model", max_diff < 1e-4, f"max_prob_diff={max_diff:.2e}")
    check("reloaded_label_mapping",
          reloaded.model.config.id2label in ({0: "legitimate", 1: "spam"},
                                             {"0": "legitimate", "1": "spam"}))

    batch_probs = reloaded.predict_spam_probability(texts)
    check("batch_inference_valid_probabilities",
          len(batch_probs) == len(texts)
          and all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in batch_probs),
          f"n={len(batch_probs)} min={min(batch_probs):.4f} max={max(batch_probs):.4f}")
    singles = [reloaded.predict_spam_probability([t])[0] for t in texts[:3]]
    check("batch_matches_single", max(abs(a - b) for a, b in zip(singles, batch_probs[:3])) < 1e-4)
    check("empty_input_list", reloaded.predict_spam_probability([]) == [])
    os.environ[MODEL_DIR_ENV] = str(manual_dir)
    contract = predict_spam_probability(probe)
    check("module_contract_function", len(contract) == len(probe)
          and max(abs(a - b) for a, b in zip(contract, p_disk)) < 1e-4)

    synthetic.iloc[:6].to_csv(workdir / "train_synthetic.csv", index=False)
    synthetic.iloc[6:].to_csv(workdir / "val_synthetic.csv", index=False)
    run_config = copy.deepcopy(config)
    run_config.update({"train": str(workdir / "train_synthetic.csv"),
                       "val": str(workdir / "val_synthetic.csv"),
                       "output": str(workdir / "run"), "epochs": 1, "max_steps": 2,
                       "batch_size": 4, "max_train_samples": None, "max_val_samples": None,
                       "overwrite": False, "log_every": 1,
                       "require_manifest_match": False})
    summary = train(run_config)
    run_dir = Path(summary["output"])
    history = json.loads((run_dir / "history.json").read_text())
    check("train_loop_end_to_end",
          len(history["steps"]) == 2 and len(history["epochs"]) == 1
          and all(math.isfinite(s["train_loss"]) for s in history["steps"])
          and math.isfinite(history["epochs"][0]["val_loss"]),
          f"step_losses={[round(s['train_loss'], 4) for s in history['steps']]}")
    val_pred = pd.read_csv(run_dir / "val_predictions.csv")
    check("val_prediction_contract", list(val_pred.columns) == PREDICTION_COLUMNS
          and len(val_pred) == 2)
    check("train_output_reloads",
          len(load_model(run_dir, device=str(device.type)).predict_spam_probability(probe)) == 5)

    print(f"[smoke] ALL {len(results)} CHECKS PASSED on device={device} "
          f"(SYNTHETIC data; artifacts in {workdir})", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = resolve_config(args)
    if args.smoke_test:
        run_smoke_test(config)
        return 0
    if args.truncation_report:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config["model_name"],
                                                  revision=config.get("model_revision"))
        report = {}
        for split in ("train", "val"):
            df = load_split(config[split])
            report[split] = truncation_stats(tokenizer, df["text"].tolist(),
                                             int(config["max_length"]), df["label"].tolist())
        print(json.dumps(report, indent=2))
        return 0
    summary = train(config)
    print(json.dumps({"output": summary["output"], "model_dir": summary["model_dir"],
                      "best_epoch": summary["best"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
