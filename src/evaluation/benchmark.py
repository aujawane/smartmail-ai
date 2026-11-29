"""Hardware-matched inference-speed benchmark for SmartMail AI (owner: Luis).

Method (MASTER_PLAN 4.3 and Luis step 3):
  * Same machine, same device, same emails, same batch size for both models.
  * Warmup passes first (not timed): first calls pay one-time costs such as
    loading kernels or filling caches.
  * Then several timed passes over the same emails; report the MEDIAN, which
    is less affected by a single slow run than the mean.
  * The device is written into the output so CPU and GPU timings are never
    compared without a label.

Timings measure predict_spam_probability only (tokenizing/vectorizing plus the
model), not loading the model from disk.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = "1.0"


def run_benchmark(predict_fn, texts: list[str], batch_size: int = 16,
                  warmup: int = 2, repeats: int = 5) -> dict:
    """Time predict_fn over all texts, batch by batch.

    predict_fn takes a list of strings and returns one probability per string.
    Returns timing statistics for one full pass over the texts.
    """
    if not texts:
        raise ValueError("need at least one email to benchmark")
    if batch_size < 1 or repeats < 1 or warmup < 0:
        raise ValueError("batch_size and repeats must be >= 1, warmup >= 0")

    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]

    def one_pass() -> float:
        start = time.perf_counter()
        for batch in batches:
            probs = predict_fn(batch)
            if len(probs) != len(batch):
                raise ValueError(f"model returned {len(probs)} probabilities "
                                 f"for {len(batch)} emails")
        return time.perf_counter() - start

    for _ in range(warmup):
        one_pass()
    pass_seconds = [one_pass() for _ in range(repeats)]

    median = statistics.median(pass_seconds)
    n = len(texts)
    return {
        "n_emails": n,
        "batch_size": batch_size,
        "n_batches": len(batches),
        "warmup_passes": warmup,
        "timed_passes": repeats,
        "pass_seconds": pass_seconds,
        "median_pass_seconds": median,
        "min_pass_seconds": min(pass_seconds),
        "max_pass_seconds": max(pass_seconds),
        "median_ms_per_email": median / n * 1000,
        "median_emails_per_second": n / median if median > 0 else None,
    }


def cpu_name() -> str:
    """Best-effort CPU model name, so readers know what machine was used."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_predictor(model: str, model_path: str, device: str, batch_size: int):
    """Return (predict_fn, device_info) for one of the two project models."""
    if model == "naive_bayes":
        if device != "cpu":
            raise ValueError("Naive Bayes (scikit-learn) only runs on CPU")
        from src.models.naive_bayes import load_model
        clf = load_model(model_path)
        return clf.predict_spam_probability, {"device": "cpu"}

    if model == "distilbert":
        import torch
        from src.models.distilbert_train import load_model
        clf = load_model(model_path, device=device)
        clf.batch_size = batch_size  # internal batching must match ours
        info = {"device": clf.device.type, "torch": torch.__version__,
                "torch_threads": torch.get_num_threads()}
        if clf.device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
        return clf.predict_spam_probability, info

    raise ValueError(f"unknown model '{model}'")


def load_texts(path: str, n_emails: int | None) -> list[str]:
    """Read the 'text' column from a split CSV; first n rows, so every run uses the same emails."""
    df = pd.read_csv(path, dtype={"email_id": str})
    if "text" not in df.columns:
        raise ValueError(f"{path} has no 'text' column")
    texts = df["text"].astype(str).tolist()
    return texts[:n_emails] if n_emails else texts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark model inference speed.")
    parser.add_argument("--model", required=True, choices=["naive_bayes", "distilbert"])
    parser.add_argument("--model-path", required=True,
                        help="models/naive_bayes.joblib or models/distilbert/base_seed42")
    parser.add_argument("--texts", required=True, help="CSV with a 'text' column")
    parser.add_argument("--n-emails", type=int, default=None, help="use the first N emails")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                        help="default cpu, so both models run on the same hardware")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    texts = load_texts(args.texts, args.n_emails)
    predict_fn, device_info = load_predictor(args.model, args.model_path,
                                             args.device, args.batch_size)
    timing = run_benchmark(predict_fn, texts, args.batch_size, args.warmup, args.repeats)

    report = {
        "schema_version": SCHEMA_VERSION,
        "model": args.model,
        "model_path": args.model_path,
        "texts_file": args.texts,
        **timing,
        "hardware": {
            **device_info,
            "cpu": cpu_name(),
            "cpu_count": os.cpu_count(),
            "os": platform.platform(),
            "python": platform.python_version(),
        },
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Only compare runs with the same hardware.device, n_emails and batch_size.",
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}: {args.model} on {report['hardware']['device']}, "
          f"{timing['n_emails']} emails, batch {args.batch_size}: "
          f"median {timing['median_ms_per_email']:.3f} ms/email "
          f"({timing['median_emails_per_second']:.1f} emails/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
