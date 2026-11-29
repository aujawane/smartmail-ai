"""Tests for the benchmark harness, using a fake model (no real model needed)."""
import time

import pytest

from src.evaluation.benchmark import run_benchmark


class FakeModel:
    """Records every batch it receives; optionally sleeps to simulate work."""

    def __init__(self, delay_per_email=0.0):
        self.calls = []
        self.delay = delay_per_email

    def predict_spam_probability(self, texts):
        self.calls.append(len(texts))
        time.sleep(self.delay * len(texts))
        return [0.5] * len(texts)


TEXTS = [f"email {i}" for i in range(10)]


def test_batches_and_call_count():
    model = FakeModel()
    result = run_benchmark(model.predict_spam_probability, TEXTS,
                           batch_size=4, warmup=2, repeats=3)
    # 10 emails in batches of 4 -> sizes 4, 4, 2; run 2 warmup + 3 timed passes
    assert model.calls == [4, 4, 2] * 5
    assert result["n_batches"] == 3
    assert len(result["pass_seconds"]) == 3


def test_statistics_are_consistent():
    model = FakeModel(delay_per_email=0.001)
    r = run_benchmark(model.predict_spam_probability, TEXTS, batch_size=5,
                      warmup=0, repeats=3)
    assert r["min_pass_seconds"] <= r["median_pass_seconds"] <= r["max_pass_seconds"]
    assert r["median_pass_seconds"] >= 0.01  # 10 emails x 1 ms each
    assert r["median_ms_per_email"] == pytest.approx(r["median_pass_seconds"] / 10 * 1000)


def test_wrong_number_of_outputs_is_caught():
    with pytest.raises(ValueError, match="probabilities"):
        run_benchmark(lambda batch: [0.5], TEXTS, batch_size=4, warmup=0, repeats=1)


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        run_benchmark(lambda batch: [], [], batch_size=4)
