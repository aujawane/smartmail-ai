"""Smoke tests for src/visualization/plots.py (Madeline). Uses MOCK data only.

Run from the repository root:  python -m unittest tests.test_plots
"""
import unittest

import matplotlib

matplotlib.use("Agg")

from src.visualization import plots  # noqa: E402

MOCK_MANIFEST = {
    "is_mock": True, "dataset": "MOCK", "data_version": "MOCK",
    "files": {k: {"rows": 10, "legitimate": 7, "spam": 3} for k in ("train", "val", "test")},
}
MOCK_HISTORY = {
    "is_mock": True,
    "steps": [{"step": i, "epoch": 1 + (i > 5), "train_loss": 1 / i} for i in range(1, 11)],
    "epochs": [
        {"epoch": e, "step": 5 * e, "train_loss": 0.2 / e, "val_loss": 0.1 * e,
         "val_accuracy": 0.95, "val_spam_precision": 0.94, "val_spam_recall": 0.93,
         "val_spam_f1": 0.935, "val_confusion_matrix": {"tn": 7, "fp": 0, "fn": 1, "tp": 2}}
        for e in (1, 2)
    ],
}


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.metrics = {name: plots.make_mock_metrics(name) for name in ("Naive Bayes", "DistilBERT")}

    def test_mock_metrics_are_marked_and_consistent(self):
        for m in self.metrics.values():
            self.assertTrue(plots.is_mock(m))
            self.assertEqual(sum(plots.confusion_counts(m).values()), m["count"])
            for key in plots.METRIC_LABELS:
                self.assertTrue(0 <= m[key] <= 1)

    def test_confusion_counts_accepts_nested_format(self):
        nested = {"confusion_matrix": {"tn": 1, "fp": 2, "fn": 3, "tp": 4}}
        self.assertEqual(plots.confusion_counts(nested), {"tn": 1, "fp": 2, "fn": 3, "tp": 4})
        with self.assertRaises(KeyError):
            plots.confusion_counts({"accuracy": 0.9})

    def test_every_chart_draws(self):
        figures = [
            plots.plot_dataset_split(MOCK_MANIFEST),
            plots.plot_confusion_matrices(self.metrics),
            plots.plot_metric_comparison(self.metrics),
            plots.plot_training_history(MOCK_HISTORY, "MOCK", selected_epoch=1, smooth=3),
            plots.plot_ablation(plots.make_mock_ablation()),
        ]
        for fig in figures:
            self.assertGreater(len(fig.axes), 0)
            texts = " ".join(t.get_text() for t in fig.texts)
            self.assertIn(plots.MOCK_BANNER, texts)  # mock input must show the banner


if __name__ == "__main__":
    unittest.main()
