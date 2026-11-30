"""Checks for notebooks/final_demo.ipynb using synthetic fixtures only.

The notebook's helper functions are extracted from its cells and executed in
isolation, so no setup, download, install or model loading happens here.
"""
import ast
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from src.visualization import plots

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "final_demo.ipynb"
NB_SHA256 = "fbcf11d0251e05d6d08240dbe7005fde69fa2887928726798c75f06cea20a567"


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells():
    return ["".join(c["source"]) for c in load_notebook()["cells"] if c["cell_type"] == "code"]


def cell_with(title):
    matches = [s for s in code_cells() if s.startswith(f"#@title {title}")]
    assert len(matches) == 1, title
    return matches[0]


def assigned_constants(source):
    """Literal values assigned at the top level of a cell (non-literals are skipped)."""
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return values


def notebook_definitions(title, extra=None):
    """Execute only the function/class definitions and literal constants of one cell."""
    tree = ast.parse(cell_with(title))
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = {"Path": Path, "hashlib": hashlib, "json": json, "os": os, "shutil": shutil,
                 "sys": sys, "plots": plots, **(extra or {})}
    namespace.update(assigned_constants(cell_with(title)))
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


SETUP = "Setup"
RESULTS = "Load results files"


# ---------------------------------------------------------------------------
# Structure and configuration
# ---------------------------------------------------------------------------

def test_notebook_is_valid_and_has_no_saved_outputs():
    nb = load_notebook()
    assert nb["nbformat"] == 4
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            ast.parse("".join(cell["source"]))


def test_no_feature_branch_or_mock_dependencies():
    text = NOTEBOOK.read_text(encoding="utf-8")
    for stale in ("feat/", "FROM_BRANCHES", "make_mock", "Sristi", "no public download link"):
        assert stale not in text, stale


def test_setup_configuration():
    settings = assigned_constants(cell_with(SETUP))
    assert settings["REPO_BRANCH"] == "main"
    assert settings["DISTILBERT_DRIVE_ID"] == "1c1cQft9W5s-ksI4zNVEv4OMkTL0uu6by"
    assert settings["DISTILBERT_ZIP_SHA256"] == (
        "f0077f555a129d2c1f86c167d1f01af3d6be2c14e44c28074c34d1b7187020b8")
    assert settings["NAIVE_BAYES_SHA256"] == NB_SHA256
    assert settings["NAIVE_BAYES_DRIVE_ID"] == "13XP6y6Ss-Ekn7LS3rNkimSXNQjUuJS-y"
    assert settings["REQUIRE_BOTH_MODELS"] is True
    source = cell_with(SETUP)
    assert 'Path("models/distilbert/base_seed42")' in source
    assert '"models/naive_bayes.joblib"' in source


def test_official_result_paths_match_the_runbook():
    settings = assigned_constants(cell_with(RESULTS))
    assert settings["METRICS_FILES"] == {
        "Naive Bayes": ("naive_bayes", "reports/metrics/naive_bayes.json"),
        "DistilBERT": ("distilbert", "reports/metrics/distilbert.json")}
    assert settings["PAIRED_FILE"] == "reports/metrics/paired_comparison.json"
    assert settings["BENCHMARK_FILES"] == {
        "Naive Bayes": ("naive_bayes", "reports/benchmarks/naive_bayes_cpu.json"),
        "DistilBERT": ("distilbert", "reports/benchmarks/distilbert_cpu.json")}
    runbook = (REPO_ROOT / "docs" / "evaluation_runbook.md").read_text(encoding="utf-8")
    for path in ("reports/metrics/${m}.json", "reports/metrics/paired_comparison.json",
                 "reports/benchmarks/naive_bayes_cpu.json", "reports/benchmarks/distilbert_cpu.json"):
        assert path in runbook
    assert 'Path("reports/figures")' in "".join(code_cells())


def test_artifact_pins_are_read_from_requirements():
    ns = notebook_definitions(SETUP)
    pins = ns["read_pins"](REPO_ROOT / "requirements.txt")
    assert pins["transformers"] == "5.24.1"
    assert pins["scikit-learn"] == "1.8.0"
    for name in assigned_constants(cell_with(SETUP))["PINNED_FOR_ARTIFACTS"]:
        assert name.lower().replace("_", "-") in pins


def test_packages_to_install_only_lists_mismatches():
    ns = notebook_definitions(SETUP)
    installed = pytest.__version__
    assert ns["packages_to_install"]({"pytest": installed}, ["pytest"]) == []
    assert ns["packages_to_install"]({"pytest": "0.0.1"}, ["pytest"]) == ["pytest==0.0.1"]
    assert ns["packages_to_install"]({"no-such-package-x": "1.0"}, ["no-such-package-x"]) == [
        "no-such-package-x==1.0"]


# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_missing_naive_bayes_model_raises_actionable_error(tmp_path):
    ns = notebook_definitions(SETUP)
    with pytest.raises(ns["MissingArtifactError"], match="NAIVE_BAYES_DRIVE_ID"):
        ns["find_naive_bayes"](tmp_path / "models" / "naive_bayes.joblib", NB_SHA256)


def test_naive_bayes_checksum_is_checked_before_use(tmp_path):
    ns = notebook_definitions(SETUP)
    model = tmp_path / "naive_bayes.joblib"
    model.write_bytes(b"synthetic bytes")
    with pytest.raises(ns["MissingArtifactError"], match="verified model"):
        ns["find_naive_bayes"](model, NB_SHA256)
    assert ns["find_naive_bayes"](model, sha(b"synthetic bytes")) == model


def test_uploaded_naive_bayes_model_is_moved_into_place(tmp_path):
    ns = notebook_definitions(SETUP)
    upload = tmp_path / "upload.joblib"
    upload.write_bytes(b"uploaded")
    target = tmp_path / "models" / "naive_bayes.joblib"
    assert ns["find_naive_bayes"](target, sha(b"uploaded"), upload) == target
    assert target.read_bytes() == b"uploaded"


def test_distilbert_checkpoint_verification(tmp_path):
    ns = notebook_definitions(SETUP)
    error = ns["MissingArtifactError"]
    with pytest.raises(error, match="SHA256SUMS"):
        ns["verify_checkpoint"](tmp_path)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "weights.bin").write_bytes(b"weights")
    (tmp_path / "SHA256SUMS").write_text(f"{sha(b'weights')}  model/weights.bin\n")
    ns["verify_checkpoint"](tmp_path)
    (tmp_path / "model" / "weights.bin").write_bytes(b"changed")
    with pytest.raises(error, match="corrupted"):
        ns["verify_checkpoint"](tmp_path)


# ---------------------------------------------------------------------------
# Official results: real versus mock gating, paired comparison, benchmarks
# ---------------------------------------------------------------------------

MANIFEST = {"data_version": "synthetic-v1",
            "files": {"test": {"rows": 10, "spam": 4, "legitimate": 6, "sha256": "f" * 64}}}


def real_metrics(model, tn=5, fp=1, fn=1, tp=3):
    n = tn + fp + fn + tp
    return {"is_mock": False, "model": model, "split": "test", "data_version": "synthetic-v1",
            "count": n, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tn + tp) / n, "spam_precision": tp / (tp + fp),
            "spam_recall": tp / (tp + fn), "spam_f1": 2 * tp / (2 * tp + fp + fn),
            "macro_f1": 0.8, "false_positive_rate": fp / (fp + tn),
            "run": {"split_sha256_manifest": "f" * 64,
                    "checks": {"schema": True, "manifest_counts": True,
                               "exact_ids_and_labels": True}}}


def paired(**overrides):
    data = {"models": ["naive_bayes", "distilbert"], "n_emails": 10, "both_correct": 7,
            "both_wrong": 1, "only_naive_bayes_correct": 1, "only_distilbert_correct": 1}
    data.update(overrides)
    return data


def benchmark(model, **overrides):
    data = {"model": model, "n_emails": 10, "batch_size": 16, "median_ms_per_email": 1.5,
            "median_emails_per_second": 600.0, "hardware": {"device": "cpu"}}
    data.update(overrides)
    return data


def write(root, rel_path, data):
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_all(root, nb_metrics=None, db_metrics=None):
    write(root, "reports/metrics/naive_bayes.json", nb_metrics or real_metrics("naive_bayes"))
    write(root, "reports/metrics/distilbert.json", db_metrics or real_metrics("distilbert", tn=6, fp=0, fn=2, tp=2))
    write(root, "reports/metrics/paired_comparison.json", paired())
    write(root, "reports/benchmarks/naive_bayes_cpu.json", benchmark("naive_bayes"))
    write(root, "reports/benchmarks/distilbert_cpu.json", benchmark("distilbert", median_ms_per_email=20.0))


def test_valid_official_results_are_loaded(tmp_path):
    ns = notebook_definitions(RESULTS)
    write_all(tmp_path)
    metrics, paired_result, benchmarks, status, problems = ns["load_official_results"](MANIFEST, tmp_path)
    assert set(metrics) == {"Naive Bayes", "DistilBERT"}
    assert paired_result["n_emails"] == 10
    assert set(benchmarks) == {"Naive Bayes", "DistilBERT"}
    assert problems == {}
    assert set(status.values()) == {"REAL"}


def test_missing_results_report_pending_and_show_nothing(tmp_path):
    ns = notebook_definitions(RESULTS)
    metrics, paired_result, benchmarks, status, problems = ns["load_official_results"](MANIFEST, tmp_path)
    assert metrics == {} and paired_result is None and benchmarks == {}
    assert all(s.startswith("pending") for s in status.values())


def test_one_missing_metrics_file_blocks_the_comparison(tmp_path):
    ns = notebook_definitions(RESULTS)
    write(tmp_path, "reports/metrics/naive_bayes.json", real_metrics("naive_bayes"))
    metrics, *_ = ns["load_official_results"](MANIFEST, tmp_path)
    assert metrics == {}


@pytest.mark.parametrize("change, reason", [
    ({"is_mock": True}, "is_mock"),
    ({"is_mock": None}, "is_mock"),
    ({"split": "val"}, "split"),
    ({"split": "test (MOCK)"}, "split"),
    ({"data_version": "MOCK"}, "data_version"),
    ({"model": "distilbert"}, "model"),
    ({"tp": 4}, "emails counted"),
    ({"accuracy": 0.99}, "accuracy"),
    ({"run": {"split_sha256_manifest": "0" * 64,
              "checks": {"schema": True, "manifest_counts": True, "exact_ids_and_labels": True}}},
     "SHA256"),
    ({"run": {"split_sha256_manifest": "f" * 64,
              "checks": {"schema": True, "manifest_counts": True, "exact_ids_and_labels": False}}},
     "exact_ids_and_labels"),
])
def test_non_final_metrics_are_rejected(tmp_path, change, reason):
    ns = notebook_definitions(RESULTS)
    bad = {**real_metrics("naive_bayes"), **change}
    assert any(reason in p for p in ns["metrics_problems"](bad, "naive_bayes", MANIFEST))
    write_all(tmp_path, nb_metrics=bad)
    metrics, _, _, status, problems = ns["load_official_results"](MANIFEST, tmp_path)
    assert metrics == {}
    assert status["Test metrics: Naive Bayes"].startswith("REJECTED")
    assert "Test metrics: Naive Bayes" in problems


def test_plots_mock_metrics_never_pass_the_gate():
    ns = notebook_definitions(RESULTS)
    mock = plots.make_mock_metrics("Naive Bayes", n_legit=6, n_spam=4)
    assert ns["metrics_problems"](mock, "naive_bayes", MANIFEST)


def test_inconsistent_paired_comparison_is_rejected(tmp_path):
    ns = notebook_definitions(RESULTS)
    write_all(tmp_path)
    write(tmp_path, "reports/metrics/paired_comparison.json", paired(both_correct=6, both_wrong=2))
    _, paired_result, _, _, problems = ns["load_official_results"](MANIFEST, tmp_path)
    assert paired_result is None
    assert any("differs from its metrics file" in p for p in problems["Paired comparison"])
    assert ns["paired_problems"](paired(n_emails=9), {}, MANIFEST)


def test_benchmarks_must_be_cpu_and_comparable(tmp_path):
    ns = notebook_definitions(RESULTS)
    assert ns["benchmark_problems"](benchmark("distilbert", hardware={"device": "cuda"}), "distilbert")
    write_all(tmp_path)
    write(tmp_path, "reports/benchmarks/distilbert_cpu.json", benchmark("distilbert", batch_size=8))
    _, _, benchmarks, _, problems = ns["load_official_results"](MANIFEST, tmp_path)
    assert benchmarks == {}
    assert "CPU benchmarks" in problems


def test_committed_official_results_pass_the_gate():
    ns = notebook_definitions(RESULTS)
    manifest = plots.load_json(REPO_ROOT / "data" / "processed" / "manifest.json")
    metrics, paired_result, benchmarks, status, problems = ns["load_official_results"](manifest, REPO_ROOT)
    assert problems == {}
    assert set(status.values()) == {"REAL"}
    assert plots.confusion_counts(metrics["Naive Bayes"]) == {"tn": 408, "fp": 3, "fn": 7, "tp": 174}
    assert plots.confusion_counts(metrics["DistilBERT"]) == {"tn": 405, "fp": 6, "fn": 1, "tp": 180}
    assert paired_result["n_emails"] == 592
    assert round(benchmarks["DistilBERT"]["median_ms_per_email"]
                 / benchmarks["Naive Bayes"]["median_ms_per_email"], -1) == 340


# ---------------------------------------------------------------------------
# Interpretation and disclosures
# ---------------------------------------------------------------------------

INTERPRETATION = "What the comparison shows"


@pytest.mark.parametrize("only_a, only_b, expected", [
    (7, 10, 0.6291),
    (10, 7, 0.6291),
    (0, 0, 1.0),
    (5, 5, 1.0),
    (0, 6, 0.0312),
])
def test_exact_mcnemar_p_value(only_a, only_b, expected):
    ns = notebook_definitions(INTERPRETATION, extra={"math": __import__("math")})
    assert ns["mcnemar_exact_p"](only_a, only_b) == pytest.approx(expected, abs=1e-4)


def test_scientific_disclosures_are_shown():
    nb = load_notebook()
    markdown = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for required in ("Evaluation exception", "spam share of short emails", "saw test labels",
                     "did not run, supervise or review", "docs/final_model_freeze.md",
                     "Preliminary baseline results"):
        assert required in markdown, required
    interpretation = cell_with(INTERPRETATION)
    for required in ("catches more spam", "flags more legitimate emails", "not statistically significant",
                     "not a significance test of the F1 difference"):
        assert required in interpretation, required
    assert "times slower" in cell_with("Speed")
    limitations = cell_with("Other limitations")
    assert "Timings are only comparable when measured on the same device." in limitations
    assert "same Mac, batch size and test emails" in limitations
