# SmartMail AI

A controlled experiment comparing a fine-tuned **DistilBERT** classifier with a **Naive Bayes** baseline for email spam detection, built for an Introduction to Artificial Intelligence course project.

**Research question:** on the same held-out email test set, does fine-tuned DistilBERT improve spam detection over a traditional Naive Bayes classifier, and is the improvement worth the added computational cost?

The deliverables are reproducible Python code, measured results, and one Google Colab demo notebook. There is no frontend, backend, live mailbox access, or deployment. The full plan, contracts and ownership rules are in [`MASTER_PLAN.md`](MASTER_PLAN.md); [`SmartMail_AGENTS.md`](SmartMail_AGENTS.md) summarizes the rules for coding agents.

## Project status

| Component | Status |
|---|---|
| Frozen dataset split and manifest | Manifest and preparation scripts on `main` ([PR #6](https://github.com/aujawane/smartmail-ai/pull/6)); dataset archive not yet in shared storage |
| Naive Bayes baseline | Code and validation experiments on `main`; serialized model shared on [Google Drive](https://drive.google.com/file/d/13XP6y6Ss-Ekn7LS3rNkimSXNQjUuJS-y/view) |
| DistilBERT checkpoint | Trained, verified and shared ([handoff](docs/distilbert_handoff.md)) |
| DistilBERT ablation and explanations | On `main` ([analysis](docs/distilbert_analysis.md)); five explained examples, two synthetic and three real validation errors ([supplement](docs/distilbert_explained_examples.md)) |
| Shared evaluation and benchmark code | On `main` ([runbook](docs/evaluation_runbook.md)) |
| Plots and demo notebook | On `main` ([PR #5](https://github.com/aujawane/smartmail-ai/pull/5)). Colab smoke test by Aditya passed on 29 November 2026 (see [Colab trial](#colab-trial-29-november-2026)); the complete final run with official results and Madeline's confirmation are pending |
| Model configuration freeze | Recorded by Aditya (integration owner) on 29 November 2026 in [`docs/final_model_freeze.md`](docs/final_model_freeze.md). Luis confirmed the evaluation contract and test-set integrity ([PR #9 comment](https://github.com/aujawane/smartmail-ai/pull/9#issuecomment-7266134412)). Confirmations from Dion, Srishti and Eduardo were not verified when the evaluation ran. |
| Final held-out test evaluation | **Run once** on 29 November 2026 under the integration owner [exception](docs/final_model_freeze.md#10-integration-owner-evaluation-exception), on Aditya's Mac, with every runbook safeguard passing. Results are in `reports/metrics/`, `reports/benchmarks/` and `reports/predictions/official/`. The run record and required disclosures, including Luis's 28 November inspection of test labels, are in Section 10 of the freeze record. |

## Team and contributions

| Member | Responsibility | Main files |
|---|---|---|
| **Eduardo Valdovinos** | Dataset ingestion, cleaning, deduplication, splitting, manifest | `src/data/`, `data/processed/manifest.json`, [`data/HANDOFF.md`](data/HANDOFF.md) |
| **Dion** | Naive Bayes baseline, vectorizer experiments, model serialization | `src/models/naive_bayes.py`, `src/experiments/baseline_experiments.py`, [`BASELINE_README.md`](BASELINE_README.md) |
| **Aditya** | DistilBERT fine-tuning pipeline and checkpoint | `src/models/distilbert_train.py`, `configs/distilbert_base.json`, [`docs/distilbert_handoff.md`](docs/distilbert_handoff.md) |
| **Srishti** | DistilBERT ablation, perturbation analysis, error cases | `src/experiments/distilbert_ablation.py`, `src/analysis/explainability.py`, [`docs/distilbert_analysis.md`](docs/distilbert_analysis.md) |
| **Luis Meza** | Shared evaluation, test-set integrity, runtime benchmark | `src/evaluation/`, `tests/`, [`docs/evaluation_runbook.md`](docs/evaluation_runbook.md) |
| **Madeline Cohen** | Figures and the final demo notebook | `src/visualization/plots.py`, `notebooks/final_demo.ipynb` |

## Architecture

```text
SpamAssassin archives
        │  src/data/ (Eduardo)            clean, deduplicate, group near-duplicates, split
        ▼
data/processed/{train,val,test}.csv  +  manifest.json (SHA256 per split)
        │
        ├── src/models/naive_bayes.py            (Dion)   ──┐
        └── src/models/distilbert_train.py       (Aditya) ──┤  predict_spam_probability(texts) -> list[float]
                                                            ▼
              reports/predictions/official/<model>_test.csv   email_id,label,spam_probability,predicted_label
                                                            │
              src/evaluation/{predict,metrics,compare,benchmark}.py (Luis)
                                                            ▼
              reports/metrics/*.json, reports/benchmarks/*.json
                                                            │
              src/visualization/plots.py, notebooks/final_demo.ipynb (Madeline)
```

Both models implement the same interface, `predict_spam_probability(texts: list[str]) -> list[float]`, return the spam probability (label 1), and use a 0.5 decision threshold. Both are scored by the same evaluation code on the same test IDs.

## Dataset

- **Source:** [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/) (2002–2005), offered for spam-filter testing; message copyrights remain with the original senders.
- **Schema:** `email_id` (string), `text` (`Subject: <subject>\nBody: <body>`), `label` (`1` = spam, `0` = legitimate).
- **Version:** `data_version` `44e3694753a6`, seed 42. Exact duplicates are removed and near-duplicates (TF-IDF cosine ≥ 0.95) are grouped before a `StratifiedGroupKFold` split, so related emails stay in one split.

| Split | Rows | Legitimate / spam |
|---|---|---|
| train | 4,731 | 3,286 / 1,445 |
| val | 592 | 411 / 181 |
| test | 592 | 411 / 181 |

SHA256 hashes for every split are in [`data/processed/manifest.json`](data/processed/manifest.json). The CSVs are **not** committed to Git; obtain them from Eduardo's shared dataset archive and place them in `data/processed/`. Training and evaluation scripts refuse to run on files whose hashes do not match the manifest. The test split is reserved for the single final evaluation and is never used for training, tuning or model selection.

## Models

### Naive Bayes baseline (Dion)

scikit-learn `CountVectorizer` or `TfidfVectorizer` feeding `MultinomialNB`. Eight settings (vectorizer × n-gram range × alpha) were fitted on train and compared on validation; the selected setting is a unigram `CountVectorizer` with `alpha=1.0`. See [`BASELINE_README.md`](BASELINE_README.md) and [`reports/baseline_experiments.csv`](reports/baseline_experiments.csv).

### DistilBERT (Aditya)

`distilbert/distilbert-base-uncased` (pinned revision), max length 256, learning rate 2e-5, batch size 8, 2 epochs, AdamW with weight decay 0.01, 10% warmup then linear decay, seed 42. The epoch with the highest validation spam F1 is kept; epoch 1 was selected. Download, checksums and loading instructions are in [`docs/distilbert_handoff.md`](docs/distilbert_handoff.md).

### Official held-out test results

These are the **official test-set** results: 592 emails (411 legitimate, 181 spam), threshold 0.5. They come from the single evaluation run on 29 November 2026 ([run record](docs/final_model_freeze.md#official-evaluation-run-record)). Both models were scored on the same test IDs by the same code.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 | False positive rate | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|
| Naive Bayes | 0.9831 | 0.9831 (174/177) | 0.9613 (174/181) | 0.9721 | 0.9800 | 0.0073 (3/411) | 408 / 3 / 7 / 174 |
| DistilBERT | 0.9882 | 0.9677 (180/186) | 0.9945 (180/181) | 0.9809 | 0.9862 | 0.0146 (6/411) | 405 / 6 / 1 / 180 |

Sources: [`reports/metrics/naive_bayes.json`](reports/metrics/naive_bayes.json), [`reports/metrics/distilbert.json`](reports/metrics/distilbert.json) and [`reports/metrics/paired_comparison.json`](reports/metrics/paired_comparison.json).

- **Paired comparison:** both models were correct on 575 emails and both wrong on none. Only Naive Bayes was correct on 7 (6 legitimate emails that DistilBERT flagged and 1 spam it missed). Only DistilBERT was correct on 10 (7 spam that Naive Bayes missed and 3 legitimate emails it flagged). The 17 disagreements are listed in [`reports/analysis/model_disagreements.csv`](reports/analysis/model_disagreements.csv).
- **Not statistically significant:** DistilBERT's higher accuracy (3 more correct emails out of 592) is **not** statistically significant. An exact two-sided McNemar test on the 17 disagreements (10 versus 7) gives p = 0.63. The results do not show that DistilBERT is better at this sample size.
- **Error trade-off:** DistilBERT misses fewer spam emails (1 versus 7) but flags twice as many legitimate emails as spam (6 versus 3).
- **CPU cost:** on the same Mac CPU (Apple M1 MacBook Air, batch size 16, 2 warm-up and 5 timed passes over the 592 test emails), the median time per email was 0.121 ms for Naive Bayes (about 8,247 emails per second) and 40.96 ms for DistilBERT (about 24 per second). DistilBERT is about 340 times slower on CPU ([`reports/benchmarks/`](reports/benchmarks/)).
- **Disclosures:**
  - The evaluation ran under the integration owner exception. When it ran, only Luis's confirmation had been received; Dion's, Srishti's and Eduardo's were not verified.
  - On 28 November, before the evaluation, Luis inspected `test.csv`, including the spam share of short emails. He ran no model and produced no predictions or metrics.
  - Dion's preliminary Naive Bayes test outputs existed before the freeze. The official Naive Bayes predictions are identical to them.

  See [Section 10 of the freeze record](docs/final_model_freeze.md#10-integration-owner-evaluation-exception).

### Validation results used for model selection

These are **validation** numbers (592 emails, threshold 0.5). They were used to choose each model's configuration, so they are optimistic and are **not** the final comparison; the official test results are above.

| Model (selected configuration) | Accuracy | Spam precision | Spam recall | Spam F1 | False positive rate | TN / FP / FN / TP | Source |
|---|---|---|---|---|---|---|---|
| Naive Bayes (count, unigram, alpha 1.0) | 0.9747 | 0.9940 | 0.9227 | 0.9570 | 0.0024 | 410 / 1 / 14 / 167 | `reports/baseline_experiments.csv` |
| DistilBERT (epoch 1) | 0.9814 | 0.9620 | 0.9779 | 0.9699 | 0.0170 | 404 / 7 / 4 / 177 | `history.json` in the checkpoint |

`reports/metrics/naive_bayes_preliminary.json` and `reports/predictions/naive_bayes_test.csv` are Dion's owner-side preliminary test outputs, produced before the freeze. They are kept unchanged and are not the shared evaluation. `reports/metrics/example_metrics_MOCK.json` is a schema example containing invented values; never cite it.

## Setup

The project uses two separate environments because their `scikit-learn` versions are incompatible. Never install both files into one environment. Both were tested with Python 3.12.13 on macOS (Apple silicon).

| Environment | File | Used for | Key pins |
|---|---|---|---|
| Model and evaluation | [`requirements.txt`](requirements.txt) | Naive Bayes, DistilBERT, evaluation, analysis, plots, tests in `tests/` | `scikit-learn` 1.8.0, `torch` 2.15.0, `transformers` 5.24.1 |
| Data preparation | [`requirements-data.txt`](requirements-data.txt) | Eduardo's `src/data/` scripts and their tests | `pandas` 3.1.1, `scikit-learn` 1.9.1 (the versions recorded in the manifest) |

```bash
# Model and evaluation environment (most users only need this one)
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Data preparation environment (only to re-run or test src/data/), kept outside the repository
python3.12 -m venv ~/.venvs/smartmail-data
~/.venvs/smartmail-data/bin/pip install -r requirements-data.txt
```

`scikit-learn` and `joblib` in `requirements.txt` are pinned to the versions that serialized the Naive Bayes model; do not upgrade them without retraining and re-recording that artifact. Using the frozen CSVs does not require the data environment; the splits must not be regenerated. [`requirements-baseline.txt`](requirements-baseline.txt) is Dion's original Python 3.13 baseline-only environment.

### Artifacts (not in Git)

| Artifact | Location after setup | Source |
|---|---|---|
| `train.csv`, `val.csv`, `test.csv` | `data/processed/` | Eduardo's shared dataset archive (check hashes against the manifest) |
| DistilBERT checkpoint | `models/distilbert/base_seed42/` | Google Drive link and SHA256 in [`docs/distilbert_handoff.md`](docs/distilbert_handoff.md) |
| Naive Bayes model | `models/naive_bayes.joblib` | Dion, [Google Drive](https://drive.google.com/file/d/13XP6y6Ss-Ekn7LS3rNkimSXNQjUuJS-y/view); SHA256 `fbcf11d0251e05d6d08240dbe7005fde69fa2887928726798c75f06cea20a567` |

Load only trusted `joblib` files: they are pickles and can execute code when loaded.

## Usage

Run every command from the repository root with the environment active.

```bash
# Naive Bayes: validation experiments and model export (Dion). After selecting on
# validation it also reads test.csv to export preliminary test predictions; the shared
# evaluation writes official predictions to reports/predictions/official/ and stops if they differ.
python -m src.experiments.baseline_experiments --data-dir data/processed

# DistilBERT: synthetic smoke test (no dataset needed), then full training (Aditya)
python -m src.models.distilbert_train --smoke-test
python -m src.models.distilbert_train --train data/processed/train.csv --val data/processed/val.csv \
    --output models/distilbert/base_seed42 --seed 42 --max-length 256 --epochs 2 --batch-size 8

# DistilBERT analysis on validation data (Srishti; supplement added during integration)
python -m src.experiments.distilbert_ablation
python -m src.analysis.explainability
python -m src.analysis.validation_error_supplement
python -m src.analysis.explained_examples
```

Loading either model for prediction:

```python
from src.models.distilbert_train import load_model as load_distilbert
from src.models.naive_bayes import load_model as load_naive_bayes

texts = ["Subject: Project meeting\nBody: Can we meet tomorrow at 3 pm?"]
print(load_distilbert("models/distilbert/base_seed42").predict_spam_probability(texts))
print(load_naive_bayes("models/naive_bayes.joblib").predict_spam_probability(texts))
```

### Demo notebook

[`notebooks/final_demo.ipynb`](notebooks/final_demo.ipynb) (Madeline) runs in Google Colab or locally from the repository root or `notebooks/`.

1. **Naive Bayes model:** downloaded automatically from Dion's [Google Drive link](https://drive.google.com/file/d/13XP6y6Ss-Ekn7LS3rNkimSXNQjUuJS-y/view) (`NAIVE_BAYES_DRIVE_ID` in the first cell). The notebook checks its SHA256 before loading it, and stops with instructions if the file is missing or different. If the download is unavailable, upload `naive_bayes.joblib` with Colab's file panel, or locally place it at `models/naive_bayes.joblib`.
2. **DistilBERT checkpoint:** downloaded automatically in Colab from the link in the handoff and checked against its SHA256 and `SHA256SUMS`; locally it is used from `models/distilbert/base_seed42/`.
3. **Libraries:** in Colab, the first cell installs the `requirements.txt` versions of `transformers`, `tokenizers`, `safetensors`, `huggingface_hub`, `scikit-learn` and `joblib` only if they differ, and asks for a session restart if an already-loaded package changed. Locally it stops instead of installing. Colab's own `torch`, `numpy`, `pandas` and `matplotlib` are used and reported when they differ from `requirements.txt`. They differed in the 29 November 2026 smoke test, and the sections observed there worked (see below).
4. **Results:** the test-set comparison, paired comparison and CPU benchmarks are read only from the files the evaluation runbook writes (`reports/metrics/naive_bayes.json`, `distilbert.json`, `paired_comparison.json`, `reports/benchmarks/*_cpu.json`) and only if they pass consistency checks (real, test split, dataset version, frozen test hash, counts). Until then the notebook reports the evaluation as pending and draws no comparison charts. Figures are saved to `reports/figures/`.

#### Colab trial (29 November 2026)

Aditya ran the notebook in Google Colab on 29 November 2026 as a **smoke test**. It passed. Verified in that run:

- Both trained models downloaded automatically from Google Drive.
- Both artifact checksums passed.
- Both models loaded and generated predictions.
- The dataset, DistilBERT training and ablation visualizations rendered.
- Official evaluation metrics and CPU benchmarks were reported as pending, as expected before the official evaluation.
- Colab's `torch`, `numpy`, `pandas` and `matplotlib` versions differed from `requirements.txt`, but the observed demo sections worked.

Not yet established:

- **Complete final run:** the run with official evaluation results is still pending.
- **Figure saving:** the final cell, which saves figures, was not independently confirmed from the exported PDF.
- **Madeline's confirmation:** her formal confirmation of the clean Colab run (MASTER_PLAN Day 12) has not been obtained. This trial was not performed or approved by Madeline.

## Evaluation

The final evaluation follows [`docs/evaluation_runbook.md`](docs/evaluation_runbook.md) and runs **once**, after the model configuration freeze in [`docs/final_model_freeze.md`](docs/final_model_freeze.md).

**Evaluation exception (29 November 2026).** The plan also requires the teammate confirmations listed in the freeze record before the evaluation. Aditya, the integration owner, waived that requirement because of the deadline ([Section 10](docs/final_model_freeze.md#10-integration-owner-evaluation-exception)):
- When the evaluation ran, Luis's confirmation had been received. Dion's, Srishti's and Eduardo's had not been verified, and none of theirs is claimed. Luis also disclosed that on 28 November he inspected `test.csv`, including the spam share of short emails, without running any model.
- Only the confirmation requirement is removed.
- The frozen models, dataset and thresholds cannot change, and every check and STOP in the runbook remains mandatory.
- The test set is evaluated once, and the results must not lead to any tuning.
- Dion's preliminary test outputs stay unchanged.
- Any report of the final results must disclose the outstanding confirmations and Luis's earlier inspection of test labels.

The evaluation steps are:

1. Verify the frozen artifacts and settings, and confirm that both models reproduce their saved validation predictions.
2. Generate official test predictions for both models into `reports/predictions/official/` (`src.evaluation.predict`, which checks the test file against the manifest). Dion's preliminary `reports/predictions/naive_bayes_test.csv` is not overwritten. If the official Naive Bayes predictions differ from it, the evaluation stops for investigation.
3. Compute accuracy, spam precision, recall and F1, macro F1, false positive rate and the confusion matrix with the same code for both models (`src.evaluation.metrics`).
4. Confirm that both official files cover the same test IDs and gold labels, and list disagreements (`src.evaluation.compare`).
5. Benchmark inference on the same machine, emails and batch size (`src.evaluation.benchmark`); GPU timings are labeled and never compared directly with CPU timings.

Tests use synthetic data only and never touch the dataset splits:

```bash
# Model and evaluation environment
python -m pytest -q tests
python -m src.models.distilbert_train --smoke-test

# Data preparation environment
~/.venvs/smartmail-data/bin/python -m unittest discover -s src/data -p 'test_*.py'
```

## Limitations

- **Dataset age:** SpamAssassin mail is from 2002–2005 and may not represent modern email.
- **Long emails:** DistilBERT keeps only the first 256 tokens; about 58–59% of training and validation emails are longer.
- **Short emails:** DistilBERT gives high spam scores to several short legitimate emails; demo predictions on short modern messages should be read with caution.
- **Small evaluation sets:** 592 validation and 592 test emails, one seed per model; differences of a few emails are within noise.
- **Uncalibrated scores:** both models output probability estimates, not calibrated confidence; the 0.5 threshold was not tuned.
- **Perturbation analysis:** word-masking results show sensitivity, not causal explanations.

## Reproducibility

- **Seeds:** 42 for the split, Naive Bayes and DistilBERT.
- **Data integrity:** per-split SHA256 in the manifest, checked by the training, prediction and analysis scripts; the DistilBERT trainer and the validation analysis refuse to read `test.csv`.
- **Configuration:** `configs/distilbert_base.json`; DistilBERT's command, versions, device, dataset hashes and Git commit are saved in `run_metadata.json` inside the checkpoint.
- **Artifacts:** the DistilBERT archive, weights and every checkpoint file have published SHA256 checksums.
- **Determinism:** GPU and MPS kernels are not bitwise deterministic; CPU and MPS DistilBERT probabilities differ by up to about 3e-6.
- **Never committed:** dataset CSVs, model weights, `.env` files and credentials (see `.gitignore`).
