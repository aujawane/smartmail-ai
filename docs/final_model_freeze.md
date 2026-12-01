# Final Model Configuration Freeze

**Recorded by:** Aditya (DistilBERT owner, integration)
**Recording date:** 29 November 2026. This record was written on this date and is not backdated to the MASTER_PLAN Day 8 milestone.
**Repository state when recorded:** `main` at `924c560`

**Status:** Aditya declares both model configurations below frozen for integration and the final evaluation. Owner confirmations from Dion and Srishti, and Luis's confirmation of the evaluation contract and test-set integrity, are **not yet obtained** (Section 7). The held-out test evaluation has **not** been run by Luis.

**Exception (29 November 2026):** Because of the deadline, Aditya, as integration owner, authorized the final evaluation to proceed without waiting for these confirmations (Section 10). The confirmations are still outstanding; none is claimed or inferred. The exception changes no model, dataset or evaluation safeguard.

**Official evaluation (29 November 2026):** The evaluation was run once under this exception, on Aditya's Mac, from 20:18 to 20:22 PST at commit `549574a`. Every safeguard passed. Section 10 records the run and the confirmation status at the time of the run. Luis's confirmation arrived before the run; Dion's, Srishti's and Eduardo's were not verified.

---

## 1. Frozen Configurations

### DistilBERT (Aditya)

| Setting | Value |
|---|---|
| Base model | `distilbert/distilbert-base-uncased`, Hugging Face revision `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Architecture | `DistilBertForSequenceClassification`: 6 layers, 12 heads, hidden size 768, vocabulary 30,522, sequence-classification dropout 0.2 |
| Labels | `0 = legitimate`, `1 = spam` (`num_labels` 2, positive label 1) |
| Max length | 256 tokens, truncation keeps the start of the email |
| Training | AdamW, learning rate 2e-5, weight decay 0.01, 10% linear warmup then linear decay, gradient clipping 1.0, batch size 8, 2 epochs |
| Seed | 42 |
| **Selected checkpoint** | **Epoch 1** (step 592 of 1,184) |
| **Decision threshold** | **0.5** on the softmax spam probability (not calibrated) |
| Selection rule | Highest validation spam F1, ties broken by lower validation loss |
| Training code | Commit `2238de2e7918851ef15810c0c9287666b8a38da3` (`feat/distilbert-aditya`), no uncommitted changes |
| Training environment | Python 3.12.13, torch 2.15.0, transformers 5.24.1, tokenizers 0.23.3, Apple M1 (MPS), 1015.7 s |

Training command (from `run_metadata.json`):

```bash
.venv/bin/python -m src.models.distilbert_train --train data/processed/train.csv --val data/processed/val.csv \
  --output models/distilbert/base_seed42 --seed 42 --max-length 256 --epochs 2 --batch-size 8
```

Remaining settings come from `configs/distilbert_base.json`, which matches `run_metadata.json`.

### Naive Bayes (Dion)

| Setting | Value |
|---|---|
| Pipeline | `Pipeline([("vectorizer", CountVectorizer), ("classifier", MultinomialNB)])` |
| Vectorizer | `CountVectorizer(ngram_range=(1, 1), lowercase=True, analyzer="word", token_pattern=r"(?u)\b\w\w+\b", min_df=1, max_df=1.0, max_features=None, binary=False, stop_words=None)`, vocabulary of 58,716 terms |
| Classifier | `MultinomialNB(alpha=1.0, fit_prior=True, class_prior=None, force_alpha=True)`, classes `[0, 1]`, class counts 3,286 / 1,445 (matches the training split) |
| **Decision threshold** | **0.5** on the predicted spam probability (not calibrated) |
| Selection rule | Highest validation spam F1 over eight configurations, first candidate wins ties |
| Serialized with | scikit-learn 1.8.0 (recorded inside the pickle). Dion's environment: Python 3.13.5, `requirements-baseline.txt` |
| Training code | `src/experiments/baseline_experiments.py`, committed in `c89d679` |

The configuration above was read from the serialized pipeline itself, not from documentation. Dion's `reports/baseline_config.json` (listed in `BASELINE_README.md`) is not in the repository.

## 2. Artifacts and SHA256 Checksums

Model files are kept out of Git (`/models/` is ignored).

### DistilBERT

The checkpoint archive is `smartmail_distilbert_base_seed42_ep1_2238de2.zip` ([Google Drive](https://drive.google.com/file/d/1c1cQft9W5s-ksI4zNVEv4OMkTL0uu6by/view?usp=sharing)). It is 247,038,279 bytes, with SHA256:

`f0077f555a129d2c1f86c167d1f01af3d6be2c14e44c28074c34d1b7187020b8`

It extracts to `models/distilbert/base_seed42/`. That folder contains a `SHA256SUMS` file with the following entries:

```text
97db5747e982552d67b9f9cfc058f7d1963c913bd02c5877e10edb69933771e8  model/config.json
d06e31da082d996fcc258d785b73a5a26f922d20766ac1bcf87c5e47218c63d1  model/model.safetensors
218b03d55f74db9a5b772dad6cf6e5fc171df4e6aec0d81e03824e8ef8296b3a  model/smartmail_config.json
8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680  model/tokenizer.json
8b54ad532ba293be69643d90fbdaa7f440e593d7f1798f83d750adaa9a1cd934  model/tokenizer_config.json
f367be804a3b427408736cbbba6a106c2ca7fef32ed45fe2f35ef877f7e19a2d  val_predictions.csv
77b37f122de1d5908379d645b4440ddba01f948fed153b07e5138a37f8bac247  history.json
8848ba560ccc864987bc596fba0f5873c0cefb7fdddc1d2958a2a768067d1053  run_metadata.json
```

Verify them with `cd models/distilbert/base_seed42 && shasum -a 256 -c SHA256SUMS`.

### Naive Bayes

| Item | Value |
|---|---|
| Location | `models/naive_bayes.joblib`, outside Git |
| Download | Dion's [Google Drive link](https://drive.google.com/file/d/13XP6y6Ss-Ekn7LS3rNkimSXNQjUuJS-y/view), added to this record on 29 November 2026. The frozen SHA256 below is unchanged; check it after every download, before loading. |
| Size | 802,664 bytes |
| SHA256 | `fbcf11d0251e05d6d08240dbe7005fde69fa2887928726798c75f06cea20a567` |

### Selection records in Git

| File | SHA256 |
|---|---|
| `reports/baseline_experiments.csv` | `24ffcc36625745cd771302e41e1bbf1483dce92381707c814e4e933c4d8e486c` |
| `reports/predictions/naive_bayes_val.csv` | `a8faf1a4a8ea698d050e15881814677112a1e584f7d5e13532b4e1a9ff418452` |
| `configs/distilbert_base.json` | `3c4552cb2ee5a317ca13b542e06c303ec7d57de1f495459b509f7d634ea713b7` |
| `data/processed/manifest.json` | `160aec529e994197983410f233de14750722a813acae63aa0ef03a65e906b1a1` |

## 3. Dataset Version

| Item | Value |
|---|---|
| Source | SpamAssassin public corpus, prepared by Eduardo |
| `data_version` | `44e3694753a6` |
| Manifest status | `frozen_local`. The historical `cleaning.dataset_frozen: false` flag is left as recorded. |
| Split | About 80/10/10, StratifiedGroupKFold, seed 42 |

| Split | Rows | Legitimate | Spam | SHA256 |
|---|---|---|---|---|
| train | 4,731 | 3,286 | 1,445 | `4a38f3259245d92d1f700b3e22e9d5e742d8a81976e7b5cf83804a72484ae1dd` |
| val | 592 | 411 | 181 | `d4996759f6bd6c8691fcd455de9f085c437e7fa53034d0220341a73dac9c1c5d` |
| test | 592 | 411 | 181 | `8c12333f6f4b2f1a3e5cbbd489a3d28883b87ddac17961c85894e57152fbe001` |

Both models were trained on the train split only. Both were selected using the validation split only.

## 4. Validation-Based Selection

### DistilBERT

The selection rule was fixed in `configs/distilbert_base.json` before training. The checkpoint was chosen automatically at the end of training.

| Epoch | Train loss | Val loss | Accuracy | Spam precision | Spam recall | Spam F1 | FPR | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|
| **1 (selected)** | 0.1609 | **0.0610** | 0.9814 | 0.9620 | 0.9779 | **0.9699** | 0.0170 | 404 / 7 / 4 / 177 |
| 2 | 0.0357 | 0.0922 | 0.9814 | 0.9722 | 0.9669 | 0.9695 | 0.0122 | 406 / 5 / 6 / 175 |

Epoch 1 has the higher validation spam F1 and the lower validation loss. Epoch 2's lower validation false-positive rate (5 versus 7 false positives) does not override the agreed rule. The threshold stays at the default 0.5; no threshold was tuned.

### Naive Bayes

Eight configurations were compared on validation: CountVectorizer or TF-IDF, unigrams or unigrams plus bigrams, and alpha 0.1 or 1.0.

The selected CountVectorizer with unigrams and alpha 1.0 has the single highest validation spam F1, so no tie-break was needed:

| Metric | Value |
|---|---|
| Accuracy | 0.974662 |
| Spam precision | 0.994048 |
| Spam recall | 0.922652 |
| Spam F1 | 0.957020 |
| Macro F1 | 0.969528 |
| FPR | 0.002433 |
| TN / FP / FN / TP | 410 / 1 / 14 / 167 |

The threshold stays at the default 0.5.

### Note: Naive Bayes validation F1 discrepancy

Dion's `BASELINE_README.md` states the selected validation spam F1 as **0.956989**. The other sources give **0.957020**:

| Source | Selected validation spam F1 |
|---|---|
| `BASELINE_README.md` (Dion's text) | 0.956989 |
| `reports/baseline_experiments.csv`, selected row | 0.9570200573065902 |
| Re-scoring the validation split with the frozen `models/naive_bayes.joblib` on 29 November 2026 | 0.957020 (410 / 1 / 14 / 167) |
| Computed from those counts: 2 × 167 / (2 × 167 + 1 + 14) = 334 / 349 | 0.957020 |

The validated value is **0.957020**. The 0.956989 figure is not reproduced by the experiment table or the saved model. The selection does not change: the selected configuration has the highest validation F1 under either value, and the next best configuration scores 0.954545.

`BASELINE_README.md` is left unchanged as Dion's original text. Dion should confirm the source of 0.956989.

### Read-only verification on 29 November 2026

No model was retrained or modified, and nothing was written to the dataset, checkpoints or prediction files.

1. **DistilBERT checksums.** All eight `SHA256SUMS` entries and the archive SHA256 match.
2. **DistilBERT configuration agreement.** `smartmail_config.json` records `selected_epoch` 1, threshold 0.5, `max_length` 256, seed 42 and `data_version` `44e3694753a6`. `config.json`, `run_metadata.json` and `history.json` all agree with it.
3. **DistilBERT validation reproduction.** The reloaded checkpoint reproduces all 592 saved validation probabilities exactly (maximum absolute difference 0.0) and the same predicted labels at 0.5.
4. **Naive Bayes checksum.** The SHA256 matched before the file was loaded.
5. **Naive Bayes loading and parameters.**
   - The file loads with scikit-learn 1.8.0 with no version-mismatch warning, only a numpy deprecation warning from joblib.
   - The pipeline parameters are as listed in Section 1.
6. **Naive Bayes validation reproduction.**
   - Re-scoring the validation split reproduces Dion's `naive_bayes_val.csv` exactly (maximum absolute difference 0.0, identical labels).
   - The confusion counts match the selected row of `reports/baseline_experiments.csv`.
7. **Dataset hashes.** The local `train.csv` and `val.csv` match the manifest hashes. `test.csv` was hashed only, to confirm it matches the manifest; it was not parsed, and no test labels were loaded.

## 5. Dates

| Event | Date | Evidence |
|---|---|---|
| DistilBERT trained and epoch 1 selected by rule | 28 November 2026, 16:39 to 16:55 PST (29 November 2026, 00:39 to 00:55 UTC) | `run_metadata.json` `started_at_utc` and `finished_at_utc` |
| DistilBERT selection documented | 28 November 2026, 17:01 PST | Commit `fee0cf7` (handoff) |
| Naive Bayes selection committed | 28 November 2026, 17:23 PST | Commit `c89d679` (`reports/baseline_experiments.csv`). The exact run time is unknown because `baseline_config.json` is missing. |
| **Integration freeze recorded (this document)** | **29 November 2026** | This record |

The selections were made on 28 November. The freeze itself is recorded on 29 November and is not backdated to Day 8.

## 6. No Further Tuning

No further tuning is permitted after this freeze. That covers training, checkpoint changes, hyperparameter changes and threshold changes, for either model. None is planned. The configurations in Section 1 and the checksums in Section 2 define the models for the final evaluation.

Any later change would be a new experiment, not a revision of this one. It would need all of the following:
- a new run with new checksums;
- a new freeze record;
- agreement from the affected owners and Luis.

Results already seen must not motivate the change. Test results must never be used to change either model.

## 7. Freeze Declaration and Confirmations

**Aditya's integration freeze declaration (29 November 2026).** I, Aditya, declare the following:
1. The DistilBERT configuration and checkpoint in Sections 1 and 2 are my final selection.
2. The integration (demo notebook, README and evaluation runbook) is pinned to exactly the two artifacts and checksums above.
3. I will not change either model.

This declaration covers my DistilBERT selection and the integration only. **It does not replace any teammate's confirmation of their own work.**

| Person | Confirmation required by the plan | Status |
|---|---|---|
| Aditya | DistilBERT settings frozen (Day 8) | **Declared** in this record, 29 November 2026 |
| Dion | Naive Bayes settings frozen (Day 8); `models/naive_bayes.joblib` (SHA256 `fbcf11d0…a567`) is his final artifact | **Not yet obtained** |
| Srishti | Ablation and explanation settings frozen (Day 8), and agreement that the `base_seed42` epoch 1 checkpoint, not an ablation variant, is the DistilBERT model for the final evaluation | **Not yet obtained** |
| Luis | Evaluation contract and test-set integrity (final acceptance criteria) | **Not yet obtained** |
| Eduardo | `44e3694753a6` (manifest status `frozen_local`) is the accepted final dataset version | **Not yet obtained** in writing; requested in `BASELINE_README.md` |

When a confirmation is given, record it below with the name, date and a link to the message or pull request comment. Do not edit the rows above to claim it.

**Recorded confirmations**

- **Luis**, 29 November 2026: confirms the evaluation contract and test-set integrity (Sections 6–9). Disclosure: `test.csv` was opened once on 28 November to check text format and email length; no model was run on it and no predictions or metrics were produced. The official evaluation has not been run. [PR comment](https://github.com/aujawane/smartmail-ai/pull/9#issuecomment-7266134412)

## 8. Disclosure: Preliminary Naive Bayes Test Outputs

Dion's baseline script scored the test split after selecting a configuration, and its outputs were committed in `c89d679` before this freeze:
- `reports/predictions/naive_bayes_test.csv`
- `reports/metrics/naive_bayes_preliminary.json`
- a test summary in `BASELINE_README.md`

These outputs are labelled preliminary and are **not** the official evaluation. They are kept unchanged at their original paths. The official evaluation writes its own predictions to `reports/predictions/official/` and stops if the official Naive Bayes predictions differ from the preliminary file (Section 9).

The Naive Bayes selection rule is mechanical and uses validation only. The DistilBERT selection was documented before those test outputs were committed, at 17:01 versus 17:23 PST. No configuration has been changed since. The final report should still state that preliminary baseline test results existed before the freeze.

## 9. Official Final Evaluation (Luis)

### Prerequisites

1. Dion and Srishti confirm their freezes and Luis accepts the evaluation contract (Section 7). The runbook requires this before any test-set run.
2. Eduardo confirms the dataset version (Section 7).

   **Prerequisites 1 and 2 are waived for the evaluation run by the integration owner exception (Section 10).** The confirmations remain outstanding. Prerequisites 3 to 7 and every step below still apply.
3. Luis downloads `models/naive_bayes.joblib` from Dion's Google Drive link (Section 2) and checks SHA256 `fbcf11d0251e05d6d08240dbe7005fde69fa2887928726798c75f06cea20a567` **before loading it**, because joblib files can run code.
4. Luis downloads the DistilBERT archive, checks its SHA256, extracts it to `models/distilbert/`, and runs `shasum -a 256 -c SHA256SUMS`. If the verified archive and the extracted checkpoint are already in `models/distilbert/`, as on Aditya's Mac, nothing is downloaded or unzipped again. The checkpoint is verified in place instead (runbook step 2).
5. `data/processed/test.csv` matches SHA256 `8c12333f…e001`. `src.evaluation.predict` refuses to run otherwise.
6. Luis creates one environment from `requirements.txt` (verified with Python 3.12.13; scikit-learn 1.8.0 matches the serialized Naive Bayes model). Do not upgrade scikit-learn or joblib.
7. Dion's preliminary `reports/predictions/naive_bayes_test.csv` and `reports/metrics/naive_bayes_preliminary.json` are unchanged (`git diff` is empty), and `reports/predictions/official/` does not exist yet.

### Procedure

Follow [`evaluation_runbook.md`](evaluation_runbook.md) once. Every step marked STOP in the runbook halts the evaluation on failure for investigation with the model owner.

1. **Verify artifacts (STOP).** Check all artifact and `test.csv` hashes, and confirm the saved settings: DistilBERT epoch 1, threshold 0.5, max length 256, seed 42, data version `44e3694753a6`; Naive Bayes `CountVectorizer` (1, 1) with `MultinomialNB` alpha 1.0.
2. **Reproduce validation (STOP).** Confirm that both models reproduce their saved validation predictions: the same labels, with probabilities within 1e-9 for Naive Bayes and 1e-4 for DistilBERT.
3. **Generate official predictions.** Use `src.evaluation.predict` with each model's frozen threshold of 0.5 and no override. The outputs are `reports/predictions/official/naive_bayes_test.csv` and `reports/predictions/official/distilbert_test.csv`.
4. **Cross-check Naive Bayes (STOP).** Compare the official Naive Bayes predictions with Dion's preliminary file. Any difference in IDs, labels, predicted labels or probabilities stops the evaluation.
5. **Score.** Run `src.evaluation.metrics --reference data/processed/test.csv` on the official files to produce `reports/metrics/naive_bayes.json` and `reports/metrics/distilbert.json`, the paths the notebook reads. Confirm `run.checks.exact_ids_and_labels` is `true`.
6. **Paired comparison.** Run `src.evaluation.compare` on the two official files to produce `reports/metrics/paired_comparison.json` and `reports/analysis/model_disagreements.csv`.
7. **Benchmark.** Run `src.evaluation.benchmark` for both models on the same CPU to produce `reports/benchmarks/naive_bayes_cpu.json` and `reports/benchmarks/distilbert_cpu.json`. Label any GPU timing as GPU.
8. **Check preservation (STOP).** Confirm the preliminary files are still unchanged.
9. **Commit.** Commit the small result files only and tell Madeline the results are ready.

The test set is evaluated once with these frozen models. The results must not be used to change either model.

## 10. Integration Owner Evaluation Exception

**Recorded by:** Aditya (integration owner), 29 November 2026

**Decision.** The teammate confirmations in Section 7 had not arrived in time for the final evaluation deadline. Aditya, as integration owner, authorized the official evaluation to proceed without them. This is Aditya's decision alone: it is not a teammate approval, and no approval is inferred from it or from a teammate's silence.

**Confirmation status.** Aditya reports that confirmation requests were sent to Dion, Srishti, Luis and Eduardo. Links to or dates of those requests are not recorded here; add them when available.

| Person | Confirmation requested (Section 7) | Status on 29 November 2026 |
|---|---|---|
| Dion | Naive Bayes freeze and `models/naive_bayes.joblib` as his final artifact | Requested; **not received** |
| Srishti | Ablation and explanation freeze; `base_seed42` epoch 1 as the DistilBERT model for the final evaluation | Requested; **not received** |
| Luis | Evaluation contract and test-set integrity | Requested; **not received** |
| Eduardo | `44e3694753a6` as the accepted final dataset version | Requested; **not received** |

The Section 7 table is unchanged and remains the record of confirmations.

**What the exception changes.** It removes one thing: the requirement to have the Section 7 confirmations before the evaluation runs (Section 9, prerequisites 1 and 2, and the matching condition at the top of the runbook).

**What remains mandatory.**
- **Runbook checks:** every check in [`evaluation_runbook.md`](evaluation_runbook.md) still applies:
  - SHA256 verification of every artifact and of `test.csv` before anything is loaded;
  - the frozen configuration checks;
  - validation reproduction for both models;
  - the cross-check of the official Naive Bayes predictions against Dion's preliminary file;
  - exact test IDs and gold labels in scoring and in the paired comparison;
  - CPU benchmarks with matched settings.
- **Stopping rule:** a failed check halts the run. The exception never authorizes continuing past a STOP, rerunning with different settings, or resolving a STOP without the model owner.
- **Frozen configurations:** the models and dataset in Sections 1 to 3 cannot change. No retraining, checkpoint change, hyperparameter change or threshold change for either model. The dataset version and split hashes stay as recorded.
- **One evaluation:** the test set is evaluated only once.
- **No tuning from results:** the results must not motivate any further tuning (Section 6).
- **Preliminary outputs:** Dion's preliminary test outputs (Section 8) must remain unchanged.
- **Disclosure:** every final report must state that the evaluation ran under this exception and list the confirmations still outstanding when it ran. This covers the results summary, the demo notebook and the presentation.

**Confirmations received later.** Record each one below the Section 7 table as instructed there, with its date and whether it arrived before or after the evaluation. If a teammate later disputes an artifact, the dataset version or the evaluation contract, record the objection next to the results. Do not rerun the evaluation or replace its results. Any change would be a new experiment under Section 6, reported separately.

The text above is the exception as recorded at 17:25 PST on 29 November 2026, before the run. It is kept unchanged.

### Confirmation status at the time of the run (29 November 2026, 20:18 PST)

| Person | Status when the evaluation ran | Evidence |
|---|---|---|
| Luis | **Received** at 17:26 PST, before the run. Scope is quoted below. | [Comment on PR #9](https://github.com/aujawane/smartmail-ai/pull/9#issuecomment-7266134412) |
| Dion | **Not verified.** Aditya reports a group chat screenshot that contains the final Naive Bayes configuration and artifact confirmation. The sender's identity has not been established from evidence recorded here, so it is not attributed to Dion. | Screenshot not attached to this record |
| Srishti | **Not received.** No verifiable confirmation. | None |
| Eduardo | **Not received.** No verifiable confirmation. | None |

The integration owner exception covered the three missing confirmations. No approval is inferred from silence. The Section 7 table is unchanged. Luis's own record of his confirmation is in his separate branch `docs/luis-freeze-confirmation` ([PR #14](https://github.com/aujawane/smartmail-ai/pull/14)). It is preserved for later reconciliation and was not merged or edited here.

**Luis's confirmation, quoted in full from the PR #9 comment:**

> Luis (evaluation owner) confirms the evaluation contract and test-set integrity in docs/final_model_freeze.md, Sections 6–9: no further tuning after the freeze, the preliminary Naive Bayes test outputs are preserved and disclosed, and the official test evaluation runs once via docs/evaluation_runbook.md with every STOP check enforced. Test-set exposure so far: on 28 November I opened test.csv once to check text format and email length (including the spam share of short emails). No model was run on the test set, and no predictions or metrics were produced. I have not run the official evaluation.

**Disclosure: test-label inspection.** On 28 November, before the official evaluation, Luis looked at `test.csv`, including test labels: he checked the spam share of short emails. As he states, no model was run on the test set at that time and no predictions or metrics were produced. Luis does not own either model.

Three things are not established:
- the time of day of the inspection;
- whether anything he observed reached the model owners;
- how it relates to Dion's preliminary test outputs (Section 8).

Neither model was changed after the freeze, and the official Naive Bayes predictions are identical to the preliminary file. MASTER_PLAN section 4.3 says no one examines test labels to design features or tune a model. This inspection must be disclosed in the final report together with the outstanding confirmations.

### Official evaluation run record

| Item | Value |
|---|---|
| Operator | Aditya (integration owner). The commands were executed on Aditya's Mac by an AI coding agent (Cursor) at his direction. |
| Not involved | Luis did not run, supervise or review this evaluation. No teammate approved the run. |
| Date | 29 November 2026, 20:18:34 to 20:22:11 PST (30 November 2026, 04:18:34 to 04:22:11 UTC) |
| Repository commit | `549574aca2e2148f78965af2b710ea36e6b1f3b5` (`main`, PR #13), branch `results/official-evaluation`, no tracked changes besides `.DS_Store` |
| Machine | MacBook Air (MacBookAir10,1, model number MGN73LL/A), Apple M1, 8 cores (4 performance and 4 efficiency), 8 GB, macOS 15.5 |
| Environment | `.venv`: Python 3.12.13, scikit-learn 1.8.0, joblib 1.5.3, torch 2.15.0, transformers 5.24.1 |
| Benchmarks | Both CPU benchmarks ran back to back in the same session on this Mac, at batch size 16 with 2 warm-up passes and 5 timed passes over the 592 test emails. DistilBERT used 4 torch threads. |
| Runs | The test set was evaluated once. No command failed and nothing was rerun. |

**Safeguards (all passed).**

Before any test labels were read:
- **Artifact checksums:**
  - the DistilBERT archive SHA256 matched;
  - the extracted checkpoint was verified in place, without unzipping, and its `SHA256SUMS` was identical to the archive copy;
  - all 8 checkpoint files matched;
  - the Naive Bayes model SHA256 matched before loading.
- **Dataset checksums:** `test.csv` and `val.csv` matched the manifest.
- **Frozen configurations:** DistilBERT epoch 1, threshold 0.5, max length 256, seed 42, data version `44e3694753a6`; Naive Bayes unigram `CountVectorizer` with `MultinomialNB` alpha 1.0.
- **Preliminary files:** Dion's preliminary files were unchanged.
- **Output folder:** `reports/predictions/official/` did not exist.
- **Validation reproduction:** Naive Bayes reproduced its saved validation predictions exactly. DistilBERT on CPU matched within 2.86e-6 with identical labels.

During the run:
- **Thresholds:** both models predicted at their frozen threshold of 0.5 with no override, 592 rows each.
- **Naive Bayes cross-check:** the official predictions are identical to Dion's preliminary `naive_bayes_test.csv` (maximum probability difference 0).
- **Scoring checks:** both metrics reports passed the schema, manifest-count and exact-ID-and-label checks.
- **Paired comparison:** passed on 592 identical test IDs.
- **Benchmark settings:** matched on device, email count, batch size, warm-up passes and timed passes.
- **Preliminary files:** still unchanged at the end.

After the run, every output was independently recomputed from the prediction files and the frozen `test.csv`:
- Identical test IDs and gold labels in both models' predictions.
- Confusion matrices and metrics in agreement with the prediction files.
- 592 emails in each prediction file.
- `is_mock: false` throughout.
- Paired counts and the 17 disagreement rows consistent with both models' predictions.

No model, threshold, dataset or preliminary file was changed. No training or tuning took place.

**Outputs (SHA256):**

| File | SHA256 |
|---|---|
| `reports/predictions/official/naive_bayes_test.csv` | `6a84379133b1cdcf483543d43d8a55a87425afdfbdef47d756ddf50a8c2e4ae3` |
| `reports/predictions/official/distilbert_test.csv` | `5b346653597341be051bf0e350ee9dc6a2ba29ba533c2f039baf2f99b0c0fa87` |
| `reports/metrics/naive_bayes.json` | `85b3021ede601f3a5be1b49b07a6443b4aa0f05407405c2a77f691b04cf51a83` |
| `reports/metrics/distilbert.json` | `c2cf29dfbbfca5a5d58858a31135b8a5e030a7875553e2538bf3e4d8d3611979` |
| `reports/metrics/paired_comparison.json` | `dd37b3420816a323f644dd5fe3626d559dabc152e624ff38e50d96eb833bc40d` |
| `reports/analysis/model_disagreements.csv` | `590f10bf05de0dc4ebc4589b5170b7981f17b4eb68f7a3e329b7e339a0c918f8` |
| `reports/benchmarks/naive_bayes_cpu.json` | `c529930e068584834d7495ac698dd8818e45cb3350f9fddf5ea78e03cf8c2133` |
| `reports/benchmarks/distilbert_cpu.json` | `fba7a1b53198eaa7966358fcbb882bdca0287a1dc461bd0c98a8e0591337c106` |

**Required disclosures for every final report:**
- The evaluation ran under this exception.
- Dion's, Srishti's and Eduardo's confirmations were not verified when it ran.
- Luis inspected test labels on 28 November, as described above.
- Dion's preliminary test outputs existed before the freeze (Section 8).
- The results must not motivate any further tuning (Section 6).
