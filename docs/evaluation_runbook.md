# Final Evaluation Runbook (Luis)

Run this **once**, and only after both of these are true:

- The model configuration freeze is recorded in [`final_model_freeze.md`](final_model_freeze.md). Aditya, the integration owner, recorded it on 29 November 2026.
- The confirmations listed in Section 7 of that file have been recorded: Dion, Srishti, Luis and Eduardo.

**Integration owner exception (29 November 2026).** Aditya, the integration owner, waived the second condition for this run because of the deadline. Section 10 of [`final_model_freeze.md`](final_model_freeze.md) records the exception. When the evaluation ran (29 November 2026, 20:18 PST):
- Luis's confirmation of the evaluation contract and test-set integrity had been received.
- Dion's, Srishti's and Eduardo's confirmations had not been verified. The exception covered them, and they are not approvals.

The exception removes only the confirmation condition:
- Every step, check and STOP in this runbook still applies.
- The models, dataset and thresholds stay frozen.
- The test set is evaluated once.
- The results must not lead to any tuning.
- The final reports must disclose the outstanding confirmations.

Every command runs from the repository root with the `requirements.txt` environment active.

**Stopping rule.** A step marked **STOP** prints `STOP` and exits with a non-zero status when its check fails. Any command in steps 2 to 9 that exits with a non-zero status is also a STOP. That includes a `FAILED` message from `metrics`, `compare` or `predict`, and an `AssertionError` from a check. If that happens:
- Do not continue to later steps.
- Do not score, compare, benchmark or commit anything.
- Do not rerun with different settings.
- Do not edit or replace any existing file.
- Report the output to the model owner (Dion for Naive Bayes, Aditya for DistilBERT) and record the finding in `final_model_freeze.md`.
- Under the integration owner exception, do not override a STOP. If the model owner cannot be reached, the evaluation stays stopped.

## Files

| File | Path | Status |
|---|---|---|
| Dion's preliminary Naive Bayes test predictions | `reports/predictions/naive_bayes_test.csv` | Existing; preserved, never overwritten |
| Dion's preliminary Naive Bayes metrics | `reports/metrics/naive_bayes_preliminary.json` | Existing; preserved, not official |
| Official test predictions | `reports/predictions/official/naive_bayes_test.csv`, `reports/predictions/official/distilbert_test.csv` | Written in step 4 |
| Official metrics | `reports/metrics/naive_bayes.json`, `reports/metrics/distilbert.json` | Written in step 6; read by the notebook |
| Paired comparison | `reports/metrics/paired_comparison.json`, `reports/analysis/model_disagreements.csv` | Written in step 7; the JSON is read by the notebook |
| CPU benchmarks | `reports/benchmarks/naive_bayes_cpu.json`, `reports/benchmarks/distilbert_cpu.json` | Written in step 8; read by the notebook |

MASTER_PLAN section 4.2 names `reports/predictions/<model>_test.csv` as the prediction files. Official predictions use the `official/` folder instead, so Dion's preliminary file keeps its original path and contents.

## 1. Collect artifacts (not in Git)

| Artifact | From | Put it at |
|---|---|---|
| `test.csv` and `val.csv` | Eduardo, shared storage | `data/processed/` |
| `naive_bayes.joblib` | Dion, shared storage | `models/naive_bayes.joblib` |
| DistilBERT checkpoint zip | Aditya, Drive link in `docs/distilbert_handoff.md` | `models/distilbert/smartmail_distilbert_base_seed42_ep1_2238de2.zip`; extracted in step 2 only if `models/distilbert/base_seed42/` does not exist yet |

If the archive is already stored at that path, do not download it again. This is the case on Aditya's Mac.

Install the pinned project environment. scikit-learn must stay at 1.8.0, the version that serialized `naive_bayes.joblib`.

```bash
pip install -r requirements.txt
```

## 2. Verify the frozen artifacts (STOP on any failure)

Check the hashes **before** loading anything. Joblib files can run code when they are loaded.

The DistilBERT commands work in two situations:
- **Fresh machine:** the verified archive is waiting to be extracted. It is extracted once, into `models/distilbert/base_seed42/`.
- **Existing checkpoint:** the checkpoint is already extracted, as on Aditya's Mac. It is left as is and never unzipped over.

In both cases, the checksum list in the extracted folder must equal the one inside the verified archive, and all eight checkpoint files must match it.

```bash
ARCHIVE=models/distilbert/smartmail_distilbert_base_seed42_ep1_2238de2.zip
echo "f0077f555a129d2c1f86c167d1f01af3d6be2c14e44c28074c34d1b7187020b8  $ARCHIVE" | shasum -a 256 -c -
if [ -e models/distilbert/base_seed42 ]; then
  echo "Checkpoint already extracted: verifying it in place, not unzipping"
else
  unzip -n "$ARCHIVE" -d models/distilbert/   # the zip contains only base_seed42/; -n never overwrites
fi
unzip -p "$ARCHIVE" base_seed42/SHA256SUMS | diff - models/distilbert/base_seed42/SHA256SUMS \
  || { echo "STOP: SHA256SUMS differs from the verified archive"; false; }
(cd models/distilbert/base_seed42 && shasum -a 256 -c SHA256SUMS)   # must print OK for all 8 files
echo "fbcf11d0251e05d6d08240dbe7005fde69fa2887928726798c75f06cea20a567  models/naive_bayes.joblib" | shasum -a 256 -c -
echo "8c12333f6f4b2f1a3e5cbbd489a3d28883b87ddac17961c85894e57152fbe001  data/processed/test.csv" | shasum -a 256 -c -
```

Then confirm that the saved settings match the freeze record:

```bash
python -c "import json; c = json.load(open('models/distilbert/base_seed42/model/smartmail_config.json')); \
assert (c['selected_epoch'], c['threshold'], c['max_length'], c['seed'], c['data_version']) == (1, 0.5, 256, 42, '44e3694753a6'), c; \
print('DistilBERT frozen configuration OK')"
python -c "from src.models.naive_bayes import load_model; p = load_model('models/naive_bayes.joblib').pipeline; \
v, nb = p.named_steps['vectorizer'], p.named_steps['classifier']; \
assert (type(v).__name__, v.ngram_range, type(nb).__name__, nb.alpha) == ('CountVectorizer', (1, 1), 'MultinomialNB', 1.0); \
print('Naive Bayes frozen configuration OK')"
```

Next, confirm that the preliminary files are unchanged and that no official predictions exist yet. The `git diff` must print nothing, and the `test` must succeed silently.

```bash
git diff --exit-code -- reports/predictions/naive_bayes_test.csv reports/metrics/naive_bayes_preliminary.json
test ! -e reports/predictions/official
```

If `reports/predictions/official` already exists, STOP and investigate who created it and when. Do not delete, move or overwrite it.

## 3. Confirm both models reproduce their validation predictions (STOP on mismatch)

This step uses validation data only. Save the comparison helper once:

```bash
CHECKS=$(mktemp -d)
cat > "$CHECKS/same_predictions.py" <<'EOF'
"""Exit with STOP unless two prediction CSVs agree on IDs, labels and predicted labels,
and their spam probabilities differ by at most the tolerance."""
import sys

import pandas as pd

expected_path, actual_path, tolerance = sys.argv[1], sys.argv[2], float(sys.argv[3])
expected = pd.read_csv(expected_path, dtype={"email_id": str}).set_index("email_id")
actual = pd.read_csv(actual_path, dtype={"email_id": str}).set_index("email_id")
problems = []
if not (expected.index.is_unique and actual.index.is_unique) or set(expected.index) != set(actual.index):
    problems.append("email IDs differ or repeat")
else:
    actual = actual.loc[expected.index]
    for column in ("label", "predicted_label"):
        differing = int((expected[column] != actual[column]).sum())
        if differing:
            problems.append(f"{differing} rows differ in {column}")
    gap = float((expected["spam_probability"] - actual["spam_probability"]).abs().max())
    if gap > tolerance:
        problems.append(f"spam_probability differs by up to {gap:.3g} (tolerance {tolerance:g})")
if problems:
    sys.exit(f"STOP: {actual_path} does not match {expected_path}: " + "; ".join(problems))
print(f"OK: {actual_path} matches {expected_path} ({len(expected)} rows, max probability gap {gap:.3g})")
EOF
```

Regenerate validation predictions into the temporary folder and compare them with the saved validation predictions:

```bash
python -m src.evaluation.predict --model naive_bayes --model-path models/naive_bayes.joblib \
  --split-file data/processed/val.csv --split val --output "$CHECKS/naive_bayes_val.csv"
python "$CHECKS/same_predictions.py" reports/predictions/naive_bayes_val.csv "$CHECKS/naive_bayes_val.csv" 1e-9

python -m src.evaluation.predict --model distilbert --model-path models/distilbert/base_seed42 \
  --split-file data/processed/val.csv --split val --device cpu --output "$CHECKS/distilbert_val.csv"
python "$CHECKS/same_predictions.py" models/distilbert/base_seed42/val_predictions.csv "$CHECKS/distilbert_val.csv" 1e-4
```

The tolerances:
- **Naive Bayes:** 1e-9. The model is deterministic; Dion's validation file was reproduced exactly in this environment.
- **DistilBERT:** 1e-4. CPU and MPS probabilities differ by up to about 3e-6. Predicted labels must match exactly for both models.

## 4. Generate the official test predictions

Do not pass `--threshold`. Both models then use their frozen threshold of 0.5: Naive Bayes uses the fixed 0.5, and DistilBERT uses the threshold saved in `smartmail_config.json`. `predict.py` refuses to run if `test.csv` does not match the manifest's SHA256.

```bash
python -m src.evaluation.predict --model naive_bayes --model-path models/naive_bayes.joblib \
  --split-file data/processed/test.csv --split test \
  --output reports/predictions/official/naive_bayes_test.csv

python -m src.evaluation.predict --model distilbert --model-path models/distilbert/base_seed42 \
  --split-file data/processed/test.csv --split test --device cpu \
  --output reports/predictions/official/distilbert_test.csv
```

Both commands must report `threshold 0.5` (STOP otherwise).

Once these commands have read `test.csv`, the single test-set evaluation has started. Do not repeat it.

## 5. Cross-check against Dion's preliminary predictions (STOP on any discrepancy)

```bash
python "$CHECKS/same_predictions.py" reports/predictions/naive_bayes_test.csv \
  reports/predictions/official/naive_bayes_test.csv 1e-9
```

Any difference in IDs, gold labels, predicted labels or probabilities means the official run did not use the same model or data as the preliminary run. Stop and investigate with Dion before scoring.

DistilBERT has no preliminary test file. Its check is the validation reproduction in step 3.

## 6. Score both models (STOP on failure)

```bash
for m in naive_bayes distilbert; do
  python -m src.evaluation.metrics --predictions reports/predictions/official/${m}_test.csv \
    --model-name $m --split test --reference data/processed/test.csv \
    --output reports/metrics/${m}.json || { echo "STOP: scoring $m failed"; break; }
done
```

`metrics` prints `FAILED` and exits non-zero if the test IDs, gold labels or class counts differ from the frozen `test.csv` and manifest. Check that every report shows `"exact_ids_and_labels": true` under `run.checks`, and that `run.predictions_file` points into `reports/predictions/official/`.

## 7. Paired check and disagreements (STOP on failure)

```bash
python -m src.evaluation.compare --a reports/predictions/official/naive_bayes_test.csv \
  --b reports/predictions/official/distilbert_test.csv \
  --output reports/metrics/paired_comparison.json \
  --disagreements reports/analysis/model_disagreements.csv
```

## 8. Benchmark (same machine, same emails, same batch size)

Run both commands one after the other, in the same session on the same Mac, with no other heavy work running.

```bash
python -m src.evaluation.benchmark --model naive_bayes --model-path models/naive_bayes.joblib \
  --texts data/processed/test.csv --device cpu --batch-size 16 --output reports/benchmarks/naive_bayes_cpu.json

python -m src.evaluation.benchmark --model distilbert --model-path models/distilbert/base_seed42 \
  --texts data/processed/test.csv --device cpu --batch-size 16 --output reports/benchmarks/distilbert_cpu.json
```

Confirm that both runs used the same settings (STOP on mismatch). Each must report device `cpu`, 592 emails, batch size 16, 2 warm-up passes and 5 timed passes:

```bash
python -c "import json; r = {m: json.load(open(f'reports/benchmarks/{m}_cpu.json')) for m in ('naive_bayes', 'distilbert')}; \
s = {m: (x['hardware']['device'], x['n_emails'], x['batch_size'], x['warmup_passes'], x['timed_passes']) for m, x in r.items()}; \
assert all(v == ('cpu', 592, 16, 2, 5) for v in s.values()), s; \
print('Settings matched (device, emails, batch size, warm-up, timed passes):', s['naive_bayes']); \
print('Recorded hardware, for the record only:', {m: (x['hardware']['cpu'], x['hardware']['os']) for m, x in r.items()})"
```

This check confirms matching settings only. The JSON files cannot prove that both runs used the same physical machine: `hardware.cpu` can be as generic as `arm`. The person running the benchmarks must record in Section 10 of `final_model_freeze.md` that both commands ran on the same Mac, naming the machine model and the date.

Optional: also time DistilBERT on a GPU (`--device cuda` in Colab). Label it GPU and never compare it directly with CPU Naive Bayes.

## 9. Confirm the preliminary files are preserved (STOP if changed)

```bash
git diff --exit-code -- reports/predictions/naive_bayes_test.csv reports/metrics/naive_bayes_preliminary.json
git status --short reports/
```

`git diff` must print nothing. `git status` should list only the new official files from steps 4 to 8.

## 10. Commit and hand off

Commit the small result files only, never CSV splits or model files:

```bash
git add reports/predictions/official/naive_bayes_test.csv reports/predictions/official/distilbert_test.csv \
        reports/metrics/naive_bayes.json reports/metrics/distilbert.json reports/metrics/paired_comparison.json \
        reports/benchmarks/naive_bayes_cpu.json reports/benchmarks/distilbert_cpu.json \
        reports/analysis/model_disagreements.csv
git commit -m "results: official held-out comparison and CPU benchmarks"
git push
```

Record who actually ran the evaluation in the freeze record, not in the commit message.

Tell Madeline the real files are ready (Day 10 handoff) and point her to `reports/metrics/` and `reports/benchmarks/`.

If the run used the integration owner exception, do two more things:
- In Section 10 of `final_model_freeze.md`, record who ran the evaluation, the date, the repository commit and the Mac used for both benchmarks.
- Tell Madeline that the results summary, notebook and presentation must disclose the exception and the confirmations still outstanding at the time of the run.
