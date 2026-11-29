# Final Evaluation Runbook (Luis)

Run this **only after** Aditya, Dion and Srishti confirm their model settings are frozen (MASTER_PLAN Day 8). Every command runs from the repository root with the virtual environment active.

## 1. Collect artifacts (not in Git)

| Artifact | From | Put it at |
|---|---|---|
| `test.csv` (and `val.csv`) | Eduardo, shared storage | `data/processed/` |
| `naive_bayes.joblib` | Dion, shared storage | `models/naive_bayes.joblib` |
| DistilBERT checkpoint zip | Aditya, Drive link in `docs/distilbert_handoff.md` | `unzip <zip> -d models/distilbert/` (the zip already contains the `base_seed42/` folder) |
| `src/models/naive_bayes.py` | Dion's branch (until merged) | `git checkout origin/feat/baseline-dion -- src/models/naive_bayes.py` |

Verify the DistilBERT zip before extracting (expected hash is in the handoff doc):

```bash
sha256sum smartmail_distilbert_base_seed42_ep1_2238de2.zip
```

Install model dependencies (versions from the handoff doc and `requirements-baseline.txt`):

```bash
pip install scikit-learn joblib torch transformers safetensors
```

## 2. Generate test predictions

`predict.py` refuses to run if `test.csv` does not match the manifest's SHA256.

```bash
python -m src.evaluation.predict --model naive_bayes --model-path models/naive_bayes.joblib \
  --split-file data/processed/test.csv --split test \
  --output reports/predictions/naive_bayes_test.csv

python -m src.evaluation.predict --model distilbert --model-path models/distilbert/base_seed42 \
  --split-file data/processed/test.csv --split test \
  --output reports/predictions/distilbert_test.csv
```

Cross-check: the regenerated Naive Bayes file should match Dion's exported `naive_bayes_test.csv` (same IDs and predicted labels). If it does not, stop and ask Dion before continuing.

## 3. Score both models

```bash
for m in naive_bayes distilbert; do
  python -m src.evaluation.metrics --predictions reports/predictions/${m}_test.csv \
    --model-name $m --split test --reference data/processed/test.csv \
    --output reports/metrics/${m}.json
done
```

Check that every report shows `"exact_ids_and_labels": true` under `run.checks`.

## 4. Paired check and disagreements

```bash
python -m src.evaluation.compare --a reports/predictions/naive_bayes_test.csv \
  --b reports/predictions/distilbert_test.csv \
  --output reports/metrics/paired_comparison.json \
  --disagreements reports/analysis/model_disagreements.csv
```

## 5. Benchmark (same machine, same emails, same batch size)

```bash
python -m src.evaluation.benchmark --model naive_bayes --model-path models/naive_bayes.joblib \
  --texts data/processed/test.csv --device cpu --output reports/benchmarks/naive_bayes_cpu.json

python -m src.evaluation.benchmark --model distilbert --model-path models/distilbert/base_seed42 \
  --texts data/processed/test.csv --device cpu --output reports/benchmarks/distilbert_cpu.json
```

Optional: also time DistilBERT on a GPU (`--device cuda` in Colab). Label it GPU and never compare it directly with CPU Naive Bayes.

## 6. Commit and hand off

Commit the small result files only (never CSV splits or model files):

```bash
git add reports/predictions/*_test.csv reports/metrics/*.json reports/benchmarks/*.json \
        reports/analysis/model_disagreements.csv
git commit -m "Luis: final held-out evaluation and benchmarks"
git push
```

Tell Madeline the real files are ready (Day 10 handoff) and point her to `reports/metrics/` and `reports/benchmarks/`.
