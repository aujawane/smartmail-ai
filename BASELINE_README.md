# Naive Bayes baseline — Dion

## Setup (run from repository root)
Use Python 3.13 (tested on 3.13.5). Create a virtual environment and install `requirements-baseline.txt`. Extract Eduardo's supplied dataset ZIP into `data/processed/` so train.csv, val.csv, test.csv and manifest.json are directly inside that directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-baseline.txt
python -m unittest discover -s tests -p test_naive_bayes.py
python -m src.experiments.baseline_experiments --data-dir data/processed
```

The script verifies all three SHA256 hashes against Eduardo's manifest, validates schema and IDs, fits eight configurations on training only, selects the highest validation spam F1 (first candidate wins ties), saves the winning pipeline, verifies reload, then reads and predicts the test split. Default threshold: 0.5. No calibration or test-based tuning. No retraining on validation. CountVectorizer, TF-IDF, MultinomialNB, Pipeline and metrics are scikit-learn library implementations; our code handles configuration selection, validation, serialization wrapper and exports. The model is deterministic given fixed data/settings; dataset seed is 42.

## Load the model
```python
from src.models.naive_bayes import load_model
model = load_model('models/naive_bayes.joblib')
print(model.predict_spam_probability(['Claim your free prize!', 'Project meeting tomorrow']))
```
Load only trusted joblib artifacts; use matching scikit-learn versions. Scores are not calibrated confidence.

## Results and handoff
- `reports/baseline_experiments.csv`: eight validation runs.
- `reports/baseline_config.json`: selected configuration, hashes, environment.
- `reports/predictions/naive_bayes_val.csv` and `naive_bayes_test.csv`: exactly email_id,label,spam_probability,predicted_label.
- `reports/metrics/naive_bayes_preliminary.json`: preliminary owner-side metrics, not Luis's official shared evaluation.
- `models/naive_bayes.joblib`: trained vectorizer and classifier; share outside Git per master plan.
- `tests/test_naive_bayes.py`: synthetic classification, probability bounds, empty batch and serialization tests.

Selected CountVectorizer unigram + MultinomialNB alpha=1.0; validation spam F1 0.956989; held-out accuracy 0.983108, spam F1 0.972067. The three false positives and seven false negatives can be located in the prediction file by comparing label and predicted_label. Runtime benchmarking is Luis's responsibility and must be hardware-matched. Dataset is historical; near-duplicate screening is reported in Eduardo's manifest but not independently reproduced here. Independent normalized exact text check found no overlap between splits. The manifest status is frozen_local; confirm team accepts this exact version before final comparison.

GitHub repository could not be inspected from the execution environment. Merge these owned files into the existing branch rather than replacing the repository, and coordinate dependency versions and official metric schema with Luis. Do not commit data CSVs or model binary. Do not change other owners' files.
