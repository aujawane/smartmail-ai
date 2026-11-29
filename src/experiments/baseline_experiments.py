"""Select on validation only, freeze the winner, then predict the held-out test."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from src.models.naive_bayes import train_model, load_model

SETTINGS = [dict(vectorizer=v, ngram_max=n, alpha=a)
            for v in ('count', 'tfidf') for n in (1, 2) for a in (0.1, 1.0)]
THRESHOLD = 0.5


def read_split(folder, split, manifest):
    path = folder / f'{split}.csv'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest['files'][split]['sha256']:
        raise ValueError(f'Hash mismatch: {path}')
    df = pd.read_csv(path, dtype={'email_id': str, 'text': str}, keep_default_na=False)
    if list(df.columns) != ['email_id', 'text', 'label'] or df.email_id.duplicated().any():
        raise ValueError(f'Invalid schema or duplicate IDs: {split}')
    if not df.label.isin([0, 1]).all() or not df.text.str.strip().ne('').all():
        raise ValueError(f'Invalid labels or empty text: {split}')
    if len(df) != manifest['files'][split]['rows']:
        raise ValueError(f'Row count mismatch: {split}')
    return df


def predict(model, df):
    result = df[['email_id', 'label']].copy()
    result['spam_probability'] = model.predict_spam_probability(df.text.tolist())
    assert np.isfinite(result.spam_probability).all() and result.spam_probability.between(0, 1).all()
    result['predicted_label'] = (result.spam_probability >= THRESHOLD).astype(int)
    return result


def metrics(pred):
    y, p = pred.label, pred.predicted_label
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
    return dict(accuracy=accuracy_score(y,p), spam_precision=precision_score(y,p,zero_division=0),
                spam_recall=recall_score(y,p,zero_division=0), spam_f1=f1_score(y,p,zero_division=0),
                macro_f1=f1_score(y,p,average='macro',zero_division=0), false_positive_rate=fp/(fp+tn),
                tn=tn, fp=fp, fn=fn, tp=tp, count=len(y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--output-dir', type=Path, default=Path('.'))
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    manifest = json.loads((data/'manifest.json').read_text())
    train, val = [read_split(data,s,manifest) for s in ('train','val')]
    assert set(train.email_id).isdisjoint(val.email_id)
    results = []
    best, best_score, best_config = None, -1, None
    for config in SETTINGS:
        model = train_model(train.text, train.label, **config)
        score = metrics(predict(model,val))
        results.append({**config, **score})
        print(config, 'validation spam F1:', round(score['spam_f1'], 4), flush=True)
        if score['spam_f1'] > best_score:
            best, best_score, best_config = model, score['spam_f1'], config
    for folder in ('reports/predictions','reports/metrics','models'):
        (out/folder).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out/'reports/baseline_experiments.csv', index=False)
    metadata = dict(model='naive_bayes', selected_config=best_config, selection_metric='validation spam F1; first setting wins ties',
                    threshold=THRESHOLD, seed=manifest['seed'], data_version=manifest['data_version'],
                    hashes={s:f['sha256'] for s,f in manifest['files'].items()},
                    environment=dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__, joblib=joblib.__version__))
    (out/'reports/baseline_config.json').write_text(json.dumps(metadata,indent=2))
    path = out/'models/naive_bayes.joblib'
    best.save(path)
    loaded = load_model(path)
    assert np.allclose(best.predict_spam_probability(val.text.tolist()), loaded.predict_spam_probability(val.text.tolist()))
    predict(loaded,val).to_csv(out/'reports/predictions/naive_bayes_val.csv',index=False)
    # Test data is read only after selection and serialization.
    test = read_split(data,'test',manifest)
    assert set(test.email_id).isdisjoint(set(train.email_id)|set(val.email_id))
    pred = predict(loaded,test)
    pred.to_csv(out/'reports/predictions/naive_bayes_test.csv',index=False)
    report = {**metadata, 'evaluated_at':datetime.now(timezone.utc).isoformat(), 'split':'test', **metrics(pred)}
    (out/'reports/metrics/naive_bayes_preliminary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
