# DistilBERT checkpoint handoff: `base_seed42`, epoch 1

**Owner:** Aditya | **For:** Srishti (ablation, explainability), Luis (evaluation, benchmark)
**Status:** initial checkpoint (MASTER_PLAN Day 5 handoff). Configuration is **not frozen**; no test-set results exist.

## Artifact

| Item | Value |
|---|---|
| Archive | `smartmail_distilbert_base_seed42_ep1_2238de2.zip` (247,038,279 bytes) |
| Archive SHA256 | `f0077f555a129d2c1f86c167d1f01af3d6be2c14e44c28074c34d1b7187020b8` |
| Shared storage | [Download checkpoint from Google Drive](https://drive.google.com/file/d/1c1cQft9W5s-ksI4zNVEv4OMkTL0uu6by/view?usp=sharing) |checkpoints/` |
| Unzips to | `base_seed42/` (place under `models/distilbert/`) |
| Weights SHA256 | `model/model.safetensors`: `d06e31da082d996fcc258d785b73a5a26f922d20766ac1bcf87c5e47218c63d1` |
| Training code | `src/models/distilbert_train.py` at commit `2238de2` (branch `feat/distilbert-aditya`) |

Contents of `base_seed42/`:

```text
model/                  weights (safetensors), tokenizer, config.json, smartmail_config.json
run_metadata.json       command, config, versions, device, dataset hashes, git commit
history.json            1184 per-step training losses, per-epoch validation metrics
val_predictions.csv     email_id,label,spam_probability,predicted_label (592 validation rows)
SHA256SUMS              checksums for every file above
```

## Install and verify

Tested with Python 3.12.13 on macOS (MPS) and CPU:

```bash
pip install torch==2.15.0 transformers==5.24.1 tokenizers==0.23.3 safetensors==0.8.0 \
    huggingface_hub==2.5.0 pandas==3.1.1 numpy==2.5.5

shasum -a 256 smartmail_distilbert_base_seed42_ep1_2238de2.zip   # compare with the hash above
unzip smartmail_distilbert_base_seed42_ep1_2238de2.zip -d models/distilbert/
(cd models/distilbert/base_seed42 && shasum -a 256 -c SHA256SUMS)  # every line must say OK
```

Other library versions (for example Colab defaults) are untested. No internet is needed once the checkpoint is local.

## Load and predict

Run from the repository root, with `feat/distilbert-aditya` checked out or merged:

```python
from src.models.distilbert_train import load_model, predict_spam_probability

model = load_model("models/distilbert/base_seed42", device="auto")  # "cpu" | "mps" | "cuda" | "auto"
probs = model.predict_spam_probability(["Subject: ...\nBody: ..."])   # list[float], each in [0, 1]
labels = model.predict_labels(["Subject: ...\nBody: ..."])            # 1 = spam, 0 = legitimate, threshold 0.5

# Contract function (MASTER_PLAN 4.2), cached per model directory:
probs = predict_spam_probability(texts, model_dir="models/distilbert/base_seed42")
```

Input text should match the dataset format, `Subject: <subject>\nBody: <body>`. Emails longer than 256 tokens are truncated and only the beginning is kept. `spam_probability` is softmax output, **not calibrated confidence**.

## Training configuration

`distilbert/distilbert-base-uncased`, pinned to Hugging Face revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Max length 256, learning rate 2e-5, 2 epochs, batch size 8, seed 42, AdamW (weight decay 0.01), 10% linear warmup then linear decay, gradient clipping at 1.0, threshold 0.5. Trained on an Apple M1 (MPS) in 1015.7 s.

```bash
.venv/bin/python -m src.models.distilbert_train --train data/processed/train.csv --val data/processed/val.csv \
    --output models/distilbert/base_seed42 --seed 42 --max-length 256 --epochs 2 --batch-size 8
```

## Dataset

SpamAssassin public corpus, data version `44e3694753a6`; the hashes were checked against `data/processed/manifest.json` before training, and the run would have stopped on a mismatch.

| Split | Rows used | Legitimate / spam | SHA256 |
|---|---|---|---|
| train | 4731 of 4731 | 3286 / 1445 | `4a38f3259245d92d1f700b3e22e9d5e742d8a81976e7b5cf83804a72484ae1dd` |
| val | 592 of 592 | 411 / 181 | `d4996759f6bd6c8691fcd455de9f085c437e7fa53034d0220341a73dac9c1c5d` |
| test | not opened | n/a | n/a |

## Validation results (threshold 0.5, spam = positive class)

| Epoch | Train loss | Val loss | Accuracy | Spam precision | Spam recall | Spam F1 | False positive rate | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|
| **1 (selected)** | 0.1609 | 0.0610 | 0.9814 | 0.9620 | 0.9779 | 0.9699 | 0.0170 | 404 / 7 / 4 / 177 |
| 2 (not saved) | 0.0357 | 0.0922 | 0.9814 | 0.9722 | 0.9669 | 0.9695 | 0.0122 | 406 / 5 / 6 / 175 |

Epoch 1 had the highest validation spam F1 and also the lower validation loss. The F1 difference is roughly one email. These are **validation** numbers used for checkpoint selection, not held-out results.

Reload checks: a fresh process reproduces all 592 saved validation probabilities exactly on MPS, and within 2.9e-6 on CPU, with no label changes. A copy extracted from the archive passes `SHA256SUMS` and loads correctly.

## Known limitations

1. **Truncation:** 59.4% of training and 57.9% of validation emails exceed 256 tokens, and only the start is kept. The rate is similar for spam and legitimate mail.
2. **Short emails:** on validation, emails under 400 characters have a 3.4% error rate (3 of 88, all false positives), versus 1.6% for longer emails. Short, casual synthetic emails ("Want to grab lunch at noon?") score above 0.99 spam. Treat demo predictions on short modern emails with caution.
3. **Dataset age and domain:** the SpamAssassin data is from 2002 to 2005 and may not represent current email.
4. **Small evidence base:** 592 validation emails and a single seed; differences of a few emails are within noise.
5. **Threshold:** 0.5 is the default and has not been tuned on validation yet.
6. **Nondeterminism:** GPU kernels are not bitwise deterministic; CPU and MPS probabilities differ by up to about 3e-6.
7. Epoch 2 validation loss rose while training loss fell, an early sign of overfitting by the second epoch.

## Notes for recipients

- **Srishti:** use validation data only for the ablations (e.g. 1 vs 2 epochs, max length 128/256/512) and the perturbation analysis. Ask Aditya for additional runs instead of editing `distilbert_train.py`.
- **Luis:** `val_predictions.csv` follows the shared prediction format and can exercise your validators now. Final test evaluation waits for the Day 8 configuration freeze; `distilbert_test.csv` will be produced only then.
