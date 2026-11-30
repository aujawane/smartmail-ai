# DistilBERT Checkpoint Handoff

**Project:** SmartMail AI  
**Model:** DistilBERT Email Spam Classifier  
**Owner:** Aditya  
**Recipients:** Srishti (Ablation and Explainability), Luis (Evaluation and Benchmarking)  
**Status:** Trained and verified. Aditya's selected configuration is epoch 1 with threshold 0.5 (see Section 6). Aditya, as integration owner, recorded the model configuration freeze on 29 November 2026 in [`final_model_freeze.md`](final_model_freeze.md). Confirmations from Dion, Srishti, Luis and Eduardo are not yet recorded.

---

## 1. Overview

This document provides the trained DistilBERT checkpoint, setup instructions, reproducibility information, validation results, and known limitations for the SmartMail AI project.

The model was fine tuned on the frozen SpamAssassin email dataset and evaluated on the validation split.

**Key results:**

| Metric | Result |
|---|---|
| Validation accuracy | 98.14% |
| Validation spam F1 | 96.99% |
| Validation spam precision | 96.20% |
| Validation spam recall | 97.79% |
| Selected checkpoint | Epoch 1 |
| Training duration | 1,015.7 seconds (approximately 17 minutes) |
| Hardware | Apple M1, MPS |
| Training examples | 4,731 |
| Validation examples | 592 |

**Important:** All reported performance metrics are from validation data. The held-out test set has not been evaluated. Final testing is reserved for Luis after the model configuration is frozen.

---

## 2. Model Checkpoint

### Download

**[Download the trained DistilBERT checkpoint from Google Drive](https://drive.google.com/file/d/1c1cQft9W5s-ksI4zNVEv4OMkTL0uu6by/view?usp=sharing)**

| Item | Value |
|---|---|
| Archive | `smartmail_distilbert_base_seed42_ep1_2238de2.zip` |
| Archive size | 247,038,279 bytes |
| Selected epoch | 1 |
| Archive SHA256 | `f0077f555a129d2c1f86c167d1f01af3d6be2c14e44c28074c34d1b7187020b8` |
| Model weights SHA256 | `d06e31da082d996fcc258d785b73a5a26f922d20766ac1bcf87c5e47218c63d1` |
| Training code commit | `2238de2` |
| Source branch | `feat/distilbert-aditya` (merged into `main` via PR #2) |
| Dataset version | `44e3694753a6` |

### Checkpoint Directory Structure

After extraction, the checkpoint should be located at:

```text
models/
└── distilbert/
    └── base_seed42/
        ├── model/
        │   ├── model.safetensors
        │   ├── config.json
        │   ├── tokenizer.json
        │   ├── tokenizer_config.json
        │   └── smartmail_config.json
        ├── history.json
        ├── run_metadata.json
        ├── val_predictions.csv
        └── SHA256SUMS
```

**File descriptions:**

| File | Purpose |
|---|---|
| `model/model.safetensors` | Trained model weights |
| `model/config.json` | Transformer model configuration |
| `model/tokenizer.json` | Saved tokenizer |
| `model/tokenizer_config.json` | Tokenizer configuration |
| `model/smartmail_config.json` | SmartMail specific inference settings |
| `history.json` | Training losses and epoch validation metrics |
| `run_metadata.json` | Training command, dataset hashes, versions, device, and Git commit |
| `val_predictions.csv` | Predictions on all 592 validation emails |
| `SHA256SUMS` | Artifact integrity checksums |

---

## 3. Installation and Setup

### 3.1 Requirements

The training environment used:

| Component | Version |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.15.0 |
| Transformers | 5.24.1 |
| Tokenizers | 0.23.3 |
| Safetensors | 0.8.0 |
| Hugging Face Hub | 2.5.0 |
| Pandas | 3.1.1 |
| NumPy | 2.5.5 |

These versions were recorded from the tested training environment. Other operating systems and Google Colab environments have not been independently validated.

### 3.2 Install Dependencies

From your Python environment:

```bash
pip install \
    torch==2.15.0 \
    transformers==5.24.1 \
    tokenizers==0.23.3 \
    safetensors==0.8.0 \
    huggingface_hub==2.5.0 \
    pandas==3.1.1 \
    numpy==2.5.5
```

If a pinned version is unavailable for your platform, coordinate any compatibility changes before updating shared project dependencies.

### 3.3 Download and Extract

1. Download the ZIP from the Google Drive link above.
2. Place the downloaded ZIP in your SmartMail AI repository root.
3. Run the following commands from the repository root:

```bash
# Verify the downloaded archive (compare with the Archive SHA256 above;
# on Linux use: sha256sum <file>)
shasum -a 256 smartmail_distilbert_base_seed42_ep1_2238de2.zip

# Extract; the ZIP already contains the base_seed42/ folder
unzip smartmail_distilbert_base_seed42_ep1_2238de2.zip -d models/distilbert/

# Verify every extracted file; each line must say OK
(cd models/distilbert/base_seed42 && shasum -a 256 -c SHA256SUMS)
```

No internet access is needed once the checkpoint is local.

---

## 4. Load and Predict

Run from the repository root on `main`:

```python
from src.models.distilbert_train import load_model, predict_spam_probability

model = load_model("models/distilbert/base_seed42", device="auto")  # "cpu" | "mps" | "cuda" | "auto"
probs = model.predict_spam_probability(["Subject: ...\nBody: ..."])   # list[float], each in [0, 1]
labels = model.predict_labels(["Subject: ...\nBody: ..."])            # 1 = spam, 0 = legitimate, threshold 0.5

# Contract function (MASTER_PLAN 4.2), cached per model directory:
probs = predict_spam_probability(texts, model_dir="models/distilbert/base_seed42")
```

Input text should match the dataset format, `Subject: <subject>\nBody: <body>`. Emails longer than 256 tokens are truncated and only the beginning is kept. `spam_probability` is softmax output, **not calibrated confidence**.

---

## 5. Training Configuration

`distilbert/distilbert-base-uncased`, pinned to Hugging Face revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Max length 256, learning rate 2e-5, 2 epochs, batch size 8, seed 42, AdamW (weight decay 0.01), 10% linear warmup then linear decay, gradient clipping at 1.0, threshold 0.5. Trained on an Apple M1 (MPS) in 1015.7 s.

```bash
.venv/bin/python -m src.models.distilbert_train --train data/processed/train.csv --val data/processed/val.csv \
    --output models/distilbert/base_seed42 --seed 42 --max-length 256 --epochs 2 --batch-size 8
```

---

## 6. Selected Configuration (Aditya)

| Setting | Value | Basis |
|---|---|---|
| Checkpoint | Epoch 1 of the 2-epoch run above | Highest validation spam F1 (0.9699 vs 0.9695); also the lower validation loss (0.0610 vs 0.0922) |
| Decision threshold | 0.5 | Project default (MASTER_PLAN 4.2); not tuned on validation |

This is Aditya's selection for the DistilBERT side, chosen using validation data only. Aditya recorded the freeze of this configuration, and of the Naive Bayes artifact used for integration, on 29 November 2026 in [`final_model_freeze.md`](final_model_freeze.md). The freeze was recorded on that date, not on the MASTER_PLAN Day 8 milestone. MASTER_PLAN also requires Dion and Srishti to confirm their own settings, and Luis to confirm the evaluation contract, before the held-out evaluation. Those confirmations are tracked in Section 7 of that file and are not yet recorded.

---

## 7. Dataset

SpamAssassin public corpus, data version `44e3694753a6`; the hashes were checked against `data/processed/manifest.json` before training, and the run would have stopped on a mismatch.

| Split | Rows used | Legitimate / spam | SHA256 |
|---|---|---|---|
| train | 4731 of 4731 | 3286 / 1445 | `4a38f3259245d92d1f700b3e22e9d5e742d8a81976e7b5cf83804a72484ae1dd` |
| val | 592 of 592 | 411 / 181 | `d4996759f6bd6c8691fcd455de9f085c437e7fa53034d0220341a73dac9c1c5d` |
| test | not opened | n/a | n/a |

---

## 8. Validation Results (threshold 0.5, spam = positive class)

| Epoch | Train loss | Val loss | Accuracy | Spam precision | Spam recall | Spam F1 | False positive rate | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|
| **1 (selected)** | 0.1609 | 0.0610 | 0.9814 | 0.9620 | 0.9779 | 0.9699 | 0.0170 | 404 / 7 / 4 / 177 |
| 2 (not saved) | 0.0357 | 0.0922 | 0.9814 | 0.9722 | 0.9669 | 0.9695 | 0.0122 | 406 / 5 / 6 / 175 |

The F1 difference between epochs is roughly one email. These are **validation** numbers used for checkpoint selection, not held-out results.

Reload checks: a fresh process reproduces all 592 saved validation probabilities exactly on MPS, and within 2.9e-6 on CPU, with no label changes. A copy extracted from the archive passes `SHA256SUMS` and loads correctly.

---

## 9. Known Limitations

1. **Truncation:** 59.4% of training and 57.9% of validation emails exceed 256 tokens, and only the start is kept. The rate is similar for spam and legitimate mail.
2. **Short emails:** on validation, emails under 400 characters have a 3.4% error rate (3 of 88, all false positives), versus 1.6% for longer emails. Short, casual synthetic emails ("Want to grab lunch at noon?") score above 0.99 spam. Treat demo predictions on short modern emails with caution.
3. **Dataset age and domain:** the SpamAssassin data is from 2002 to 2005 and may not represent current email.
4. **Small evidence base:** 592 validation emails and a single seed; differences of a few emails are within noise.
5. **Threshold:** 0.5 is the default and has not been tuned on validation.
6. **Nondeterminism:** GPU kernels are not bitwise deterministic; CPU and MPS probabilities differ by up to about 3e-6.
7. **Overfitting signal:** epoch 2 validation loss rose while training loss fell.

---

## 10. Notes for Recipients

- **Srishti:** use validation data only for ablations and perturbation analysis. Ask Aditya for additional runs instead of editing `distilbert_train.py`.
- **Luis:** `val_predictions.csv` follows the shared prediction format and can exercise your validators now. Final test evaluation waits for the teammate confirmations listed in [`final_model_freeze.md`](final_model_freeze.md). Only then is `reports/predictions/official/distilbert_test.csv` produced (see [`evaluation_runbook.md`](evaluation_runbook.md)).