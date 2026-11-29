# DistilBERT Checkpoint Handoff

**Project:** SmartMail AI  
**Model:** DistilBERT Email Spam Classifier  
**Owner:** Aditya  
**Recipients:** Srishti (Ablation and Explainability), Luis (Evaluation and Benchmarking)  
**Status:** Trained and verified. Initial checkpoint ready for handoff. Final configuration not yet frozen.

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

**Important:** All reported performance metrics are from validation data. The held out test set has not been evaluated. Final testing is reserved for Luis after the model configuration is frozen.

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
| Source branch | `feat/distilbert-aditya` |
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
# Verify the downloaded archive
shasum -a 256 smartmail_distilbert_base_seed42