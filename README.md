# Symantic Textual Analysis

A comprehensive study of **Siamese neural architectures** for semantic textual similarity, benchmarking four progressively complex models on the [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) dataset.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models](#models)
  - [Model 1 — Siamese BERT (Contrastive Loss)](#model-1--siamese-bert-contrastive-loss)
  - [Model 2 — BERT + BiGRU + CNN + Multi-Pooling](#model-2--bert--bigru--cnn--multi-pooling)
  - [Model 3 — BERT + CNN + BiGRU + Additive Attention](#model-3--bert--cnn--bigru--additive-attention)
  - [Model 4 — BERT + CNN + BiGRU + Multi-Head Attention](#model-4--bert--cnn--bigru--multi-head-attention)
- [Architecture Comparison](#architecture-comparison)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [Results](#results)
- [License](#license)

---

## Overview

Given a pair of questions, the task is to determine whether they are **semantically equivalent** (i.e., duplicate). This project explores four deep learning architectures — all built on top of **BERT (frozen)** embeddings — and evaluates them using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

All experiments were conducted on **Google Colab** with GPU acceleration.

---

## Dataset

| Property | Value |
|---|---|
| **Source** | [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) |
| **Total Rows** | ~404,290 question pairs |
| **Subset Used** | 100k–150k (balanced 50/50 per class) |
| **Split Ratio** | 80 : 10 : 10 (Train / Validation / Test) |
| **Labels** | `0` — Not Duplicate, `1` — Duplicate |

---

## Models

### Model 1 — Siamese BERT (Contrastive Loss)

> **Notebook:** `nlp_1.ipynb`

A classic Siamese network using BERT's `[CLS]` pooler output with cosine-distance-based contrastive loss.

```
Input Questions (Q1, Q2)
        │
   BERT (full — fine-tuned)     ← pooler_output (768-d)
        │
   FC Layers (768 → 512 → 256) ← per-question embedding
        │
   Cosine Similarity
        │
   Contrastive Loss (margin=1.0)
```

| Hyperparameter | Value |
|---|---|
| BERT | `bert-base-uncased` (fine-tuned) |
| Subset Size | 100,000 |
| Epochs | 4 |
| Learning Rate | 2e-5 |
| Batch Size | 32 |
| Optimizer | AdamW + Linear Warmup |
| Loss | Contrastive Loss (margin = 1.0) |

---

### Model 2 — BERT + BiGRU + CNN + Multi-Pooling

> **Notebook:** `nlp_2.ipynb`

An enhanced Siamese architecture that passes **frozen BERT** token embeddings through a BiGRU encoder, followed by CNN refinement, and aggregates using multi-pooling (max + mean).

```
Input Questions (Q1, Q2)
        │
   BERT (frozen)              ← token embeddings (B, L, 768)
        │
   BiGRU Encoder              ← contextual sequences (B, L, 512)
        │
   CNN Refinement             ← multi-kernel local features (B, L, 512)
        │
   Multi-Pooling (Max + Mean) ← fixed-length embedding (1024-d)
        │
   Siamese Combination        ← [e1, e2, |e1−e2|, e1*e2]
        │
   MLP Classifier → Sigmoid
```

| Hyperparameter | Value |
|---|---|
| BERT | `bert-base-uncased` (frozen) |
| Subset Size | 100,000 |
| GRU Hidden Dim | 256, 2 layers |
| CNN Kernels | [3, 5], 256 channels |
| Pooling | Max + Mean |
| Epochs | 5 |
| Learning Rate | 2e-5 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Loss | BCEWithLogitsLoss |

---

### Model 3 — BERT + CNN + BiGRU + Additive Attention

> **Notebook:** `bert_cnn_bigru_additve_attention_v2.ipynb`

A Siamese model following a professor's reference architecture: frozen BERT embeddings are passed through **multi-kernel CNN** for local feature extraction, then **BiGRU** for sequential modeling, and finally **Additive (Bahdanau) Attention** to produce a weighted context vector.

```
Input Questions (Q1, Q2)
        │
   BERT (frozen)            ← token embeddings Y (B, L, 768)
        │
   CNN Layer                ← multi-kernel features → P (B, L, 384)
        │
   BiGRU Layer              ← contextual representation H (B, L, 256)
        │
   Additive Attention       ← weighted context vector Y' (B, 256)
        │
   Siamese Combination      ← [e1, e2, |e1−e2|, e1*e2]
        │
   MLP Classifier → Sigmoid
```

| Hyperparameter | Value |
|---|---|
| BERT | `bert-base-uncased` (frozen) |
| Subset Size | 100,000 |
| CNN Kernels | [2, 3, 4], 128 channels |
| GRU Hidden Dim | 128, 2 layers |
| Attention | Additive (Bahdanau) |
| Epochs | 20 (early stopping, patience = 2) |
| Learning Rate | 1e-3 |
| Batch Size | 32 |
| Optimizer | AdamW (weight decay = 1e-4) |
| Loss | BCEWithLogitsLoss |
| Gradient Clipping | 1.0 |

---

### Model 4 — BERT + CNN + BiGRU + Multi-Head Attention

> **Notebook:** `bert_cnn_bigru_mha.ipynb`

The most advanced variant, replacing Additive Attention with **Multi-Head Attention (4 heads)** for richer, parallel attention over the BiGRU output. Uses a larger subset (150k) and a learnable query token.

```
Input Questions (Q1, Q2)
        │
   BERT (frozen)                  ← token embeddings (B, L, 768)
        │
   CNN Layer                      ← multi-kernel features → P (B, L, 384)
        │
   BiGRU Layer                    ← contextual representation H (B, L, 256)
        │
   Multi-Head Attention (4 heads) ← context vector Y (B, 256)
        │
   Siamese Combination            ← [e1, e2, |e1−e2|, e1*e2]
        │
   MLP Classifier → Sigmoid
```

| Hyperparameter | Value |
|---|---|
| BERT | `bert-base-uncased` (frozen) |
| Subset Size | 150,000 |
| CNN Kernels | [2, 3, 4], 128 channels |
| CNN Dropout | 0.4 |
| GRU Hidden Dim | 128, 2 layers |
| GRU Dropout | 0.4 |
| Attention | Multi-Head (4 heads, 64 dims/head) |
| Epochs | 20 (early stopping, patience = 4) |
| Learning Rate | 3e-4 |
| Batch Size | 32 |
| Optimizer | AdamW (weight decay = 1e-4) |
| Loss | BCEWithLogitsLoss |
| Gradient Clipping | 1.0 |

---

## Architecture Comparison

| Feature | Model 1 | Model 2 | Model 3 | Model 4 |
|---|---|---|---|---|
| **Notebook** | `nlp_1.ipynb` | `nlp_2.ipynb` | `bert_cnn_bigru_additve_attention_v2.ipynb` | `bert_cnn_bigru_mha.ipynb` |
| **BERT** | Fine-tuned | Frozen | Frozen | Frozen |
| **Feature Extraction** | — | BiGRU → CNN | CNN → BiGRU | CNN → BiGRU |
| **Sequence Aggregation** | CLS pooling | Max + Mean pooling | Additive Attention | Multi-Head Attention (4h) |
| **Loss Function** | Contrastive | BCE with Logits | BCE with Logits | BCE with Logits |
| **Siamese Combination** | Cosine similarity | [e1, e2, \|diff\|, prod] | [e1, e2, \|diff\|, prod] | [e1, e2, \|diff\|, prod] |
| **Subset Size** | 100k | 100k | 100k | 150k |
| **Checkpointing** | Best val accuracy | Best val F1 | Best val F1 + resume | Best val F1 + resume |
| **Early Stopping** | — | — | Yes (patience=2) | Yes (patience=4) |

---

## Project Structure

```
├── nlp_1.ipynb                                 # Model 1: Siamese BERT + Contrastive Loss
├── nlp_2.ipynb                                 # Model 2: BERT + BiGRU + CNN + Multi-Pooling
├── bert_cnn_bigru_additve_attention_v2.ipynb    # Model 3: BERT + CNN + BiGRU + Additive Attention
├── bert_cnn_bigru_mha.ipynb                     # Model 4: BERT + CNN + BiGRU + Multi-Head Attention
└── README.md
```

---

## Requirements

```
torch >= 2.0
transformers >= 4.36.0
scikit-learn
pandas
numpy
tqdm
matplotlib
```

All notebooks are designed to run on **Google Colab** (GPU runtime recommended). The dataset (`data.csv`) should be placed in Google Drive.

---

## Usage

1. **Upload the dataset** to your Google Drive at the path specified in each notebook's `Config` class (default: `/content/drive/MyDrive/data.csv`).

2. **Open a notebook** in Google Colab and select a **GPU runtime**.

3. **Run all cells** sequentially. Each notebook handles:
   - Dependency installation
   - Data loading & balanced subset creation
   - Train / Validation / Test split (80/10/10)
   - Model definition & training with checkpointing
   - Training curve visualization (loss, accuracy, F1, AUC)
   - Final test set evaluation with metrics
   - Confusion matrix generation
   - Interactive inference on custom question pairs

4. **Inference example** (Models 3 & 4):
   ```python
   pred, prob, cos_sim = predict_pair(
       "How do I learn Python?",
       "What's the best way to learn Python?"
   )
   # pred = 1 (DUPLICATE), prob = 0.95, cos_sim = 0.98
   ```

---

## Results

All models are evaluated on a held-out test set (10% of the balanced subset) using the following metrics:

| Metric | Description |
|---|---|
| **Accuracy** | Overall correct predictions |
| **Precision** | True positives / (True positives + False positives) |
| **Recall** | True positives / (True positives + False negatives) |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **ROC-AUC** | Area under the ROC curve (Models 2–4) |

Each notebook generates:
- **Training curves** — Loss, Accuracy, F1, and AUC per epoch
- **Confusion matrix** — Visual breakdown of predictions on the test set
- **Demo predictions** — Interactive inference on sample question pairs

---

## Key Takeaways

- **Model 1** demonstrates a simple yet competitive baseline using full BERT fine-tuning with contrastive learning.
- **Model 2** introduces the frozen-BERT + task-layer paradigm with BiGRU and CNN, significantly reducing trainable parameters.
- **Model 3** adds Additive Attention for interpretable, learned aggregation over the sequential output.
- **Model 4** scales to Multi-Head Attention, enabling richer parallel attention patterns and improved generalization with a larger subset.

---

## License

This project is for academic/educational purposes. The Quora Question Pairs dataset is subject to Quora's [terms of use](https://www.quora.com/about/tos).
