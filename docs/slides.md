---
title: "Issue Pilot: Basic RNN vs LSTM for GitHub Issue Classification"
subtitle: "Sequence Classification From Scratch in PyTorch + Client Side ONNX Deployment on Vercel"
author: "Muhammad Alber | su92-bscsm-f23-353 | BSCS-7A"
date: "December 2026"
---

# Problem Statement & Motivation

* Open source repositories (FastAPI, pandas, VS Code, scikit-learn) receive hundreds of new GitHub issues weekly across bugs, features, documentation, support, performance, and testing.
* Manual triage is slow and inconsistent; automated routing is naturally a **multi class sequence classification** task over variable length text (title + body).
* Key Deep Learning research question: under strict **from scratch** parity (no pretrained transformers or pretrained embeddings), how much does an **LSTM** outperform a **Basic RNN** on real software engineering issues, especially on long multi paragraph sequences?

# Project Integrity & Controlled Design

* **100% From Scratch in PyTorch:** Custom word level vocabulary + `nn.Embedding` learned from random initialization (`Xavier` input weights, `orthogonal` recurrent weights).
* **Self Collected Real World Dataset:** `4,210` raw issues fetched via authenticated GitHub CLI (`gh api`) across `10` active open source repositories.
* **Zero Data Leakage:** Single stratified `70% / 15% / 15%` split (fixed seed `42`); vocabulary (`11,478` tokens, `min_freq=2`) fitted strictly on `train.csv`.
* **No Fabricated Numbers:** All metrics, curves, weights, and browser ONNX models come directly from a real **Kaggle Tesla T4 GPU** run.

# Self Collected Dataset & Cleaning Pipeline

* **Collection (`scripts/collect_issues.py`):** GitHub Search API (`is:issue`) excludes pull requests server side + local `pull_request` guard + rate limit pacing across `10` repositories.
* **Deterministic Label Mapping (`scripts/label_mapping.py`):** Normalizes diverse repo tags (`type: bug`, `00 - Bug`, `Usage Question`) into `7` canonical classes, excludes workflow tags (`help wanted`, `good first issue`), and resolves `411` multi category issues by priority.
* **Anti Leakage Cleaning (`scripts/text_preprocessing.py`):**
  * UTF-8 NFKC normalization + HTML comments and template checkboxes removed.
  * Fenced code blocks -> `<CODE>`, URLs -> `<URL>`, inline backticks unwrapped.
  * Label leaking title prefixes (`BUG:`, `DOC:`, `[Feature]`) stripped.
  * Exact text deduplication: `4,210` raw -> **`4,186` cleaned issues** (`2,928` train / `629` val / `629` test).

# Dataset Class & Length Distribution

| Category | Train | Val | Test | Total | Mean Tokens |
|---|---:|---:|---:|---:|---:|
| Bug Report | 628 | 135 | 135 | 898 | 211.6 |
| Question / Support | 590 | 126 | 126 | 842 | 166.3 |
| Feature Request | 461 | 99 | 99 | 659 | 181.6 |
| Documentation | 347 | 75 | 75 | 497 | 129.8 |
| Performance | 319 | 69 | 69 | 457 | 223.1 |
| Testing | 314 | 68 | 68 | 450 | 126.5 |
| Enhancement | 269 | 57 | 57 | 383 | 159.5 |
| **Total / Overall** | **2,928** | **629** | **629** | **4,186** | **175.4 (med 124)** |

# Architecture Comparison: Basic RNN vs LSTM

| Component | Basic RNN (`nn.RNN`) | LSTM (`nn.LSTM`) |
|---|---|---|
| Embedding | `nn.Embedding(11478, 128, pad=0)` | `nn.Embedding(11478, 128, pad=0)` |
| Padding Handling | `pack_padded_sequence` (true length) | `pack_padded_sequence` (true length) |
| Recurrent Encoder | 2 layer `tanh`, hidden `128`, drop `0.3` | 2 layer gated cell, hidden `128`, drop `0.3` |
| Classifier Head | Last valid `h_T` -> `Dropout(0.3)` -> `Linear(128, 7)` | Last valid `h_T` -> `Dropout(0.3)` -> `Linear(128, 7)` |
| Trainable Params | `1,536,135` | `1,734,279` (`+12.9%` total) |
| Optimization | AdamW (`1e-3`), Clip `1.0`, Class Weighted CE | AdamW (`1e-3`), Clip `1.0`, Class Weighted CE |

# Why LSTM Outperforms Basic RNN on Long Issues

* **Basic RNN (`nn.RNN`):** Updates a single hidden state via `h_t = tanh(W_ih * x_t + W_hh * h_(t-1) + b)`.
* **Vanishing Gradient Bottleneck:** Backpropagation through time multiplies gradients repeatedly by `sech^2 * W_hh^T`, causing opening title signals to decay across 150 to 256 token issue bodies.
* **LSTM (`nn.LSTM`):** Introduces forget (`f_t`), input (`i_t`), and output (`o_t`) gates regulating an explicit cell memory highway `c_t = f_t * c_(t-1) + i_t * g_t`.
* **Result:** Gradients flow additively across hundreds of tokens, letting the LSTM combine opening title intent with late body clues.

# Held Out Test Results (Kaggle Tesla T4 GPU)

| Metric (629 Held Out Test Issues) | Basic RNN | LSTM | Gain (LSTM vs RNN) |
|---|---:|---:|---:|
| **Test Macro F1 (Primary)** | **30.75%** | **50.65%** | **+19.90 pts** |
| **Test Weighted F1** | 34.77% | **52.29%** | +17.52 pts |
| **Test Accuracy** | 35.45% | **52.46%** | +17.01 pts |
| **Best Val Macro F1 (Epoch)** | 33.28% (Ep 12) | **51.23% (Ep 12)** | +17.95 pts |
| **Head to Head Solo Wins** | 56 issues | **163 issues** | **2.9x more wins** |
| **ONNX Agreement (64 test)** | 100.0% (`2.86e-6`) | 100.0% (`3.19e-6`) | Exact Parity |

# Training & Validation Loss Curves

![](../results/plots/loss_curves.png)

# Training & Validation Macro F1 Curves

![](../results/plots/f1_curves.png)

# Normalized Test Confusion Matrices

![](../results/plots/confusion_matrices.png)

# Sequence Length Analysis: Proof of Vanishing Gradients

![](../results/plots/length_performance.png)

# Per Class & Qualitative Error Analysis

* **LSTM improves F1 on all 7 categories:** Performance (`12.7% -> 50.0%`, `+37.3` pts), Documentation (`28.4% -> 62.3%`, `+33.9` pts), Testing (`29.5% -> 48.7%`, `+19.3` pts), Feature Request (`33.7% -> 52.3%`, `+18.6` pts).
* **Classic LSTM Long Context Win (`matplotlib/matplotlib#17674`, `212` tokens):** Describes slow `pyplot.savefig` runtime with a closing mention of docs; Basic RNN falls for recency bias (`Documentation 51%`), while LSTM preserves the opening context (`Performance 88%`).
* **Real World Label Noise (`fastapi/sqlmodel#399`):** User titled the ticket *"a very terribale bug"* describing a broken GET route, yet maintainers tagged it `question`; both models predicted `Bug Report` (`RNN 64%`, `LSTM 93%`).

# Live Browser ONNX Demo & Project Links

* **100% Client Side Inference on Vercel:** Both epoch `12` PyTorch checkpoints (`rnn_model.onnx` `6.15 MB`, `lstm_model.onnx` `6.94 MB`) run locally inside the browser via **ONNX Runtime Web (WebAssembly)** with an exact TypeScript port of the Python tokenizer.
* **Live Interactive Demo:** https://issuepilot-six.vercel.app
* **GitHub Repository:** https://github.com/M-codeR-UMER/issue-pilot
* **Kaggle GPU Notebook:** https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch
* **Kaggle Dataset:** https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data
* **Demo Video (YouTube):** https://youtu.be/cDBJT4Rz_9g
* **Author:** Muhammad Alber (`su92-bscsm-f23-353`, BSCS-7A)
