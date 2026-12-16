# Issue Pilot: GitHub Issue Sequence Classification (Basic RNN vs LSTM from Scratch)

**Full Name:** Muhammad Alber  
**Student ID:** su92-bscsm-f23-353  
**Section:** BSCS-7A

[![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c?logo=pytorch)](notebooks/train_rnn_vs_lstm_kaggle.ipynb)
[![Next.js](https://img.shields.io/badge/Next.js-Vercel%20Demo-000000?logo=nextdotjs)](https://issuepilot-six.vercel.app)
[![ONNX Runtime Web](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-005ced)](https://issuepilot-six.vercel.app)
[![Release v1.0.0](https://img.shields.io/badge/Model%20Weights-Release%20v1.0.0-2da44e?logo=github)](https://github.com/M-codeR-UMER/issue-pilot/releases/tag/v1.0.0)
[![Dataset](https://img.shields.io/badge/Dataset-Self%20Collected%20via%20gh-24292e)](https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data)

**Issue Pilot** is an end to end Deep Learning sequence classification project that predicts the software engineering category of GitHub repository issues (title + body token sequences). It compares a **Basic RNN (`nn.RNN`)** and an **LSTM (`nn.LSTM`)** trained **entirely from scratch** in PyTorch on a self collected dataset of labeled GitHub issues, and deploys both trained models directly in the browser via **ONNX Runtime Web** on **Vercel**.

---

## Project Links

| Deliverable | Link |
|---|---|
| Live Interactive Demo (Vercel) | https://issuepilot-six.vercel.app |
| GitHub Repository | https://github.com/M-codeR-UMER/issue-pilot |
| GitHub Releases (Model Weights `v1.0.0`) | https://github.com/M-codeR-UMER/issue-pilot/releases/tag/v1.0.0 |
| Kaggle GPU Training Notebook | https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch |
| Kaggle Dataset | https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data |
| Technical Report (Word `.docx`) | [docs/Issue_Pilot_Technical_Report.docx](docs/Issue_Pilot_Technical_Report.docx) |
| Presentation Slides (PowerPoint) | [docs/Issue_Pilot_Presentation.pptx](docs/Issue_Pilot_Presentation.pptx) |
| Demo Walkthrough Video (YouTube) | https://youtu.be/cDBJT4Rz_9g |

---

## Key Integrity Principles

1. **Trained From Scratch Only:** Both `BasicRNNClassifier` (`nn.RNN`) and `LSTMClassifier` (`nn.LSTM`) use random weight initialization (Xavier input weights, orthogonal recurrent weights) and a custom word level vocabulary with `nn.Embedding` learned from scratch. Zero pretrained transformers or pretrained word embeddings are used.
2. **Self Collected Real World Dataset:** Issues are fetched directly from public repositories using the authenticated GitHub CLI (`gh api`), filtering out pull requests, normalizing UTF 8 text, replacing code blocks with `<CODE>` and URLs with `<URL>`, and stripping label leaking title prefixes (`BUG:`, `DOC:`, `[Feature]`).
3. **Identical Controlled Comparison:** A single stratified `70% / 15% / 15%` split (random seed `42`) is saved to `data/processed/{train,val,test}.csv`. The vocabulary (`min_freq=2`, `max_vocab_size=20000`) is fitted strictly on `train.csv` to eliminate data leakage. Both models share identical hyperparameters, optimizer, LR schedule, gradient clipping, class weights, and training budget.
4. **No Fabricated Numbers:** All metrics, plots, weights, and ONNX graphs come strictly from the Kaggle GPU run synced via `scripts/sync_kaggle_outputs.py`.

---

## Repository Structure

```text
issue-pilot/
├── data/
│   ├── raw/                             # Raw fetched GitHub JSON/CSV per repository (gitignored)
│   ├── processed/                       # train.csv, val.csv, test.csv, dataset_stats.json
│   ├── DATA_CARD.md                     # Auto generated dataset card & cleaning documentation
│   └── KAGGLE_DATASET_CARD.md           # Complete Kaggle Dataset metadata & schema guide
├── scripts/
│   ├── label_mapping.py                 # Deterministic raw label -> canonical category rules
│   ├── text_preprocessing.py            # Shared UTF-8 text cleaning & word tokenizer
│   ├── collect_issues.py                # Paginated GitHub CLI issue collector
│   ├── prepare_dataset.py               # Cleaning, deduplication, stratified 70/15/15 split
│   ├── sync_kaggle_outputs.py           # Syncs Kaggle artifacts into models/, results/, web/
│   └── build_technical_report.py        # Builds docs/Issue_Pilot_Technical_Report.docx via python-docx
├── notebooks/
│   └── train_rnn_vs_lstm_kaggle.ipynb   # Self contained Kaggle GPU training & ONNX export
├── models/                              # Trained PyTorch weights (.pt), ONNX (.onnx), vocab.json
├── results/                             # Test metrics, training history, predictions, plots/
├── web/                                 # Next.js (App Router + Tailwind + onnxruntime-web) demo
├── docs/
│   ├── Issue_Pilot_Technical_Report.docx # Complete 8 part technical report (Microsoft Word)
│   ├── report.md                        # Markdown technical report
│   ├── Issue_Pilot_Presentation.pptx    # Narrated YouTube slide deck (PowerPoint)
│   ├── slides.md                        # Markdown source for the PowerPoint slides
│   └── presentation_script.md           # 5 minute narrated walkthrough script
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Dataset Overview

* **Source Repositories (10):** `fastapi/fastapi` (`318`), `fastapi/sqlmodel` (`162`), `matplotlib/matplotlib` (`524`), `microsoft/vscode` (`471`), `numpy/numpy` (`464`), `pandas-dev/pandas` (`583`), `pydantic/pydantic` (`311`), `pytest-dev/pytest` (`579`), `python-poetry/poetry` (`352`), `scikit-learn/scikit-learn` (`422`).
* **Total Cleaned Dataset:** **`4,186`** labeled GitHub issues (from `4,210` raw collected issues; `0` rare class warnings) stratified `70% / 15% / 15%` (seed `42`) into **`2,928` train / `629` validation / `629` test**.
* **Canonical Categories (7):** `Bug Report` (`898`), `Question / Support` (`842`), `Feature Request` (`659`), `Documentation` (`497`), `Performance` (`457`), `Testing` (`450`), `Enhancement` (`383`).
* **Vocabulary (Train Only, `min_freq=2`):** `11,478` tokens (`4.75%` test OOV rate); issue token lengths average `175.38` (median `124.0`, 95th percentile `472.25`, `19.23%` longer than `256` tokens).
* **Full Documentation:** See [data/DATA_CARD.md](data/DATA_CARD.md) and [data/processed/dataset_stats.json](data/processed/dataset_stats.json).

---

## Model Architectures (Strict Parity)

Both models consume padded token ID sequences (`max_seq_len=256`) alongside true sequence lengths passed through `pack_padded_sequence` so `<PAD>` tokens never corrupt hidden states:

| Component | Basic RNN (`BasicRNNClassifier`) | LSTM (`LSTMClassifier`) |
|---|---|---|
| Embedding | `nn.Embedding(vocab_size, 128, padding_idx=0)` | `nn.Embedding(vocab_size, 128, padding_idx=0)` |
| Recurrent Core | `nn.RNN(128, 128, num_layers=2, nonlinearity="tanh", dropout=0.3)` | `nn.LSTM(128, 128, num_layers=2, dropout=0.3)` |
| Sequence Pooling | Last valid top layer hidden state $h_T$ | Last valid top layer hidden state $h_T$ |
| Classifier Head | `nn.Dropout(0.3)` -> `nn.Linear(128, num_classes)` | `nn.Dropout(0.3)` -> `nn.Linear(128, num_classes)` |
| Loss Function | Class weighted `CrossEntropyLoss` | Class weighted `CrossEntropyLoss` |
| Optimizer & Clip | `AdamW(lr=1e-3, weight_decay=1e-2)`, `max_norm=1.0` | `AdamW(lr=1e-3, weight_decay=1e-2)`, `max_norm=1.0` |
| LR Schedule | `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` | `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` |
| Model Selection | Best Validation Macro F1 checkpoint | Best Validation Macro F1 checkpoint |

---

## Held Out Test Results (Kaggle Tesla T4 GPU)

Both models were trained from scratch on identical splits (`2,928` train / `629` val / `629` test, `11,478` token vocabulary) on a **Kaggle Tesla T4 GPU** (`PyTorch 2.11.0+cu130`). All numbers below come directly from [results/metrics_comparison.json](results/metrics_comparison.json).

### Overall Comparison

| Metric | Basic RNN | LSTM | Delta (LSTM vs RNN) |
|---|---:|---:|---:|
| **Test Macro F1 (Primary)** | **30.75%** | **50.65%** | **+19.90 pts** |
| **Test Weighted F1** | 34.77% | **52.29%** | +17.52 pts |
| **Test Accuracy** | 35.45% | **52.46%** | +17.01 pts |
| **Test Macro Precision** | 30.90% | **51.86%** | +20.95 pts |
| **Test Macro Recall** | 30.93% | **50.21%** | +19.28 pts |
| **Best Val Macro F1** | 33.28% | **51.23%** | +17.95 pts |
| **Best Epoch (of 25)** | 12 | 12 | 0 |
| **GPU Training Time** | 33.7 s | 33.2 s | 0.5 s faster |
| **Trainable Parameters** | 1,536,135 | 1,734,279 | +198,144 (+12.9%) |
| **ONNX Size / Agreement (64 test)** | 6.15 MB / 100.0% | 6.94 MB / 100.0% | Exact match |
| **ONNX Max Abs Logit Diff** | `2.86e-06` | `3.19e-06` | Verified |

### Per Class Test F1 Score

| Category | Test Support | Basic RNN F1 | LSTM F1 | F1 Gain |
|---|---:|---:|---:|---:|
| Bug Report | 135 | 49.51% | **55.78%** | +6.27 pts |
| Feature Request | 99 | 33.66% | **52.25%** | +18.59 pts |
| Enhancement | 57 | 13.21% | **29.36%** | +16.15 pts |
| Documentation | 75 | 28.38% | **62.25%** | +33.87 pts |
| Question / Support | 126 | 48.33% | **56.17%** | +7.84 pts |
| Performance | 69 | 12.70% | **50.00%** | **+37.30 pts** |
| Testing | 68 | 29.46% | **48.74%** | +19.28 pts |

### Sequence Length Breakdown (Test Set)

| Length Bucket | Test n | Basic RNN Acc / Macro F1 | LSTM Acc / Macro F1 | Macro F1 Gain |
|---|---:|---:|---:|---:|
| Short ($\le 64$ tokens) | 133 | 35.34% / 32.98% | **53.38% / 51.17%** | +18.19 pts |
| Medium (`65` to `128`) | 199 | 41.71% / 34.36% | **54.27% / 48.45%** | +14.10 pts |
| Long (`129` to `256`) | 180 | 36.67% / 28.92% | **59.44% / 54.34%** | **+25.42 pts** |
| Very long (`> 256`, truncated) | 117 | 23.08% / 15.61% | **37.61% / 33.77%** | +18.15 pts |

### Final Verdict & Key Findings

> **Winner: 2 Layer LSTM (`nn.LSTM`) — Decisive Victory Across Every Metric, Category, and Sequence Length**

| Verdict Dimension | Basic RNN (`nn.RNN`) | LSTM (`nn.LSTM`) | Final Assessment |
|---|---|---|---|
| **Overall Generalization** | `30.75%` Macro F1 / `35.45%` Acc | **`50.65%` Macro F1 / `52.46%` Acc** | **LSTM wins by `+19.90` Macro F1 pts** (`+64.7%` relative gain) |
| **Category Coverage** | Struggles on Performance (`12.7%`) & Enhancement (`13.2%`) | **Wins 7 out of 7 categories** (Documentation `62.3%`, Bug `55.8%`, Performance `50.0%`) | Clear architectural superiority across all classes |
| **Long Context Retention** | Degrades to `28.92%` (Long) & collapses to `15.61%` (Very Long) | **Peaks on Long issues (`54.34%` F1 / `59.44%` Acc)** | Direct empirical proof of gated cell highway overcoming vanishing gradients |
| **Head to Head Test Wins** | `56` solo wins (`8.9%`) | **`163` solo wins (`25.9%`)** | **2.91x more solo wins** (`167` both correct, `243` both wrong) |
| **Efficiency & Cost** | `1.54M` params, `33.7 s` GPU, `6.15 MB` ONNX | `1.73M` params (`+12.9%`), `33.2 s` GPU, `6.94 MB` ONNX | Virtually identical training time and browser footprint for a massive accuracy leap |
| **Production Browser Parity** | `100.0%` argmax agreement (`2.86e-06` diff) | `100.0%` argmax agreement (`3.19e-06` diff) | Exact PyTorch to WebAssembly ONNX fidelity verified on `64` held out issues |

**Where Each Model Performed Well vs Struggled:**
* **LSTM excels on long, multi paragraph technical issues** where critical intent in the opening title must be preserved across 150 to 256 tokens of reproduction steps or logs (for example `matplotlib/matplotlib#17674`, where Basic RNN falls for recency bias on a closing docs mention and predicts `Documentation`, while LSTM preserves the slow runtime signal and predicts `Performance` at `88.5%`).
* **Basic RNN stays competitive only on short, keyword driven tickets** (`<= 64` tokens, such as `numpy/numpy#33545`), where simple lexical cues appear close to the sequence end.
* **Shared Hard Ceiling (`243` both wrong):** Both architectures struggle most on **Enhancement vs Feature Request** (`29.8%` confusion) and real world maintainer label noise (for example `fastapi/sqlmodel#399`, titled *"a very terribale bug"* yet labeled `question` by maintainers), as well as issues truncated past `256` tokens (`19.23%` of the corpus).

**Visual Artifacts:** [loss_curves.png](results/plots/loss_curves.png) | [f1_curves.png](results/plots/f1_curves.png) | [confusion_matrices.png](results/plots/confusion_matrices.png) | [length_performance.png](results/plots/length_performance.png) | Full writeup in [Issue_Pilot_Technical_Report.docx](docs/Issue_Pilot_Technical_Report.docx).

---

## Step by Step Reproduction

### 1. Local Environment & Dataset Collection

```bash
# Install Python dependencies
pip install -r requirements.txt

# Confirm GitHub CLI authentication
gh auth status

# Full dataset collection (targets ~4,000 to 6,000 raw labeled issues across 10 repos)
python scripts/collect_issues.py --limit-per-repo 600 --max-per-label 250

# Clean, deduplicate, map labels, and build identical stratified 70/15/15 splits (seed 42)
python scripts/prepare_dataset.py --min-samples-per-class 50
```

### 2. GPU Training on Kaggle

1. Upload `data/processed/train.csv`, `data/processed/val.csv`, and `data/processed/test.csv` to Kaggle as a dataset named `issue-pilot-dataset`.
2. Upload `notebooks/train_rnn_vs_lstm_kaggle.ipynb` as a Kaggle Notebook and attach `issue-pilot-dataset`.
3. Enable **Accelerator -> GPU T4 x2** (or **P100**) and **Internet -> On** (to install `onnx` and `onnxruntime` if needed).
4. Click **Save Version -> Save & Run All**.
5. Download `kaggle_outputs.zip` from the notebook Output tab into the `issue-pilot/` root directory.

### 3. Sync Kaggle Outputs Locally

```bash
python scripts/sync_kaggle_outputs.py
```

This unpacks `kaggle_outputs.zip` and copies weights into `models/`, metrics and plots into `results/`, and ONNX graphs + JSON artifacts into `web/public/artifacts/`.

### 4. Run & Deploy the Vercel Web App

```bash
cd web
npm install
npm run dev      # Local preview at http://localhost:3000
npm run build    # Production build verification
```

To deploy on **Vercel**, import the GitHub repository and set the **Root Directory** to `web`. No environment variables or paid API keys are required because inference runs 100% client side inside the browser via `onnxruntime-web`.
