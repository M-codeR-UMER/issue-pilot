# Kaggle Dataset Card: Issue Pilot GitHub Issues Dataset

**Kaggle Dataset URL:** https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data  
**Author:** Muhammad Alber (`su92-bscsm-f23-353`, BSCS-7A)  
**Companion Repository:** https://github.com/M-codeR-UMER/issue-pilot  
**Companion Training Notebook:** https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch  
**Live Browser Demo (Vercel):** https://issuepilot-six.vercel.app

Copy and paste the exact metadata blocks below into your Kaggle Dataset **About** and **Settings** tabs to reach a **10.0 / 10.0 Kaggle Usability Score**.

---

## 1. Kaggle Metadata Fields (Copy Paste Directly)

* **Title:** `Issue Pilot: Multi-Class GitHub Issues Sequence Dataset`
* **Subtitle (<= 80 chars):** `4,186 cleaned, 7-class GitHub issues from 10 OSS repos with 70/15/15 splits`
* **Tags (select up to 5 on Kaggle):** `nlp`, `text`, `deep learning`, `classification`, `software` (or `github`)
* **License:** `CC0: Public Domain` (or `MIT` for derived metadata/code; original issue texts belong to their respective open source repository authors under GitHub public content terms)
* **Expected Update Frequency:** `Never (Fixed Benchmark Snapshot — Seed 42)`
* **Provenance / Sources:** `Self-collected via authenticated GitHub CLI (gh api) from 10 active public open-source repositories (FastAPI, SQLModel, Matplotlib, VS Code, NumPy, pandas, Pydantic, pytest, Poetry, scikit-learn) in December 2026.`
* **Collection Methodology:** `Label-targeted GitHub Search API collection (is:issue) excluding pull requests, deterministic regex normalization into 7 canonical categories with priority conflict resolution, UTF-8 NFKC text cleaning (<CODE>/<URL> placeholders, HTML comment/checkbox removal, label-leaking title prefix stripping), exact-text deduplication, and stratified 70/15/15 splitting (seed 42).`
* **Cover Image Suggestion:** Upload `results/plots/length_performance.png` or a screenshot of `https://issuepilot-six.vercel.app` as the Kaggle dataset banner image.

---

## 2. Kaggle About Description (Copy Paste into Kaggle Markdown Editor)

### Context & Motivation
Open source repositories receive hundreds of newly opened GitHub issues every week spanning bugs, feature proposals, enhancements, documentation gaps, usage questions, performance regressions, and testing failures. **Issue Pilot** provides a clean, real world, multi class **sequence classification** benchmark built specifically for comparing neural sequence models (such as Basic RNNs and LSTMs trained from scratch) on realistic variable length software engineering text.

Unlike noisy raw scrapes or synthetic datasets, every issue in this dataset is human labeled by repository maintainers, cleaned deterministically to remove markdown noise and label leaking title prefixes (`BUG:`, `DOC:`, `[Feature]`), deduplicated, and pre split with fixed random seed `42` so experiments are 100% reproducible.

### Files Included

| File | Rows | Split Share | Purpose |
|---|---:|---:|---|
| `train.csv` | `2,928` | `70.0%` | Model training and vocabulary fitting (fit vocab on `train.csv` ONLY to prevent leakage) |
| `val.csv` | `629` | `15.0%` | Hyperparameter tuning, learning rate scheduling, and best checkpoint selection |
| `test.csv` | `629` | `15.0%` | Final held out evaluation and sequence length bucket analysis |
| `dataset_stats.json` | — | — | Machine readable summary of class counts, token lengths, per repo stats, and cleaning rules |

### Column Dictionary (Copy into Kaggle File Column Descriptions)

| Column | Type | Description |
|---|---|---|
| `id` | `string` | Unique issue identifier formatted as `<owner>/<repo>#<number>` (e.g., `pandas-dev/pandas#73064`) |
| `repo` | `string` | Source GitHub repository (`owner/name`) |
| `number` | `integer` | GitHub issue number within the source repository |
| `title` | `string` | Original GitHub issue title before prefix stripping (preserved for human inspection) |
| `body_clean` | `string` | Cleaned issue body (UTF-8 NFKC, fenced code replaced with `<CODE>`, URLs replaced with `<URL>`, HTML comments & template checkboxes removed) |
| `text` | `string` | Primary model input sequence: cleaned title (with label leaking prefixes like `BUG:` / `DOC:` stripped) concatenated with `body_clean` |
| `label` | `string` | Canonical issue category (`Bug Report`, `Feature Request`, `Enhancement`, `Documentation`, `Question / Support`, `Performance`, `Testing`) |
| `label_id` | `integer` | Contiguous integer class ID (`0` through `6`) aligned identically across train, val, and test |
| `n_tokens` | `integer` | Word level token count of `text` using regex `<code>|<url>|[a-z0-9]+(?:'[a-z]+)?|[?!]` |
| `raw_labels` | `string` | Semicolon separated original GitHub maintainer labels applied to the issue |
| `url` | `string` | Direct public GitHub issue URL for provenance and qualitative error analysis |
| `created_at` | `string` | ISO 8601 UTC timestamp when the issue was opened on GitHub |

### Class Distribution (Stratified 70 / 15 / 15, Seed 42)

| `label_id` | Canonical Category | Train | Val | Test | Total | Mean Tokens | Median Tokens |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Bug Report | 628 | 135 | 135 | **898** | 211.58 | 154.0 |
| `1` | Feature Request | 461 | 99 | 99 | **659** | 181.56 | 134.0 |
| `2` | Enhancement | 269 | 57 | 57 | **383** | 159.53 | 113.0 |
| `3` | Documentation | 347 | 75 | 75 | **497** | 129.81 | 96.0 |
| `4` | Question / Support | 590 | 126 | 126 | **842** | 166.26 | 120.5 |
| `5` | Performance | 319 | 69 | 69 | **457** | 223.11 | 159.0 |
| `6` | Testing | 314 | 68 | 68 | **450** | 126.51 | 75.0 |
| — | **Total** | **2,928** | **629** | **629** | **4,186** | **175.38** | **124.0** |

* `19.23%` of issues exceed `256` tokens (95th percentile `472.25`, max `3,241`), making the dataset ideal for evaluating long range sequence memory and vanishing gradients.

### Source Repositories (10 Public Open Source Projects)

| Repository | Cleaned Issues |
|---|---:|
| `pandas-dev/pandas` | 583 |
| `pytest-dev/pytest` | 579 |
| `matplotlib/matplotlib` | 524 |
| `microsoft/vscode` | 471 |
| `numpy/numpy` | 464 |
| `scikit-learn/scikit-learn` | 422 |
| `python-poetry/poetry` | 352 |
| `fastapi/fastapi` | 318 |
| `pydantic/pydantic` | 311 |
| `fastapi/sqlmodel` | 162 |

### Preprocessing & Data Integrity Controls
1. **Pull Request Exclusion:** Server side `is:issue` query filter plus local drop of any object containing `pull_request`.
2. **Label Normalization & Priority Resolution:** Raw labels are stripped of emojis and type namespaces (`type:`, `kind/`), non category workflow tags (`help wanted`, `good first issue`, `duplicate`, `wontfix`, `stale`) are excluded, `invalid`/`spam` issues are dropped, and `411` multi category issues are resolved via deterministic specificity priority (`Performance > Testing > Documentation > Bug Report > Feature Request > Enhancement > Question / Support`).
3. **Anti Leakage Title Cleaning:** Prefixes such as `BUG:`, `DOC:`, `ENH:`, `[Feature]` are removed from `text` so models cannot cheat with trivial prefix rules.
4. **Compact Signal Preserving Cleaning:** UTF-8 NFKC normalization, HTML comments and template checkboxes removed, fenced code blocks mapped to `<CODE>`, URLs mapped to `<URL>`, inline code backticks unwrapped, and `20` exact text duplicates removed (`4,210` raw -> `4,186` final).

### Baseline Benchmark Results (From Scratch in PyTorch on Tesla T4 GPU)

| Model (From Scratch, 11,478 Train Only Vocab) | Test Macro F1 | Test Weighted F1 | Test Accuracy | Long Issues (`129` to `256` tok) Macro F1 |
|---|---:|---:|---:|---:|
| 2 Layer Basic RNN (`nn.RNN`, `1.54M` params) | `30.75%` | `34.77%` | `35.45%` | `28.92%` |
| 2 Layer LSTM (`nn.LSTM`, `1.73M` params) | **`50.65%`** | **`52.29%`** | **`52.46%`** | **`54.34%`** |

### Quickstart Usage (Python)

```python
import pandas as pd

train_df = pd.read_csv("/kaggle/input/issue-pilot-dataset/train.csv", keep_default_na=False)
val_df   = pd.read_csv("/kaggle/input/issue-pilot-dataset/val.csv", keep_default_na=False)
test_df  = pd.read_csv("/kaggle/input/issue-pilot-dataset/test.csv", keep_default_na=False)

print(train_df.shape, val_df.shape, test_df.shape)
print(train_df["label"].value_counts())
```

### Ethical Considerations & Limitations
* All issues come from public open source GitHub repositories; no private repositories or private personal data were accessed.
* Human maintainer labels contain natural inter repository ambiguity (for example `Enhancement` vs `Feature Request`, or user bug descriptions tagged as `question`), reflecting real world production triage noise.

### Citation

```bibtex
@misc{alber2026issuepilot,
  author       = {Muhammad Alber},
  title        = {Issue Pilot: Multi-Class GitHub Issues Sequence Classification Dataset},
  year         = {2026},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data}}
}
```

---

## 3. Kaggle Usability 10.0 Checklist
- [ ] Add **Subtitle** above
- [ ] Add **4 to 5 Tags** (`nlp`, `deep learning`, `classification`, `text`, `software`)
- [ ] Paste **Description** above into the About tab
- [ ] Upload a **Cover Image** (use `results/plots/length_performance.png` or a clean Vercel screenshot)
- [ ] Fill **Column Descriptions** in the Data Explorer for `train.csv`, `val.csv`, and `test.csv` using the table above
- [ ] Set **License**, **Provenance**, and **Update Frequency** in Settings
- [ ] Link your public Kaggle Notebook (`https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch`) under the Code tab
