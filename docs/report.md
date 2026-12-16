# Issue Pilot Technical Report: Basic RNN vs LSTM for GitHub Issue Classification

**Full Name:** Muhammad Alber  
**Student ID:** su92-bscsm-f23-353  
**Section:** BSCS-7A  
**Live Demo:** https://issuepilot-six.vercel.app  
**GitHub Repository:** https://github.com/M-codeR-UMER/issue-pilot  
**Model Weights Release (`v1.0.0`):** https://github.com/M-codeR-UMER/issue-pilot/releases/tag/v1.0.0  
**Kaggle Notebook:** https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch  
**Kaggle Dataset:** https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data  
**Demo Video (YouTube):** https://youtu.be/cDBJT4Rz_9g

---

## 1. Problem Formulation & Sequence Modeling Rationale

Modern open source software repositories receive hundreds of newly opened GitHub issues every week spanning bug reports, feature proposals, enhancements, documentation fixes, usage questions, performance regressions, and testing failures. Manual triage is slow and error prone. **Issue Pilot** frames automated GitHub issue triage as a **multi class sequence classification** task: given an ordered sequence of word tokens $x = (x_1, x_2, \dots, x_T)$ formed from an issue's cleaned title and body, predict its canonical software engineering category $y \in \{1, \dots, C\}$.

GitHub issues are natural testbeds for comparing recurrent neural architectures:
* **Variable length structure:** Issues range from brief 25 token questions to 1,000+ token bug reports containing environment descriptions, steps to reproduce, and stack trace contexts.
* **Long range semantic dependencies:** Critical clues (such as "actual behavior vs expected behavior", "regression since v2.1", or "3x slower latency") frequently appear near the end of an issue body, far from the opening title tokens.
* **Controlled architectural comparison:** Training a **Basic RNN** and an **LSTM** from scratch on identical splits and vocabulary directly tests whether LSTM gating mechanisms outperform vanilla recurrent state updates on real software engineering text sequences.

---

## 2. Dataset Collection & Preparation Challenges

All data is self collected directly from active public GitHub repositories via the authenticated GitHub CLI (`gh api`) in `scripts/collect_issues.py` and cleaned deterministically in `scripts/prepare_dataset.py`.

### Key Engineering Challenges & Mitigations

| Challenge | Observed Issue | Implemented Solution |
|---|---|---|
| **Pull Requests Mixed into Issues API** | GitHub's `/issues` endpoint returns pull requests alongside issues, distorting labels and text style. | Queries use GitHub Search API `is:issue` qualifier server side plus a local guard dropping any item containing a `pull_request` key. |
| **API Rate Limits & Pagination** | Unthrottled paging triggers HTTP 403/429 secondary rate limits across large repositories. | Built explicit pacing for the 30 req/min Search API budget, `rate_limit` reset inspection, exponential backoff, and per repository incremental JSON saves (`--resume`). |
| **Label Heterogeneity & Multi Label Noise** | Repositories use inconsistent naming (`type: bug`, `00 - Bug`, `Docs`, `Usage Question`) and workflow tags (`help wanted`, `good first issue`). | Deterministic normalization (`scripts/label_mapping.py`) strips emojis and type namespaces, ignores module/status namespaces, excludes non category workflow tags (such as `help wanted`), and resolves multi category issues via a fixed specificity priority order. |
| **UTF 8 & Windows Encoding Errors** | Real issues contain emojis, zero width characters, and malformed byte sequences that break default Windows `cp1252` file IO. | Enforced `encoding="utf-8"` with `errors="replace"`, Unicode `NFKC` normalization, and regex stripping of control and replacement characters. |
| **Markdown Noise & Vocabulary Explosion** | Raw code blocks, URLs, and HTML template comments inflate vocabulary size with uninformative rare tokens. | Replaced fenced code blocks with `<CODE>`, URLs with `<URL>`, stripped HTML comments and template checkbox boilerplate, and unwrapped inline code backticks. |
| **Label Leakage via Title Prefixes** | Repositories like pandas and numpy enforce title prefixes such as `BUG:`, `DOC:`, or `[Feature]`. | `strip_title_prefix` removes explicit category tags from titles so models must learn genuine semantic sequence cues rather than trivial prefix shortcuts. |
| **Class Imbalance & Leakage Prevention** | Bug reports and questions naturally outnumber performance and testing issues. | Label targeted collection balances raw counts, `--min-samples-per-class` handles rare classes cleanly, splits are stratified `70/15/15` with fixed seed `42`, and the word vocabulary is fitted **strictly on `train.csv`**. |

### Final Dataset Summary

* **Raw Collected Issues:** `4,210` real GitHub issues across `10` active open source repositories (`fastapi/fastapi`, `fastapi/sqlmodel`, `matplotlib/matplotlib`, `microsoft/vscode`, `numpy/numpy`, `pandas-dev/pandas`, `pydantic/pydantic`, `pytest-dev/pytest`, `python-poetry/poetry`, `scikit-learn/scikit-learn`).
* **Total Cleaned Issues:** `4,186` (after dropping `3` invalid/spam issues, `1` short issue, and `20` duplicate texts; `411` multi category issues resolved deterministically by priority; `0` rare class warnings).
* **Splits (Seed 42, Stratified 70/15/15):** Train `2,928` / Validation `629` / Test `629`.
* **Active Classes (7):** Bug Report (`898`), Question / Support (`842`), Feature Request (`659`), Documentation (`497`), Performance (`457`), Testing (`450`), Enhancement (`383`).
* **Token Length (Mean / Median / P95):** `175.38` / `124.0` / `472.25` tokens (`19.23%` longer than `256` tokens).
* **Vocabulary Size (`min_freq=2`, Train Only):** `11,478` tokens (`<PAD>=0`, `<UNK>=1`, test OOV rate `4.753%`).

---

## 3. Architecture Comparison: Basic RNN vs LSTM

Both models are trained completely from scratch in PyTorch with identical embedding dimension ($d_e = 128$), hidden dimension ($d_h = 128$), depth ($L = 2$ stacked layers), dropout ($p = 0.3$), Xavier/orthogonal initialization, `pack_padded_sequence` padding masks, and linear classification head.

### 3.1 Basic RNN (`BasicRNNClassifier`)

At each time step $t$, the Basic RNN updates a single hidden state vector using a hyperbolic tangent activation:

$$h_t = \tanh(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh})$$

During Backpropagation Through Time (BPTT), gradients propagated across $T$ time steps repeatedly multiply by the recurrent weight Jacobian $W_{hh}^\top \operatorname{diag}(1 - h_t^2)$. Because $\operatorname{sech}^2(\cdot) \le 1$, gradients decay exponentially on long GitHub issues (the **vanishing gradient problem**), causing early title tokens to fade by the end of a 200+ token issue body.

### 3.2 Long Short Term Memory (`LSTMClassifier`)

The LSTM introduces a dedicated memory cell $c_t$ regulated by forget ($f_t$), input ($i_t$), and output ($o_t$) gates:

$$f_t = \sigma(W_{if} x_t + W_{hf} h_{t-1} + b_f), \quad i_t = \sigma(W_{ii} x_t + W_{hi} h_{t-1} + b_i)$$
$$\tilde{c}_t = \tanh(W_{ig} x_t + W_{hg} h_{t-1} + b_g), \quad o_t = \sigma(W_{io} x_t + W_{ho} h_{t-1} + b_o)$$
$$c_t = f_t \odot c_t^{\text{prev}} + i_t \odot \tilde{c}_t, \quad h_t = o_t \odot \tanh(c_t)$$

Because $c_t$ updates additively through $f_t \odot c_{t-1}$, gradients flow across hundreds of time steps with minimal attenuation whenever the forget gate remains near $1$, enabling the classifier to preserve issue title intent and combine it with late body evidence.

### 3.3 Parameter & Complexity Comparison

| Architecture Property | Basic RNN | LSTM |
|---|---|---|
| Gates per Cell | 0 (single `tanh` state) | 4 (input, forget, cell candidate, output) |
| Recurrent Cell Parameters (2 layers, $d=128$) | `66,048` | `264,192` ($4\times$ recurrent weights) |
| Total Trainable Parameters (incl. `11,478 x 128` Embedding & `128 x 7` FC) | `1,536,135` | `1,734,279` (`+12.9%` total) |

---

## 4. Training Setup & Challenges

1. **Class Imbalance Weighting:** Standard unweighted cross entropy biases predictions toward majority classes (such as Bug Report). We apply inverse frequency class weights $w_c = N / (C \cdot n_c)$ computed strictly on `train.csv` and select checkpoints by **Validation Macro F1**.
2. **Gradient Instability & Exploding Gradients:** Unbounded recurrent gradients can destabilize early epochs; we apply global gradient norm clipping (`max_norm=1.0`) to both models.
3. **Padding Corruption:** Naive zero padding fed through recurrent cells dilutes the final hidden state with repeated `<PAD>` transitions. Using `pack_padded_sequence` with exact token lengths guarantees `h_n[-1]` extracts the hidden state at each sequence's true final token.
4. **Overfitting on Small Domain Vocabularies:** From scratch word embeddings easily memorize rare tokens. Restricting vocabulary to `min_freq=2`, applying inter layer and head dropout (`0.3`), weight decay (`1e-2`), and `ReduceLROnPlateau` mitigates overfitting.

---

## 5. Experimental Results & Evaluation

Both models were trained for `25` epochs on a **Kaggle Tesla T4 GPU** (`PyTorch 2.11.0+cu130`, fixed seed `42`, batch size `64`, AdamW `lr=1e-3`, `weight_decay=1e-2`, gradient clipping `1.0`, `ReduceLROnPlateau` factor `0.5` patience `2`). Best checkpoints were selected strictly by Validation Macro F1 and evaluated once on the held out test split (`629` issues).

### 5.1 Overall Held Out Test Metrics

| Metric | Basic RNN | LSTM | Difference (LSTM vs RNN) |
|---|---:|---:|---:|
| **Macro F1 (Primary)** | **30.75%** | **50.65%** | **+19.90 pts** |
| **Weighted F1** | 34.77% | **52.29%** | +17.52 pts |
| **Accuracy** | 35.45% | **52.46%** | +17.01 pts |
| **Macro Precision** | 30.90% | **51.86%** | +20.95 pts |
| **Macro Recall** | 30.93% | **50.21%** | +19.28 pts |
| **Best Validation Macro F1** | 33.28% | **51.23%** | +17.95 pts |
| **Best Epoch** | 12 | 12 | 0 |
| **GPU Training Time (25 epochs)** | 33.7 s | 33.2 s | 0.5 s faster |

### 5.2 Training Curve Interpretation

* **Loss Curves (`results/plots/loss_curves.png`):** Both models converge quickly on training loss (Basic RNN drops from `1.925` at epoch 1 to `0.060` at epoch 25; LSTM drops from `1.883` to `0.034`), confirming both networks have sufficient capacity to fit the `2,928` training sequences. However, generalization diverges sharply: Basic RNN validation loss reaches its minimum at **epoch 3 (`1.746`)** and climbs monotonically to `3.468`, whereas LSTM validation loss continues falling until **epoch 5 (`1.490`)** before overfitting gradually (`1.942` at best checkpoint epoch 12, `2.591` at epoch 25).
* **Macro F1 Curves (`results/plots/f1_curves.png`):** Basic RNN validation Macro F1 plateaus early around `31%` to `33%` (peaking at `33.28%` on epoch 12) despite train Macro F1 reaching `98.85%`. LSTM validation Macro F1 climbs steadily from `26.62%` (epoch 1) to `47.44%` (epoch 6) and peaks at **`51.23%`** on epoch 12 immediately after `ReduceLROnPlateau` halves the learning rate to `5e-4`. Checkpointing on validation Macro F1 prevents late epoch overconfidence from degrading held out test generalization (`50.65%` test Macro F1 closely matches `51.23%` validation Macro F1).

### 5.3 Per Class & Sequence Length Analysis

| Category | Support | RNN Prec | RNN Rec | RNN F1 | LSTM Prec | LSTM Rec | LSTM F1 | F1 Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bug Report | 135 | 44.19% | 56.30% | 49.51% | 51.57% | 60.74% | **55.78%** | +6.27 pts |
| Feature Request | 99 | 33.01% | 34.34% | 33.66% | 47.15% | 58.59% | **52.25%** | +18.59 pts |
| Enhancement | 57 | 14.29% | 12.28% | 13.21% | 30.77% | 28.07% | **29.36%** | +16.15 pts |
| Documentation | 75 | 28.77% | 28.00% | 28.38% | 61.84% | 62.67% | **62.25%** | +33.87 pts |
| Question / Support | 126 | 50.88% | 46.03% | 48.33% | 60.55% | 52.38% | **56.17%** | +7.84 pts |
| Performance | 69 | 14.04% | 11.59% | 12.70% | 54.24% | 46.38% | **50.00%** | +37.30 pts |
| Testing | 68 | 31.15% | 27.94% | 29.46% | 56.86% | 42.65% | **48.74%** | +19.28 pts |

* **Confusion Matrices (`results/plots/confusion_matrices.png`):**
  * LSTM improves F1 on **every single category**. The largest leaps occur in **Performance** (`+37.30` pts, `12.70% -> 50.00%`) and **Documentation** (`+33.87` pts, `28.38% -> 62.25%`). Notice that Performance has the longest average issue length in the dataset (`223.11` tokens mean, `654.2` p95), where the Basic RNN severely struggles (`11.59%` recall).
  * Across both models, the two most persistent semantic confusions are **Enhancement -> Feature Request** (`29.82%` of true Enhancements are predicted as Feature Request by both RNN and LSTM) and **Question / Support -> Bug Report** (`21.43%` for LSTM, `25.40%` for RNN), along with **Testing -> Bug Report** (`22.06%` for LSTM) because failing tests are frequently described using identical error/traceback language as bug reports.
* **Sequence Length Buckets (`results/plots/length_performance.png`):**

| Length Bucket | Test n | Basic RNN Acc | Basic RNN Macro F1 | LSTM Acc | LSTM Macro F1 | Macro F1 Gain |
|---|---:|---:|---:|---:|---:|---:|
| Short ($\le 64$ tokens) | 133 | 35.34% | 32.98% | **53.38%** | **51.17%** | +18.19 pts |
| Medium (`65` to `128`) | 199 | 41.71% | 34.36% | **54.27%** | **48.45%** | +14.10 pts |
| Long (`129` to `256`) | 180 | 36.67% | 28.92% | **59.44%** | **54.34%** | **+25.42 pts** |
| Very long (`> 256`, truncated) | 117 | 23.08% | 15.61% | **37.61%** | **33.77%** | +18.15 pts |

  This breakdown empirically confirms the vanishing gradient hypothesis: Basic RNN peaks on Medium issues (`34.36%` F1), degrades on Long issues (`28.92%`), and collapses on Very Long issues (`15.61%`, nearly random chance for 7 classes). In contrast, **LSTM achieves its strongest results on Long issues (`129` to `256` tokens: `59.44%` accuracy and `54.34%` Macro F1)**, turning longer context into higher accuracy rather than forgetting the opening title.

### 5.4 Qualitative Error Analysis

Across the `629` held out test issues (`results/example_predictions.json`), **Both Correct** accounts for `167` issues (`26.6%`), **LSTM Correct & RNN Wrong** accounts for **`163` issues (`25.9%`)**, **RNN Correct & LSTM Wrong** accounts for `56` issues (`8.9%`), and **Both Wrong** accounts for `243` issues (`38.6%`).

1. **Both Correct:** Clear domain signals such as `scikit-learn/scikit-learn#34222` (*Documentation*, 182 tokens, docstring shape inconsistencies: RNN `99.4%`, LSTM `99.3%`) and `microsoft/vscode#72942` (*Performance*, 458 tokens, startup benchmark table: RNN `71.7%`, LSTM `96.9%`).
2. **LSTM Wins (Long Context & Recency Trap):**
   * `python-poetry/poetry#10761` (*Bug Report*, `2,299` tokens): LSTM retains the early dependency resolution failure and predicts `Bug Report` (`82.6%`), while the Basic RNN loses the title signal across verbose Poetry logs and predicts `Performance` (`59.9%`).
   * `matplotlib/matplotlib#17674` (*Performance*, `212` tokens): The title and body describe excessive runtime in `pyplot.savefig`, while a closing clause mentions *"if this isn't in the docs already"*. Basic RNN suffers recency bias and predicts `Documentation` (`51.0%`), whereas LSTM preserves the performance signal and predicts `Performance` (`88.5%`).
   * `matplotlib/matplotlib#30559` (*Feature Request*, `209` tokens): LSTM predicts `Feature Request` (`97.4%`) versus Basic RNN `Documentation` (`55.0%`).
3. **Basic RNN Wins (Short Keyword Cues):**
   * `numpy/numpy#33545` (*Bug Report*, `62` tokens): A brief report about a one off failure in parallel tests. Basic RNN predicts `Bug Report` (`96.1%`), whereas LSTM weighs the repeated words *"tests"* and *"CI log"* and predicts `Testing` (`82.7%`).
4. **Both Wrong (Real World Label Noise & Template Overlap):**
   * `fastapi/sqlmodel#399` (labeled `question` -> *Question / Support*, `136` tokens): The user titled the issue *"a very terribale bug"* and reported a broken GET route; both RNN (`64.3%`) and LSTM (`92.8%`) predicted `Bug Report`.
   * `python-poetry/poetry#3085` (labeled `kind/enhancement`, `124` tokens): Written as *"Changing `develop` option is not reflected ... don't change anything, as I expected"*; both RNN (`70.8%`) and LSTM (`92.7%`) predicted `Bug Report`.
   * `pytest-dev/pytest#13388` (labeled `type: docs`, `456` tokens): Opened under pytest's feature template (*"What's the problem this feature will solve?"*), causing RNN to predict `Feature Request` (`57.7%`) and LSTM to predict `Question / Support` (`55.8%`).

---

## 6. Browser Deployment & Verification

Both best checkpoints (`epoch 12`) were exported to **ONNX (opset 14)** and verified against PyTorch packed sequence inference across `64` held out test issues using `onnxruntime`:
* **Basic RNN (`rnn_model.onnx`, `6.15 MB`):** `100.0%` argmax agreement, max absolute logit difference `2.86e-06`.
* **LSTM (`lstm_model.onnx`, `6.94 MB`):** `100.0%` argmax agreement, max absolute logit difference `3.19e-06`.

The Next.js demo (`web/`) ports `scripts/text_preprocessing.py` verbatim to TypeScript (`web/lib/preprocess.ts`) and runs both ONNX graphs directly in the browser via `onnxruntime-web` (WebAssembly), eliminating server inference latency and external API dependencies on Vercel.
