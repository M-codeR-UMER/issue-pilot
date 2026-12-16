# Issue Pilot: 5 Minute Video Presentation & Live Demo Script

**Full Name:** Muhammad Alber  
**Student ID:** su92-bscsm-f23-353  
**Section:** BSCS-7A

**Target Runtime:** 4.5 to 5.5 minutes  
**Recording Setup:** 1080p screen capture showing slides, Kaggle notebook/plots, and the live Vercel web demo in an incognito browser tab.

---

## Slide 1: Title & Problem Motivation (0:00 to 0:45)

* **Visual:** Title slide ("Issue Pilot: Basic RNN vs LSTM for GitHub Issue Classification from Scratch") + screenshot of an active GitHub Issues page with mixed bug/feature/docs tickets.
* **Narration:**
  > "Hello everyone, I am Muhammad Alber. Today I am presenting Issue Pilot, a deep learning sequence classification project built completely from scratch in PyTorch and deployed live on Vercel.
  > Open source repositories like FastAPI, pandas, and scikit-learn receive hundreds of issues every week. Automatically routing an issue into Bug Report, Feature Request, Enhancement, Documentation, Question, Performance, or Testing is a classic sequence modeling problem because the meaning depends on reading both the title and a variable length body where key evidence can appear hundreds of tokens apart."

---

## Slide 2: Self Collected Dataset & Cleaning Pipeline (0:45 to 1:40)

* **Visual:** Pipeline diagram (`gh api` -> PR Filter -> Deterministic Label Mapper -> Cleaning (`<CODE>`, `<URL>`, prefix strip) -> Stratified 70/15/15 Split) + class distribution chart from `DATA_CARD.md` / Web Dataset tab.
* **Narration:**
  > "Instead of downloading a toy CSV, I built a reproducible GitHub CLI collection pipeline across ten real open source repositories. Along the way I solved several real data engineering problems: filtering out pull requests returned by the issues API, handling GitHub Search rate limits, normalizing messy repository labels into canonical categories, enforcing UTF 8 safety on Windows, replacing noisy code blocks and URLs with compact `<CODE>` and `<URL>` tokens, and stripping label leaking title prefixes like `BUG:` or `DOC:` so the neural networks cannot cheat.
  > Finally, I created a single stratified 70/15/15 split with fixed seed 42, and fitted the custom word vocabulary strictly on the training split to prevent any data leakage."

---

## Slide 3: Controlled Architecture Comparison (1:40 to 2:30)

* **Visual:** Side by side diagram of `BasicRNNClassifier` vs `LSTMClassifier` (Embedding 128 -> 2 Layer RNN/LSTM 128 with `pack_padded_sequence` -> Dropout 0.3 -> Linear Classifier) + hyperparameter parity table.
* **Narration:**
  > "To make the comparison fair and strictly from scratch, no pretrained transformers or pretrained embeddings were used. Both models share the exact same embedding size of 128, hidden size of 128, two stacked layers, dropout of 0.3, AdamW optimizer, gradient clipping at 1.0, class weighted cross entropy loss for class imbalance, and checkpoint selection by validation Macro F1.
  > We also use `pack_padded_sequence` so padding tokens never corrupt the final hidden state. The only architectural difference is the recurrent cell: the Basic RNN uses a single tanh state update, which suffers from vanishing gradients on long issues, whereas the LSTM uses input, forget, and output gates plus an additive cell state to preserve long range context."

---

## Slide 4: Kaggle GPU Results & Sequence Length Analysis (2:30 to 3:35)

* **Visual:** Show `loss_curves.png`, `f1_curves.png`, `confusion_matrices.png`, and `length_performance.png` from the Model Comparison tab of the Vercel app.
* **Narration:**
  > "Both models were trained for 25 epochs on a Kaggle Tesla T4 GPU across 4,186 cleaned issues and an 11,478 word train only vocabulary. Looking at the held out test results on 629 unseen issues, the LSTM achieves 50.65% Macro F1 versus 30.75% for the Basic RNN, a nearly 20 point gain, and 52.46% accuracy versus 35.45%. In fact, the LSTM improves F1 on every single one of our seven categories, including a 37 point jump on Performance issues and a 34 point jump on Documentation.
  > What is especially compelling is the sequence length breakdown chart: the Basic RNN degrades on long issues of 129 to 256 tokens down to 28.9% Macro F1 and collapses to 15.6% on very long issues, whereas the LSTM actually reaches its peak performance on long issues at 54.3% Macro F1 and 59.4% accuracy, a 25.4 point advantage. In the confusion matrices, the hardest remaining boundary is Enhancement versus Feature Request, where maintainers themselves frequently overlap."

---

## Slide 5: Live Interactive Vercel Demo (3:35 to 4:45)

* **Visual:** Switch to the live Vercel URL in the browser.
* **Demo Actions:**
  1. Show the **Live Classifier** tab: click an "LSTM Wins" preset from the held out test set, click **Classify Issue**, and highlight both models running directly inside the browser via `onnxruntime-web` (pointing out the millisecond inference time and probability bars).
  2. Paste a custom brand new GitHub issue (e.g., a memory leak / slow query performance issue) and click **Classify Issue** to show real time inference on unseen text.
  3. Click the **Error Analysis** tab and filter to "LSTM Wins" and "Both Struggled" to show qualitative reasoning on real test issues.
  4. Briefly click **Architecture & Dataset** to show transparent parameter counts and dataset breakdowns.
* **Narration:**
  > "Now let us see both models running live in the browser. Both PyTorch checkpoints were exported to ONNX opset 14, verified against PyTorch outputs with `onnxruntime`, and deployed in this Next.js app on Vercel using WebAssembly. There is zero backend server and zero external API call.
  > When I select a held out test issue and click Classify, the TypeScript tokenizer runs the exact same cleaning rules as Python, feeds the token IDs into both ONNX graphs, and returns side by side predictions and confidence distributions in milliseconds. Let me also paste a brand new issue... [narrate prediction]."

---

## Slide 6: Key Takeaways & Closing (4:45 to 5:15)

* **Visual:** Summary slide with GitHub repo QR/link, Kaggle notebook link, and Vercel demo URL.
* **Narration:**
  > "In summary, Issue Pilot demonstrates the complete deep learning lifecycle: self collecting noisy real world sequence data, training and fairly benchmarking Basic RNN and LSTM architectures from scratch on GPU, verifying ONNX parity, and deploying an interactive zero cost demo on Vercel. All code, data cards, and Kaggle notebooks are publicly reproducible on GitHub. Thank you for watching!"
