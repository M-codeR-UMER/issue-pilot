# Muse.ai Video Production Prompt: Issue Pilot YouTube Demo

**Full Name:** Muhammad Alber  
**Student ID:** su92-bscsm-f23-353  
**Section:** BSCS-7A  
**Target Video Length:** 5 Minutes (1920x1080 Full HD, 16:9 widescreen, 30 fps)  
**Live Demo URL:** https://issuepilot-six.vercel.app  
**GitHub Repo:** https://github.com/M-codeR-UMER/issue-pilot  
**Kaggle Notebook:** https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch  
**Kaggle Dataset:** https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data

---

## Master Prompt to Copy & Paste into Muse.ai

```text
Create a crisp, authoritative, studio quality 5 minute technical demo video (1920x1080, 16:9) showcasing an academic Deep Learning & Full Stack Web project named "Issue Pilot: Basic RNN vs LSTM for GitHub Issue Classification (From Scratch)" by Muhammad Alber (Student ID: su92-bscsm-f23-353, Section: BSCS-7A).

TONE & VISUAL DIRECTION:
- Clean dark modern developer aesthetic matching the live web app (deep slate #020617 background, sky blue #38bdf8 accents for LSTM, warm orange #fb923c accents for Basic RNN, crisp sans serif kinetic typography, monospace metrics callouts).
- Smooth transitions, subtle zoom-ins on real matplotlib plots and live UI elements, synchronized burnt-in captions, subtle lo-fi ambient tech background music mixed low (-22 dB) under a clear, confident narrator voice.
- Zero fabricated numbers: display ONLY the exact real Kaggle Tesla T4 GPU benchmark metrics listed in the scene breakdown below.

SCENE BY SCENE STORYBOARD & VOICEOVER:

[SCENE 1 | 0:00 - 0:40 | HOOK & PROBLEM STATEMENT]
Visuals:
- Open on a bold animated title card: "ISSUE PILOT" | Subtitle: "Basic RNN vs LSTM Sequence Classification From Scratch" | Lower third: "Muhammad Alber | su92-bscsm-f23-353 | BSCS-7A".
- Cut to a split graphic showing busy GitHub Issues feeds (FastAPI, pandas, VS Code, scikit-learn) flowing into 7 glowing category pills: Bug Report, Feature Request, Enhancement, Documentation, Question / Support, Performance, Testing.
Voiceover:
"Every week, major open source repositories like FastAPI, pandas, and VS Code receive hundreds of newly opened GitHub issues. Manually triaging each ticket is slow and error prone. I built Issue Pilot, an end to end Deep Learning sequence classification system that trains a Basic RNN and an LSTM completely from scratch in PyTorch, compares them fairly on a self collected dataset, and deploys both models live inside the browser on Vercel using ONNX Runtime Web."

[SCENE 2 | 0:40 - 1:35 | SELF COLLECTED DATASET & ANTI-LEAKAGE PIPELINE]
Visuals:
- Show Slide 3 & Slide 4 from docs/Issue_Pilot_Presentation.pptx (Pipeline flow diagram: GitHub CLI gh api -> PR Filter -> Deterministic Label Mapper -> Cleaning <CODE> / <URL> + Title Prefix Strip -> Stratified 70/15/15 Split).
- Pop-up stat cards: "4,210 Raw Issues -> 4,186 Cleaned", "10 Public OSS Repos", "7 Balanced Categories", "Train 2,928 | Val 629 | Test 629 (Seed 42)", "11,478 Train Only Vocabulary".
Voiceover:
"Rather than relying on a prepackaged toy dataset, I collected 4,210 real issues across 10 open source repositories via the authenticated GitHub CLI. Along the way I solved real engineering challenges: excluding pull requests, handling Search API rate limits, normalizing inconsistent repository labels into 7 canonical categories, enforcing UTF 8 safety, replacing code blocks with <CODE> and links with <URL>, and stripping label leaking title prefixes like BUG: or DOC: so neither network can cheat. After deduplication, 4,186 issues were split stratified 70/15/15 with seed 42, and the 11,478 word vocabulary was fitted strictly on the training split to prevent data leakage."

[SCENE 3 | 1:35 - 2:25 | CONTROLLED ARCHITECTURE PARITY: BASIC RNN VS LSTM]
Visuals:
- Side by side animated architecture comparison diagram (Orange card: Basic RNN 1.54M params vs Sky Blue card: LSTM 1.73M params).
- Highlight identical layers: Embedding(11478, 128) -> pack_padded_sequence -> 2 Layer Recurrent Core (128 hidden, 0.3 dropout) -> Last Valid Hidden State -> Dropout(0.3) -> Linear(128, 7).
- Callout equation comparison: tanh Jacobian decay (Vanishing Gradients) vs LSTM Additive Cell Highway c_t = f_t * c_(t-1) + i_t * g_t.
Voiceover:
"To keep the comparison scientifically fair and 100% from scratch, zero pretrained transformers or pretrained embeddings were used. Both models share the exact same embedding dimension of 128, hidden size of 128, two stacked layers, dropout of 0.3, AdamW optimizer, gradient clipping at 1.0, inverse frequency class weights, and pack_padded_sequence so padding never corrupts hidden states. The only difference is the recurrent cell: the Basic RNN relies on a single tanh hidden state vulnerable to vanishing gradients, whereas the LSTM introduces forget, input, and output gates with an additive cell highway to retain long range context."

[SCENE 4 | 2:25 - 3:30 | KAGGLE TESLA T4 GPU RESULTS & SEQUENCE LENGTH PROOF]
Visuals:
- Animate KPI comparison scoreboard:
  - Test Macro F1: Basic RNN 30.75% vs LSTM 50.65% (+19.90 pts!)
  - Test Accuracy: Basic RNN 35.45% vs LSTM 52.46% (+17.01 pts!)
  - Weighted F1: Basic RNN 34.77% vs LSTM 52.29% (+17.52 pts!)
- Smoothly pan across the 4 real generated plots from results/plots/:
  1. loss_curves.png & f1_curves.png (highlight Best Epoch 12 checkpointing).
  2. confusion_matrices.png (highlight LSTM winning ALL 7 categories: Performance +37.3 pts, Documentation +33.9 pts).
  3. length_performance.png (zoom in on Long 129 to 256 tokens: RNN 28.92% vs LSTM 54.34% Macro F1 -> +25.42 pt gap!).
Voiceover:
"Trained on a Kaggle Tesla T4 GPU, the held out evaluation on 629 unseen test issues reveals a decisive margin. The LSTM reaches 50.65% Macro F1 and 52.46% accuracy compared to 30.75% Macro F1 and 35.45% accuracy for the Basic RNN, improving F1 on all seven categories, including a 37 point leap on Performance and a 34 point leap on Documentation. Most strikingly, the sequence length chart empirically proves the vanishing gradient effect: Basic RNN degrades on long issues of 129 to 256 tokens down to 28.9% Macro F1 and collapses to 15.6% on very long issues, whereas the LSTM reaches its peak performance on long issues at 54.3% Macro F1 and 59.4% accuracy, a 25.4 point lead."

[SCENE 5 | 3:30 - 4:40 | LIVE VERCEL DEMO WALKTHROUGH (https://issuepilot-six.vercel.app)]
Visuals:
- Full screen 1080p browser recording of https://issuepilot-six.vercel.app:
  1. Live Classifier tab: Click an "LSTM Win" preset (e.g., python-poetry/poetry#10761 or matplotlib/matplotlib#17674), click "Inspect Tokens" briefly to show <CODE>/<URL> tokenization, then click "Classify Issue (RNN vs LSTM)". Zoom in on millisecond WASM latency and side by side 7 class confidence bars where LSTM nails the true category while Basic RNN misses.
  2. Type/paste a fresh custom issue ("Memory usage spikes linearly during DataFrame groupby aggregation") and click Classify to demonstrate live unseen text inference.
  3. Click "Model Comparison" tab -> hover KPI cards, ONNX 100% parity banner (max logit diff ~3e-6), and expand a plot.
  4. Click "Error Analysis" tab -> filter to "LSTM Wins (163)" and "Both Struggled (243)" showing real qualitative insights (e.g., maintainer label noise).
  5. Briefly open "Architecture & Dataset" tab to show clean breakdown.
Voiceover:
"Now let us see both models running live at issuepilot-six.vercel.app. Both epoch 12 PyTorch checkpoints were exported to ONNX opset 14, verified at 100% prediction agreement with max logit difference around 3 times 10 to the minus 6, and deployed to Vercel using ONNX Runtime Web. Everything runs 100% client side inside your browser via WebAssembly with zero backend server and zero API keys. Watch as we select a real held out Poetry issue: the TypeScript tokenizer applies the exact same Python cleaning pipeline, feeds token IDs into both ONNX models, and returns predictions in just a few milliseconds. Next, let us classify a brand new unseen performance issue in real time... and explore the full Model Comparison dashboard, Error Analysis explorer, and Architecture & Dataset breakdown."

[SCENE 6 | 4:40 - 5:00 | SUMMARY & CALL TO ACTION]
Visuals:
- Clean outro card displaying all 4 clickable/readable links + QR placeholders:
  - Live Demo: https://issuepilot-six.vercel.app
  - GitHub: https://github.com/M-codeR-UMER/issue-pilot
  - Kaggle Notebook: kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch
  - Kaggle Dataset: kaggle.com/datasets/albermalikmalber/issue-pilot-dataset
- Footer: "Muhammad Alber | su92-bscsm-f23-353 | BSCS-7A"
Voiceover:
"Issue Pilot brings together self collected open source data, strictly fair from scratch sequence modeling in PyTorch, empirical proof of LSTM gating over vanilla RNNs, and zero cost browser deployment on Vercel. All code, datasets, notebooks, and reports are publicly available on GitHub and Kaggle. Thanks for watching!"
```

---

## YouTube Upload Metadata (Ready to Paste)

* **YouTube Title:** `Issue Pilot: Basic RNN vs LSTM From Scratch in PyTorch + Live Browser ONNX Demo on Vercel`
* **YouTube Description:**
  ```text
  Issue Pilot is an end-to-end Deep Learning sequence classification project comparing a Basic RNN (nn.RNN) and an LSTM (nn.LSTM) trained completely from scratch in PyTorch on 4,186 self-collected GitHub issues across 10 open-source repositories, and deployed live in the browser via ONNX Runtime Web on Vercel.

  Links:
  - Live Interactive Demo (Vercel): https://issuepilot-six.vercel.app
  - GitHub Repository: https://github.com/M-codeR-UMER/issue-pilot
  - Kaggle GPU Training Notebook: https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch
  - Kaggle Dataset: https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data

  Chapters:
  0:00 Problem Formulation & Sequence Modeling Motivation
  0:40 Self-Collected GitHub Dataset & Anti-Leakage Cleaning Pipeline
  1:35 Controlled Architecture Comparison (Basic RNN vs LSTM)
  2:25 Kaggle Tesla T4 GPU Results & Sequence Length Vanishing Gradient Proof
  3:30 Live Interactive Browser ONNX Demo on Vercel
  4:40 Key Takeaways & Links

  Author: Muhammad Alber | su92-bscsm-f23-353 | BSCS-7A
  ```
