# LinkedIn Post Draft

I built **Issue Pilot**, an end to end Deep Learning sequence classification system that triages real GitHub repository issues by training a **Basic RNN** and an **LSTM completely from scratch** in PyTorch and deploying both models directly in the browser on Vercel!

### What makes Issue Pilot unique:
* **100% From Scratch:** Custom word level vocabulary (fitted strictly on the training split) + learned `nn.Embedding` + 2 layer `nn.RNN` vs `nn.LSTM` with `pack_padded_sequence` and class weighted cross entropy. Zero pretrained transformers or pretrained embeddings.
* **Self Collected Real World Dataset:** Collected `4,210` raw issues (`4,186` cleaned across 7 categories: `2,928` train / `629` val / `629` test) from 10 open source repositories (FastAPI, pandas, scikit-learn, pytest, NumPy, Pydantic, Matplotlib, Poetry, SQLModel, VS Code) via the GitHub CLI, with deterministic label mapping, PR filtering, `<CODE>`/`<URL>` normalization, and prefix leakage removal.
* **Fair Controlled Benchmark (Kaggle Tesla T4 GPU):**
  * **Basic RNN (`1.54M` params):** `30.75%` Macro F1 | `35.45%` Accuracy
  * **LSTM (`1.73M` params):** `50.65%` Macro F1 (`+19.90` pts!) | `52.46%` Accuracy (`+17.01` pts!)
  * **Sequence Length Proof:** On long issues (`129` to `256` tokens), LSTM climbs to `54.34%` Macro F1 (`59.44%` accuracy) while Basic RNN drops to `28.92%` (`+25.42` pt gap), and LSTM beats Basic RNN on all 7 categories (winning `163` test issues where RNN failed vs `56` the other way).
* **Client Side ONNX Inference on Vercel:** Exported both trained PyTorch checkpoints to ONNX (opset 14), verified `100%` prediction agreement against PyTorch (`max logit diff ~3e-6`), and built a Next.js + Tailwind app running both models live in WebAssembly with zero backend cost.

### Explore the Project:
* Live Interactive Demo (Vercel): https://issuepilot-six.vercel.app
* GitHub Repository (Full Pipeline & Docs): https://github.com/M-codeR-UMER/issue-pilot
* Kaggle GPU Training Notebook: https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch
* Kaggle Dataset (4,186 Cleaned GitHub Issues): https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data
* 5 Minute Video Walkthrough (YouTube): https://youtu.be/cDBJT4Rz_9g

*(Attach screenshot: side by side Live Classifier prediction + Model Comparison curves from the Vercel app.)*

Special thanks to `[TAG YOUR COURSE INSTRUCTOR HERE]` for the guidance and Deep Learning project rubric!

#DeepLearning #PyTorch #NLP #LSTM #RNN #ONNX #NextJS #MachineLearning #OpenSource #GitHub
