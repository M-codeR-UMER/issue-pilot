# Issue Pilot Web Demo

Interactive Next.js (App Router + TypeScript + Tailwind CSS) client side inference demo for **Issue Pilot**, deployed on Vercel at https://issuepilot-six.vercel.app.

Both PyTorch models trained from scratch (`rnn_model.onnx` and `lstm_model.onnx`) execute directly inside the user's browser using **ONNX Runtime Web (WebAssembly)** with zero backend server and zero external API keys.

## Local Development

```bash
npm install
npm run dev      # http://localhost:3000
npm run build    # Copies ONNX Runtime Web WASM assets to public/ort/ and builds production bundle
```

For full dataset collection, Kaggle GPU training, and architecture documentation, see the root [README.md](../README.md).
