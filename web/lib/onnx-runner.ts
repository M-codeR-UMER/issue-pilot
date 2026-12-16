"use client";

import type * as OrtTypes from "onnxruntime-web/wasm";
import { buildIssueText, encodeTokens, softmax, tokenize } from "./preprocess";
import type { DualInferenceResult, SingleInferenceOutput, VocabConfig } from "./types";

interface LoadedRuntime {
  ort: typeof OrtTypes;
  vocab: VocabConfig;
  rnnSession: OrtTypes.InferenceSession;
  lstmSession: OrtTypes.InferenceSession;
}

let runtimePromise: Promise<LoadedRuntime> | null = null;

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  }
  return (await res.json()) as T;
}

export async function loadOnnxRuntime(): Promise<LoadedRuntime> {
  if (typeof window === "undefined") {
    throw new Error("ONNX Runtime Web can only run inside the browser.");
  }

  if (!runtimePromise) {
    runtimePromise = (async () => {
      const ort = await import("onnxruntime-web/wasm");
      // Serve WASM runtime files from /ort/ (copied from node_modules/onnxruntime-web/dist at build time)
      ort.env.wasm.wasmPaths = "/ort/";
      // Single thread WASM avoids COOP/COEP header requirements on static hosts like Vercel
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      const sessionOpts: OrtTypes.InferenceSession.SessionOptions = {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      };

      const [vocab, rnnSession, lstmSession] = await Promise.all([
        fetchJson<VocabConfig>("/artifacts/vocab.json"),
        ort.InferenceSession.create("/artifacts/rnn_model.onnx", sessionOpts),
        ort.InferenceSession.create("/artifacts/lstm_model.onnx", sessionOpts),
      ]);

      return { ort, vocab, rnnSession, lstmSession };
    })().catch((err) => {
      runtimePromise = null;
      throw err;
    });
  }

  return runtimePromise;
}

async function runSingleSession(
  ort: typeof OrtTypes,
  session: OrtTypes.InferenceSession,
  ids: number[],
  idx2label: string[]
): Promise<SingleInferenceOutput> {
  const tensorData = BigInt64Array.from(ids, (n) => BigInt(n));
  const inputTensor = new ort.Tensor("int64", tensorData, [1, ids.length]);

  const start = performance.now();
  const outputs = await session.run({ input_ids: inputTensor });
  const latencyMs = performance.now() - start;

  const logitsTensor = outputs.logits ?? Object.values(outputs)[0];
  const rawLogits = logitsTensor.data as Float32Array;
  const probs = softmax(rawLogits);

  const probabilities = idx2label
    .map((label, idx) => ({ label, prob: probs[idx] ?? 0 }))
    .sort((a, b) => b.prob - a.prob);

  const top = probabilities[0] ?? { label: "Unknown", prob: 0 };

  return {
    predictedLabel: top.label,
    confidence: top.prob,
    probabilities,
    latencyMs: Math.round(latencyMs * 10) / 10,
  };
}

export async function classifyIssueInBrowser(
  title: string,
  body: string
): Promise<DualInferenceResult> {
  const { ort, vocab, rnnSession, lstmSession } = await loadOnnxRuntime();
  const cleanedText = buildIssueText(title, body, true);
  const tokens = tokenize(cleanedText);
  const encoded = encodeTokens(tokens, vocab);

  const rnn = await runSingleSession(ort, rnnSession, encoded.ids, vocab.idx2label);
  const lstm = await runSingleSession(ort, lstmSession, encoded.ids, vocab.idx2label);

  return {
    cleanedText,
    tokens,
    totalTokens: encoded.totalTokens,
    usedTokens: encoded.usedTokens,
    wasTruncated: encoded.wasTruncated,
    oovCount: encoded.oovCount,
    rnn,
    lstm,
  };
}
