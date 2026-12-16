"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  ExternalLink,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Terminal,
} from "lucide-react";
import { classifyIssueInBrowser, loadOnnxRuntime } from "@/lib/onnx-runner";
import { buildIssueText, tokenize } from "@/lib/preprocess";
import type {
  ArtifactManifest,
  DualInferenceResult,
  ExamplePrediction,
  SampleIssue,
  SingleInferenceOutput,
} from "@/lib/types";

interface Props {
  manifest: ArtifactManifest | null;
  examples: ExamplePrediction[];
  samples: SampleIssue[];
  draftIssue: { title: string; body: string; trueLabel?: string; id?: string; url?: string } | null;
  onClearDraft?: () => void;
}

function formatPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function PredictionCard({
  name,
  subtitle,
  accent,
  output,
  trueLabel,
}: {
  name: string;
  subtitle: string;
  accent: "rnn" | "lstm";
  output: SingleInferenceOutput;
  trueLabel?: string;
}) {
  const isLstm = accent === "lstm";
  const ringClass = isLstm ? "border-sky-500/35 bg-sky-950/20" : "border-orange-500/35 bg-orange-950/20";
  const badgeClass = isLstm
    ? "bg-sky-500/15 text-sky-300 border-sky-400/30"
    : "bg-orange-500/15 text-orange-300 border-orange-400/30";
  const barClass = isLstm ? "bg-sky-400" : "bg-orange-400";
  const isCorrect = trueLabel ? output.predictedLabel === trueLabel : null;

  return (
    <div className={`rounded-2xl border p-5 transition-all ${ringClass}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span
              className={`inline-block h-2.5 w-2.5 rounded-full ${isLstm ? "bg-sky-400" : "bg-orange-400"}`}
            />
            <h3 className="text-base font-semibold text-white">{name}</h3>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>
        </div>
        <div className="flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-900/70 px-2.5 py-1 text-xs font-mono text-slate-300">
          <Clock className="h-3.5 w-3.5 text-slate-400" />
          {output.latencyMs.toFixed(1)} ms
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Predicted Category</div>
          <div className="mt-1 flex items-center gap-2">
            <span className={`inline-flex rounded-lg border px-2.5 py-0.5 text-sm font-semibold ${badgeClass}`}>
              {output.predictedLabel}
            </span>
            {isCorrect !== null && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ${
                  isCorrect
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-rose-500/15 text-rose-300"
                }`}
              >
                {isCorrect ? "Matches Label" : `True: ${trueLabel}`}
              </span>
            )}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Confidence</div>
          <div className="mt-0.5 font-mono text-xl font-bold text-white">{formatPct(output.confidence)}</div>
        </div>
      </div>

      <div className="mt-4 space-y-2.5">
        {output.probabilities.map((item, idx) => (
          <div key={item.label} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className={idx === 0 ? "font-semibold text-white" : "text-slate-300"}>{item.label}</span>
              <span className="font-mono text-slate-400">{formatPct(item.prob)}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  idx === 0 ? barClass : "bg-slate-600"
                }`}
                style={{ width: `${Math.max(item.prob * 100, 1.5)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function LiveClassifierTab({
  manifest,
  examples,
  samples,
  draftIssue,
  onClearDraft,
}: Props) {
  const modelsAvailable = Boolean(manifest?.models_available);

  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [selectedMeta, setSelectedMeta] = useState<{
    id?: string;
    trueLabel?: string;
    url?: string;
    precomputed?: ExamplePrediction;
  } | null>(null);
  const [runtimeState, setRuntimeState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [runtimeError, setRuntimeError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<DualInferenceResult | null>(null);
  const [showTokens, setShowTokens] = useState(false);

  // Sync externally loaded issue (e.g., from Error Analysis Explorer)
  useEffect(() => {
    if (draftIssue) {
      setTitle(draftIssue.title);
      setBody(draftIssue.body);
      setSelectedMeta({
        id: draftIssue.id,
        trueLabel: draftIssue.trueLabel,
        url: draftIssue.url,
      });
      setResult(null);
      onClearDraft?.();
    }
  }, [draftIssue, onClearDraft]);

  // Pre-warm ONNX Runtime Web once models are available
  useEffect(() => {
    if (!modelsAvailable) return;
    let active = true;
    setRuntimeState("loading");
    loadOnnxRuntime()
      .then(() => {
        if (active) setRuntimeState("ready");
      })
      .catch((err: unknown) => {
        if (active) {
          setRuntimeState("error");
          setRuntimeError(err instanceof Error ? err.message : "Failed to initialize ONNX Runtime Web.");
        }
      });
    return () => {
      active = false;
    };
  }, [modelsAvailable]);

  // Live preprocessing preview (runs in JS even during Phase A)
  const livePreview = useMemo(() => {
    const cleaned = buildIssueText(title, body, true);
    const tokens = tokenize(cleaned);
    return {
      cleaned,
      tokens,
      count: tokens.length,
      truncated: tokens.length > 256,
    };
  }, [title, body]);

  // Build quick presets from Phase B examples if present, otherwise Phase A held-out samples
  const presets = useMemo(() => {
    if (examples.length > 0) {
      return examples.slice(0, 8).map((ex) => ({
        key: ex.id,
        label: ex.group === "lstm_correct_rnn_wrong" ? `LSTM Win · ${ex.true_label}` : ex.true_label,
        title: ex.title,
        body: ex.body,
        id: ex.id,
        url: ex.url,
        trueLabel: ex.true_label,
        precomputed: ex,
      }));
    }
    return samples.slice(0, 8).map((s) => ({
      key: s.id,
      label: s.true_label,
      title: s.title,
      body: s.body,
      id: s.id,
      url: s.url,
      trueLabel: s.true_label,
      precomputed: undefined,
    }));
  }, [examples, samples]);

  async function handleClassify() {
    if (!title.trim() && !body.trim()) return;
    if (!modelsAvailable) return;
    setIsRunning(true);
    setRuntimeError(null);
    try {
      const output = await classifyIssueInBrowser(title, body);
      setResult(output);
      setRuntimeState("ready");
    } catch (err: unknown) {
      setRuntimeError(err instanceof Error ? err.message : "Inference failed.");
      setRuntimeState("error");
    } finally {
      setIsRunning(false);
    }
  }

  function handleSelectPreset(preset: (typeof presets)[number]) {
    setTitle(preset.title);
    setBody(preset.body);
    setSelectedMeta({
      id: preset.id,
      trueLabel: preset.trueLabel,
      url: preset.url,
      precomputed: preset.precomputed,
    });
    setResult(null);
  }

  function handleClear() {
    setTitle("");
    setBody("");
    setSelectedMeta(null);
    setResult(null);
  }

  return (
    <div className="space-y-6">
      {/* Phase A Fallback Notice */}
      {!modelsAvailable && (
        <div className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-4 text-sm text-amber-100">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div className="space-y-1.5">
              <div className="font-semibold text-amber-200">
                Phase A Mode: Waiting for Kaggle GPU ONNX Artifacts
              </div>
              <p className="text-amber-100/85">
                No fabricated weights or dummy predictions are loaded. Train both models on Kaggle GPU using{" "}
                <code className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-xs text-amber-200">
                  notebooks/train_rnn_vs_lstm_kaggle.ipynb
                </code>
                , place{" "}
                <code className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-xs text-amber-200">
                  kaggle_outputs.zip
                </code>{" "}
                in the project root, and run{" "}
                <code className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-xs text-amber-200">
                  python scripts/sync_kaggle_outputs.py
                </code>{" "}
                to activate live browser ONNX inference. You can still load held out test presets below and inspect the
                live tokenizer!
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Input & Presets Panel */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl backdrop-blur">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-white">Live Side by Side GitHub Issue Classifier</h2>
            <p className="text-xs text-slate-400">
              Runs both <span className="font-mono text-orange-300">rnn_model.onnx</span> and{" "}
              <span className="font-mono text-sky-300">lstm_model.onnx</span> locally in your browser via WebAssembly.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            {modelsAvailable ? (
              runtimeState === "ready" ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-medium text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  ONNX Runtime Ready
                </span>
              ) : runtimeState === "loading" ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 font-medium text-sky-300">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Loading WASM &amp; Models...
                </span>
              ) : runtimeState === "error" ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 font-medium text-rose-300">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Runtime Error
                </span>
              ) : null
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 font-medium text-amber-300">
                <Cpu className="h-3.5 w-3.5" />
                Awaiting ONNX Sync
              </span>
            )}
          </div>
        </div>

        {/* Held Out Sample Presets */}
        {presets.length > 0 && (
          <div className="mt-4">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Sparkles className="h-3.5 w-3.5 text-sky-400" />
              Quick Presets from Held Out Test Set ({presets.length})
            </div>
            <div className="flex flex-wrap gap-2">
              {presets.map((preset) => (
                <button
                  key={preset.key}
                  type="button"
                  onClick={() => handleSelectPreset(preset)}
                  className={`rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                    selectedMeta?.id === preset.id
                      ? "border-sky-400 bg-sky-500/20 text-white"
                      : "border-slate-700/80 bg-slate-950/60 text-slate-300 hover:border-slate-500 hover:text-white"
                  }`}
                >
                  <span className="font-semibold text-sky-300">{preset.label}</span>
                  <span className="ml-1.5 text-slate-400">({preset.id})</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Issue Form */}
        <div className="mt-4 space-y-3">
          <div>
            <label htmlFor="issue-title" className="mb-1 block text-xs font-medium text-slate-300">
              GitHub Issue Title
            </label>
            <input
              id="issue-title"
              type="text"
              value={title}
              onChange={(e) => {
                setTitle(e.target.value);
                setSelectedMeta(null);
              }}
              placeholder="e.g., Memory usage grows linearly when calling DataFrame.groupby on categorical columns"
              className="w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
            />
          </div>

          <div>
            <label htmlFor="issue-body" className="mb-1 block text-xs font-medium text-slate-300">
              Issue Body (Markdown, code blocks, and URLs are automatically cleaned)
            </label>
            <textarea
              id="issue-body"
              rows={5}
              value={body}
              onChange={(e) => {
                setBody(e.target.value);
                setSelectedMeta(null);
              }}
              placeholder="Paste steps to reproduce, stack traces, feature description, or documentation feedback..."
              className="w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3.5 py-2.5 font-mono text-xs leading-relaxed text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
            />
          </div>

          {/* Live Tokenizer Telemetry + Action Buttons */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
              <span className="rounded-md border border-slate-800 bg-slate-950 px-2 py-1 font-mono">
                Tokens: <strong className="text-slate-200">{livePreview.count}</strong> / 256
              </span>
              {livePreview.truncated && (
                <span className="rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-amber-300">
                  Truncated at 256
                </span>
              )}
              {result && (
                <span className="rounded-md border border-slate-800 bg-slate-950 px-2 py-1 font-mono">
                  OOV (&lt;UNK&gt;): <strong className="text-slate-200">{result.oovCount}</strong>
                </span>
              )}
              {selectedMeta?.trueLabel && (
                <span className="inline-flex items-center gap-1 rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-1 text-sky-200">
                  Ground Truth: <strong>{selectedMeta.trueLabel}</strong>
                  {selectedMeta.url && (
                    <a
                      href={selectedMeta.url}
                      target="_blank"
                      rel="noreferrer"
                      className="ml-1 text-sky-300 hover:underline"
                      title="Open original GitHub issue"
                    >
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </span>
              )}
              <button
                type="button"
                onClick={() => setShowTokens((v) => !v)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-800 px-2 py-1 text-slate-300 hover:border-slate-600 hover:text-white"
              >
                <Terminal className="h-3 w-3" />
                {showTokens ? "Hide Cleaned Tokens" : "Inspect Tokens"}
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Clear
              </button>
              <button
                type="button"
                onClick={handleClassify}
                disabled={!modelsAvailable || isRunning || (!title.trim() && !body.trim())}
                className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {isRunning ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                {modelsAvailable ? "Classify Issue (RNN vs LSTM)" : "Classify (Needs ONNX Sync)"}
              </button>
            </div>
          </div>

          {showTokens && (
            <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs">
              <div className="mb-1.5 font-medium text-slate-400">
                Cleaned Sequence (exact match to Python <code className="font-mono">text_preprocessing.py</code>)
              </div>
              <div className="flex flex-wrap gap-1 font-mono text-[11px]">
                {livePreview.tokens.length === 0 ? (
                  <span className="text-slate-500">Type a title or body to inspect tokens...</span>
                ) : (
                  livePreview.tokens.slice(0, 80).map((tok, i) => (
                    <span
                      key={`${tok}-${i}`}
                      className={`rounded px-1.5 py-0.5 ${
                        tok === "<code>" || tok === "<url>"
                          ? "bg-violet-500/20 text-violet-300"
                          : "bg-slate-800 text-slate-200"
                      }`}
                    >
                      {tok}
                    </span>
                  ))
                )}
                {livePreview.tokens.length > 80 && (
                  <span className="px-1.5 py-0.5 text-slate-500">
                    +{livePreview.tokens.length - 80} more tokens
                  </span>
                )}
              </div>
            </div>
          )}

          {runtimeError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              {runtimeError}
            </div>
          )}
        </div>
      </div>

      {/* Live Inference Results */}
      {result && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-2.5 text-xs">
            <div className="text-slate-300">
              Model Agreement:{" "}
              {result.rnn.predictedLabel === result.lstm.predictedLabel ? (
                <strong className="text-emerald-300">Both models agree on {result.lstm.predictedLabel}</strong>
              ) : (
                <strong className="text-amber-300">
                  Models disagree (RNN: {result.rnn.predictedLabel} vs LSTM: {result.lstm.predictedLabel})
                </strong>
              )}
            </div>
            <div className="font-mono text-slate-400">
              Sequence fed: {result.usedTokens} tokens | OOV: {result.oovCount}
            </div>
          </div>

          <div className="grid gap-5 md:grid-cols-2">
            <PredictionCard
              name="Basic RNN (From Scratch)"
              subtitle="2-layer nn.RNN (tanh) · Embedding 128 · Hidden 128"
              accent="rnn"
              output={result.rnn}
              trueLabel={selectedMeta?.trueLabel}
            />
            <PredictionCard
              name="LSTM (From Scratch)"
              subtitle="2-layer nn.LSTM (gated cell) · Embedding 128 · Hidden 128"
              accent="lstm"
              output={result.lstm}
              trueLabel={selectedMeta?.trueLabel}
            />
          </div>
        </div>
      )}

      {/* Precomputed Fallback Preview (when a Phase B example is clicked before pressing Classify) */}
      {!result && selectedMeta?.precomputed && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-300">
          <div className="font-semibold text-white">Precomputed Kaggle Test Set Output Available</div>
          <p className="mt-1 text-slate-400">
            Click <strong>Classify Issue (RNN vs LSTM)</strong> above to execute both ONNX graphs live in your browser,
            or note that on Kaggle PyTorch evaluation this issue produced Basic RNN:{" "}
            <span className="text-orange-300">{selectedMeta.precomputed.rnn.pred}</span> (
            {formatPct(selectedMeta.precomputed.rnn.confidence)}) and LSTM:{" "}
            <span className="text-sky-300">{selectedMeta.precomputed.lstm.pred}</span> (
            {formatPct(selectedMeta.precomputed.lstm.confidence)}).
          </p>
        </div>
      )}
    </div>
  );
}
