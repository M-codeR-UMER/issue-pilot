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
    <div className={`flex h-full flex-col rounded-2xl border p-5 sm:p-6 shadow-lg shadow-slate-950/40 transition-all ${ringClass}`}>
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
        <div className="flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-950/80 px-2.5 py-1 text-xs font-mono text-slate-300">
          <Clock className="h-3.5 w-3.5 text-slate-400" />
          {output.latencyMs.toFixed(1)} ms
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/90 bg-slate-950/75 px-4 py-3">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Predicted Category</div>
          <div className="mt-1 flex flex-wrap items-center gap-2">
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

      <div className="mt-4 flex-1 space-y-2.5">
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
    <div className="w-full space-y-6">
      {!modelsAvailable && (
        <div className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-4 text-sm text-amber-100">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div className="space-y-1">
              <div className="font-semibold text-amber-200">ONNX Model Artifacts Not Loaded</div>
              <p className="text-xs text-amber-100/85">
                Sync trained ONNX models into{" "}
                <code className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-xs text-amber-200">
                  web/public/artifacts/
                </code>{" "}
                to enable live browser classification. You can still inspect the deterministic tokenizer below.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Full Width Responsive Studio Layout */}
      <div className="grid w-full gap-6 xl:grid-cols-12">
        {/* Left Pane: Issue Input & Presets */}
        <div className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/70 p-5 sm:p-6 shadow-lg shadow-slate-950/40 backdrop-blur xl:col-span-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold tracking-tight text-white sm:text-lg">
                Live Issue Input
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Paste any GitHub issue or choose a held out test preset to compare both models locally.
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              {modelsAvailable ? (
                runtimeState === "ready" ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-medium text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Engine Ready
                  </span>
                ) : runtimeState === "loading" ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-medium text-sky-300">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Loading WASM...
                  </span>
                ) : runtimeState === "error" ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 font-medium text-rose-300">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Load Error
                  </span>
                ) : null
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 font-medium text-amber-300">
                  <Cpu className="h-3.5 w-3.5" />
                  Models Pending
                </span>
              )}
            </div>
          </div>

          {presets.length > 0 && (
            <div className="mt-5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-slate-400">
                <Sparkles className="h-3.5 w-3.5 text-sky-400" />
                Held Out Test Presets ({presets.length})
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
                        : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600 hover:text-white"
                    }`}
                  >
                    <span className="font-semibold text-sky-300">{preset.label}</span>
                    <span className="ml-1.5 font-mono text-[11px] text-slate-400">({preset.id})</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="mt-5 flex flex-1 flex-col space-y-3.5">
            <div>
              <label htmlFor="issue-title" className="mb-1.5 block text-xs font-medium text-slate-300">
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
                className="w-full rounded-xl border border-slate-700/90 bg-slate-950/85 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
            </div>

            <div className="flex flex-1 flex-col">
              <label htmlFor="issue-body" className="mb-1.5 block text-xs font-medium text-slate-300">
                Issue Body (Markdown, code blocks, and URLs are automatically cleaned)
              </label>
              <textarea
                id="issue-body"
                rows={7}
                value={body}
                onChange={(e) => {
                  setBody(e.target.value);
                  setSelectedMeta(null);
                }}
                placeholder="Paste steps to reproduce, stack traces, feature description, or documentation feedback..."
                className="w-full flex-1 rounded-xl border border-slate-700/90 bg-slate-950/85 px-3.5 py-2.5 font-mono text-xs leading-relaxed text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                <span className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono">
                  Tokens: <strong className="text-slate-200">{livePreview.count}</strong> / 256
                </span>
                {livePreview.truncated && (
                  <span className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-amber-300">
                    Truncated at 256
                  </span>
                )}
                {result && (
                  <span className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono">
                    OOV: <strong className="text-slate-200">{result.oovCount}</strong>
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => setShowTokens((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-slate-300 transition hover:border-slate-600 hover:text-white"
                >
                  <Terminal className="h-3 w-3" />
                  {showTokens ? "Hide Tokens" : "Inspect Tokens"}
                </button>
              </div>
            </div>

            {selectedMeta?.trueLabel && (
              <div className="flex items-center justify-between rounded-xl border border-sky-500/30 bg-sky-500/10 px-3.5 py-2 text-xs text-sky-200">
                <span>
                  Held Out Ground Truth: <strong>{selectedMeta.trueLabel}</strong>
                </span>
                {selectedMeta.url && (
                  <a
                    href={selectedMeta.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 font-mono text-sky-300 hover:underline"
                  >
                    {selectedMeta.id}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950/70 px-4 py-2.5 text-xs font-medium text-slate-300 transition hover:border-slate-500 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Clear
              </button>
              <button
                type="button"
                onClick={handleClassify}
                disabled={!modelsAvailable || isRunning || (!title.trim() && !body.trim())}
                className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-2.5 text-xs font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {isRunning ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Classify Issue (RNN vs LSTM)
              </button>
            </div>

            {showTokens && (
              <div className="rounded-xl border border-slate-800 bg-slate-950 p-3.5 text-xs">
                <div className="mb-2 font-medium text-slate-400">
                  Cleaned Token Sequence (identical to Python <code className="font-mono">text_preprocessing.py</code>)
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

        {/* Right Pane: Side by Side Live Inference Output */}
        <div className="flex flex-col space-y-5 xl:col-span-7">
          {result ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800/90 bg-slate-900/70 px-5 py-3.5 text-xs shadow-lg shadow-slate-950/40">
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
                  Sequence fed: {result.usedTokens} tokens · OOV: {result.oovCount}
                </div>
              </div>

              <div className="grid flex-1 gap-5 md:grid-cols-2">
                <PredictionCard
                  name="Basic RNN (From Scratch)"
                  subtitle="2 layer nn.RNN (tanh) · Embed 128 · Hidden 128"
                  accent="rnn"
                  output={result.rnn}
                  trueLabel={selectedMeta?.trueLabel}
                />
                <PredictionCard
                  name="LSTM (From Scratch)"
                  subtitle="2 layer nn.LSTM (gated cell) · Embed 128 · Hidden 128"
                  accent="lstm"
                  output={result.lstm}
                  trueLabel={selectedMeta?.trueLabel}
                />
              </div>
            </>
          ) : (
            <div className="flex h-full flex-col justify-between rounded-2xl border border-slate-800/90 bg-slate-900/70 p-6 shadow-lg shadow-slate-950/40 backdrop-blur">
              <div>
                <h3 className="text-base font-semibold tracking-tight text-white sm:text-lg">
                  Side by Side Browser ONNX Inference
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-400 sm:text-sm">
                  Select any held out test preset on the left or paste a brand new GitHub issue, then click{" "}
                  <strong className="text-slate-200">Classify Issue (RNN vs LSTM)</strong>. Both PyTorch trained models
                  execute locally in WebAssembly with full 7 class probability bars and latency telemetry.
                </p>

                <div className="mt-6 grid gap-4 sm:grid-cols-2">
                  <div className="rounded-xl border border-orange-500/30 bg-orange-950/15 p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-orange-300">
                      <span className="h-2.5 w-2.5 rounded-full bg-orange-400" />
                      Basic RNN (`rnn_model.onnx`)
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                      2 layer vanilla <code className="font-mono text-slate-300">nn.RNN</code> (1.54M params, 6.15 MB).
                      Sensitive to vanishing gradients on multi paragraph issues.
                    </p>
                  </div>
                  <div className="rounded-xl border border-sky-500/30 bg-sky-950/15 p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-sky-300">
                      <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
                      LSTM (`lstm_model.onnx`)
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                      2 layer gated <code className="font-mono text-slate-300">nn.LSTM</code> (1.73M params, 6.94 MB).
                      Preserves long range title to body context across 256 tokens.
                    </p>
                  </div>
                </div>
              </div>

              {selectedMeta?.precomputed && (
                <div className="mt-6 rounded-xl border border-sky-500/30 bg-slate-950/80 p-4 text-xs text-slate-300">
                  <div className="font-semibold text-white">Preset Loaded — Ready for Live Inference</div>
                  <p className="mt-1 text-slate-400">
                    Click <strong className="text-sky-300">Classify Issue (RNN vs LSTM)</strong> to run both ONNX
                    graphs in your browser. Held out PyTorch reference for this issue: Basic RNN predicted{" "}
                    <span className="font-semibold text-orange-300">{selectedMeta.precomputed.rnn.pred}</span> (
                    {formatPct(selectedMeta.precomputed.rnn.confidence)}) and LSTM predicted{" "}
                    <span className="font-semibold text-sky-300">{selectedMeta.precomputed.lstm.pred}</span> (
                    {formatPct(selectedMeta.precomputed.lstm.confidence)}).
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
