"use client";
/* eslint-disable @next/next/no-img-element */

import { useState } from "react";
import { Award, BarChart3, CheckCircle2, Clock, Cpu, Layers, Maximize2, X } from "lucide-react";
import type { ArtifactManifest, MetricsComparison } from "@/lib/types";

interface Props {
  manifest: ArtifactManifest | null;
  metrics: MetricsComparison | null;
}

const PLOTS = [
  {
    file: "loss_curves.png",
    title: "Training & Validation Loss",
    caption: "Weighted cross entropy loss across epochs for Basic RNN vs LSTM with best checkpoint markers.",
  },
  {
    file: "f1_curves.png",
    title: "Training & Validation Macro F1",
    caption: "Primary checkpoint selection metric tracking balanced performance across all 7 categories.",
  },
  {
    file: "confusion_matrices.png",
    title: "Normalized Test Confusion Matrices",
    caption: "Row normalized recall per category highlighting semantic overlaps across issue types.",
  },
  {
    file: "length_performance.png",
    title: "Performance by Issue Sequence Length",
    caption: "Short vs Medium vs Long vs Truncated issues demonstrating long range dependency retention.",
  },
];

function pct(n: number | undefined): string {
  if (n === undefined || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(2)}%`;
}

export default function ComparisonDashboardTab({ manifest, metrics }: Props) {
  const [zoomedPlot, setZoomedPlot] = useState<(typeof PLOTS)[number] | null>(null);

  if (!manifest?.results_available || !metrics) {
    return (
      <div className="w-full rounded-2xl border border-slate-800/90 bg-slate-900/70 p-8 text-center shadow-lg shadow-slate-950/40">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-amber-500/30 bg-amber-500/10 text-amber-300">
          <BarChart3 className="h-6 w-6" />
        </div>
        <h2 className="mt-4 text-lg font-semibold text-white">Model Comparison Metrics Unavailable</h2>
        <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
          Sync trained metrics and plots into{" "}
          <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-slate-200">
            web/public/artifacts/
          </code>{" "}
          to view held out test comparisons and training curves.
        </p>
      </div>
    );
  }

  const { rnn, lstm } = metrics.models;
  const f1Delta = lstm.test.macro_f1 - rnn.test.macro_f1;
  const accDelta = lstm.test.accuracy - rnn.test.accuracy;

  return (
    <div className="w-full space-y-6">
      {/* Winner Summary Banner */}
      <div className="flex w-full flex-wrap items-center justify-between gap-4 rounded-2xl border border-sky-500/30 bg-gradient-to-r from-sky-950/60 via-slate-900/80 to-orange-950/40 p-5 sm:p-6 shadow-lg shadow-slate-950/40">
        <div className="flex items-start gap-3.5">
          <div className="rounded-xl border border-sky-400/30 bg-sky-500/15 p-2.5 text-sky-300">
            <Award className="h-5 w-5" />
          </div>
          <div>
            <div className="text-xs font-medium uppercase tracking-wider text-sky-300">
              Held Out Test Set Comparison ({metrics.dataset.n_test.toLocaleString()} Issues)
            </div>
            <h2 className="mt-0.5 text-base font-bold text-white sm:text-lg">
              {metrics.winner_by_macro_f1 === "lstm" ? "LSTM" : "Basic RNN"} leads on Primary Metric (Macro F1) by{" "}
              {Math.abs(f1Delta * 100).toFixed(2)} percentage points
            </h2>
            <p className="mt-1 text-xs text-slate-300">
              Trained on {metrics.environment.device} · PyTorch {metrics.environment.torch} · Vocab{" "}
              {metrics.dataset.vocab_size.toLocaleString()} tokens (Test OOV: {metrics.dataset.oov_rate_test_pct}%)
            </p>
          </div>
        </div>
        <div className="flex gap-3 text-right font-mono text-xs">
          <div className="rounded-xl border border-orange-500/30 bg-slate-950/75 px-4 py-2.5">
            <div className="text-orange-300">Basic RNN Macro F1</div>
            <div className="mt-0.5 text-lg font-bold text-white">{pct(rnn.test.macro_f1)}</div>
          </div>
          <div className="rounded-xl border border-sky-500/30 bg-slate-950/75 px-4 py-2.5">
            <div className="text-sky-300">LSTM Macro F1</div>
            <div className="mt-0.5 text-lg font-bold text-white">{pct(lstm.test.macro_f1)}</div>
          </div>
        </div>
      </div>

      {/* Uniform KPI Comparison Grid */}
      <div className="grid w-full gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            label: "Macro F1 (Primary)",
            rnnVal: pct(rnn.test.macro_f1),
            lstmVal: pct(lstm.test.macro_f1),
            delta: `${f1Delta >= 0 ? "+" : ""}${(f1Delta * 100).toFixed(2)} pts`,
            icon: BarChart3,
          },
          {
            label: "Weighted F1 / Accuracy",
            rnnVal: `${pct(rnn.test.weighted_f1)} / ${pct(rnn.test.accuracy)}`,
            lstmVal: `${pct(lstm.test.weighted_f1)} / ${pct(lstm.test.accuracy)}`,
            delta: `Accuracy ${accDelta >= 0 ? "+" : ""}${(accDelta * 100).toFixed(2)} pts`,
            icon: CheckCircle2,
          },
          {
            label: "Trainable Parameters",
            rnnVal: rnn.params.toLocaleString(),
            lstmVal: lstm.params.toLocaleString(),
            delta: `${(lstm.params / Math.max(rnn.params, 1)).toFixed(2)}x size`,
            icon: Layers,
          },
          {
            label: "Best Epoch / Train Time",
            rnnVal: `Ep ${rnn.best_epoch} · ${rnn.train_time_sec}s`,
            lstmVal: `Ep ${lstm.best_epoch} · ${lstm.train_time_sec}s`,
            delta: `Best Val F1: ${pct(lstm.best_val_macro_f1)}`,
            icon: Clock,
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-5 shadow-lg shadow-slate-950/40"
          >
            <div className="flex items-center justify-between text-xs font-medium text-slate-400">
              <span>{card.label}</span>
              <card.icon className="h-4 w-4 text-slate-500" />
            </div>
            <div className="mt-3.5 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-orange-300">Basic RNN</span>
                <span className="font-mono font-semibold text-white">{card.rnnVal}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sky-300">LSTM</span>
                <span className="font-mono font-semibold text-white">{card.lstmVal}</span>
              </div>
            </div>
            <div className="mt-3.5 border-t border-slate-800 pt-2.5 font-mono text-[11px] text-slate-400">
              {card.delta}
            </div>
          </div>
        ))}
      </div>

      {/* ONNX Parity Verification Strip */}
      {(rnn.onnx || lstm.onnx) && (
        <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-500/25 bg-emerald-950/20 px-5 py-3.5 text-xs">
          <div className="flex items-center gap-2 text-emerald-200">
            <Cpu className="h-4 w-4 text-emerald-400" />
            <strong>ONNX Runtime Parity Verified Against PyTorch:</strong>
          </div>
          <div className="flex flex-wrap gap-5 font-mono text-slate-300">
            <span>
              RNN: {rnn.onnx?.size_mb ?? "?"} MB · agreement {pct(rnn.onnx?.argmax_agreement)} · max diff{" "}
              {rnn.onnx?.max_abs_logit_diff?.toExponential(2) ?? "—"}
            </span>
            <span>
              LSTM: {lstm.onnx?.size_mb ?? "?"} MB · agreement {pct(lstm.onnx?.argmax_agreement)} · max diff{" "}
              {lstm.onnx?.max_abs_logit_diff?.toExponential(2) ?? "—"}
            </span>
          </div>
        </div>
      )}

      {/* Plots Grid */}
      <div className="w-full space-y-3">
        <h3 className="text-base font-semibold tracking-tight text-white">
          Training Curves, Confusion Matrices &amp; Length Analysis
        </h3>
        <div className="grid w-full gap-5 lg:grid-cols-2">
          {PLOTS.map((plot) => (
            <div
              key={plot.file}
              className="group overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/70 shadow-lg shadow-slate-950/40 transition hover:border-slate-600"
            >
              <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
                <div>
                  <h4 className="text-sm font-semibold text-white">{plot.title}</h4>
                  <p className="mt-0.5 text-xs text-slate-400">{plot.caption}</p>
                </div>
                <button
                  type="button"
                  onClick={() => setZoomedPlot(plot)}
                  className="rounded-lg border border-slate-700 bg-slate-950/60 p-1.5 text-slate-300 transition hover:border-sky-400 hover:text-white"
                  title="Expand plot"
                >
                  <Maximize2 className="h-4 w-4" />
                </button>
              </div>
              <div className="bg-white p-3">
                <img
                  src={`/artifacts/plots/${plot.file}`}
                  alt={plot.title}
                  className="h-auto w-full cursor-zoom-in rounded object-contain"
                  onClick={() => setZoomedPlot(plot)}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Per Class & Length Bucket Tables */}
      <div className="grid w-full gap-6 2xl:grid-cols-12">
        <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/70 shadow-lg shadow-slate-950/40 2xl:col-span-7">
          <div className="border-b border-slate-800 px-5 py-4">
            <h3 className="text-sm font-semibold text-white">Per Class Held Out Test Performance</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/75 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3 text-right">Support</th>
                  <th className="px-4 py-3 text-right text-orange-300">RNN Prec</th>
                  <th className="px-4 py-3 text-right text-orange-300">RNN Rec</th>
                  <th className="px-4 py-3 text-right text-orange-300">RNN F1</th>
                  <th className="px-4 py-3 text-right text-sky-300">LSTM Prec</th>
                  <th className="px-4 py-3 text-right text-sky-300">LSTM Rec</th>
                  <th className="px-4 py-3 text-right text-sky-300">LSTM F1</th>
                  <th className="px-4 py-3 text-right">F1 Gain</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono">
                {metrics.classes.map((cls) => {
                  const r = rnn.test.per_class[cls];
                  const l = lstm.test.per_class[cls];
                  const d = (l?.f1 ?? 0) - (r?.f1 ?? 0);
                  return (
                    <tr key={cls} className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-sans font-medium text-white">{cls}</td>
                      <td className="px-4 py-3 text-right text-slate-400">{l?.support ?? 0}</td>
                      <td className="px-4 py-3 text-right text-slate-300">{pct(r?.precision)}</td>
                      <td className="px-4 py-3 text-right text-slate-300">{pct(r?.recall)}</td>
                      <td className="px-4 py-3 text-right font-semibold text-orange-300">{pct(r?.f1)}</td>
                      <td className="px-4 py-3 text-right text-slate-300">{pct(l?.precision)}</td>
                      <td className="px-4 py-3 text-right text-slate-300">{pct(l?.recall)}</td>
                      <td className="px-4 py-3 text-right font-semibold text-sky-300">{pct(l?.f1)}</td>
                      <td
                        className={`px-4 py-3 text-right font-semibold ${
                          d > 0.005 ? "text-emerald-400" : d < -0.005 ? "text-rose-400" : "text-slate-400"
                        }`}
                      >
                        {d >= 0 ? "+" : ""}
                        {(d * 100).toFixed(1)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {lstm.test.length_buckets.length > 0 && (
          <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/70 shadow-lg shadow-slate-950/40 2xl:col-span-5">
            <div className="border-b border-slate-800 px-5 py-4">
              <h3 className="text-sm font-semibold text-white">Performance by Sequence Length Bucket</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 bg-slate-950/75 text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Length Bucket</th>
                    <th className="px-4 py-3 text-right">n</th>
                    <th className="px-4 py-3 text-right text-orange-300">RNN Acc</th>
                    <th className="px-4 py-3 text-right text-orange-300">RNN F1</th>
                    <th className="px-4 py-3 text-right text-sky-300">LSTM Acc</th>
                    <th className="px-4 py-3 text-right text-sky-300">LSTM F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono">
                  {lstm.test.length_buckets.map((lb, idx) => {
                    const rb = rnn.test.length_buckets[idx];
                    return (
                      <tr key={lb.bucket} className="hover:bg-slate-800/40">
                        <td className="px-4 py-3 font-sans font-medium text-white">{lb.bucket}</td>
                        <td className="px-4 py-3 text-right text-slate-400">{lb.n}</td>
                        <td className="px-4 py-3 text-right text-slate-300">{pct(rb?.accuracy)}</td>
                        <td className="px-4 py-3 text-right font-semibold text-orange-300">{pct(rb?.macro_f1)}</td>
                        <td className="px-4 py-3 text-right text-slate-300">{pct(lb.accuracy)}</td>
                        <td className="px-4 py-3 text-right font-semibold text-sky-300">{pct(lb.macro_f1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Lightbox Modal */}
      {zoomedPlot && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 p-4 backdrop-blur-sm"
          onClick={() => setZoomedPlot(null)}
        >
          <div
            className="max-h-[92vh] w-full max-w-6xl overflow-auto rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h4 className="text-base font-semibold text-white">{zoomedPlot.title}</h4>
                <p className="text-xs text-slate-400">{zoomedPlot.caption}</p>
              </div>
              <button
                type="button"
                onClick={() => setZoomedPlot(null)}
                className="rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="rounded-xl bg-white p-3">
              <img src={`/artifacts/plots/${zoomedPlot.file}`} alt={zoomedPlot.title} className="h-auto w-full" />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
