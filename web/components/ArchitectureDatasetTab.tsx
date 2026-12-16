"use client";

import { Cpu, Database, GitBranch, Layers, ShieldCheck } from "lucide-react";
import type { DatasetStats, MetricsComparison } from "@/lib/types";

interface Props {
  stats: DatasetStats | null;
  metrics: MetricsComparison | null;
}

export default function ArchitectureDatasetTab({ stats, metrics }: Props) {
  const maxClassCount = stats
    ? Math.max(...Object.values(stats.class_distribution_total), 1)
    : 1;

  return (
    <div className="space-y-6">
      {/* Architecture Side-by-Side */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-orange-500/30 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-orange-300">Basic RNN (nn.RNN from Scratch)</h3>
            <span className="rounded-full border border-orange-500/30 bg-orange-500/10 px-2.5 py-0.5 font-mono text-xs text-orange-200">
              {metrics ? `${metrics.models.rnn.params.toLocaleString()} params` : "tanh cell"}
            </span>
          </div>
          <ol className="mt-4 space-y-2 text-xs text-slate-300">
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              1. nn.Embedding(vocab_size, 128, padding_idx=0)
            </li>
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              2. pack_padded_sequence(emb, true_lengths)
            </li>
            <li className="rounded-lg border border-orange-500/30 bg-orange-950/20 px-3 py-2 font-mono text-orange-200">
              3. nn.RNN(128 -&gt; 128, layers=2, tanh, dropout=0.3)
            </li>
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              4. Last Valid Hidden State h_n[-1] -&gt; Dropout(0.3) -&gt; Linear(128, C)
            </li>
          </ol>
          <p className="mt-3 text-xs leading-relaxed text-slate-400">
            Updates a single hidden state via <code className="font-mono text-slate-200">h_t = tanh(W_ih x_t + W_hh h_(t-1) + b)</code>.
            Repeated Jacobian multiplications during BPTT cause gradients from early title tokens to vanish on long,
            multi paragraph issue bodies.
          </p>
        </div>

        <div className="rounded-2xl border border-sky-500/30 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-sky-300">LSTM (nn.LSTM from Scratch)</h3>
            <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 font-mono text-xs text-sky-200">
              {metrics ? `${metrics.models.lstm.params.toLocaleString()} params` : "4 gates + cell state"}
            </span>
          </div>
          <ol className="mt-4 space-y-2 text-xs text-slate-300">
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              1. nn.Embedding(vocab_size, 128, padding_idx=0)
            </li>
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              2. pack_padded_sequence(emb, true_lengths)
            </li>
            <li className="rounded-lg border border-sky-500/30 bg-sky-950/20 px-3 py-2 font-mono text-sky-200">
              3. nn.LSTM(128 -&gt; 128, layers=2, dropout=0.3)
            </li>
            <li className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono">
              4. Last Valid Hidden State h_n[-1] -&gt; Dropout(0.3) -&gt; Linear(128, C)
            </li>
          </ol>
          <p className="mt-3 text-xs leading-relaxed text-slate-400">
            Adds an explicit memory cell <code className="font-mono text-slate-200">c_t = f_t * c_(t-1) + i_t * g_t</code>{" "}
            controlled by forget, input, and output gates. The additive cell highway preserves long range gradients
            connecting issue titles with late body clues.
          </p>
        </div>
      </div>

      {/* Controlled Parity Badges */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          { icon: ShieldCheck, title: "Zero Pretrained Weights", desc: "Xavier/orthogonal init + custom train only vocab" },
          { icon: Layers, title: "Identical Hyperparameters", desc: "Embed 128, Hidden 128, 2 Layers, Dropout 0.3" },
          { icon: Cpu, title: "Fair Optimization", desc: "AdamW (1e-3), Grad Clip 1.0, ReduceLROnPlateau" },
          { icon: GitBranch, title: "Imbalance Aware", desc: "Inverse frequency class weights + Macro F1 selection" },
        ].map((item) => (
          <div key={item.title} className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
            <item.icon className="h-4 w-4 text-sky-400" />
            <div className="mt-2 text-xs font-semibold text-white">{item.title}</div>
            <div className="mt-0.5 text-xs text-slate-400">{item.desc}</div>
          </div>
        ))}
      </div>

      {/* Dataset Overview */}
      {stats ? (
        <div className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Database className="h-5 w-5 text-sky-400" />
              <div>
                <h3 className="text-base font-semibold text-white">Self Collected GitHub Issues Dataset</h3>
                <p className="text-xs text-slate-400">
                  Stratified 70/15/15 split (seed {stats.seed}) across {Object.keys(stats.per_repo).length} repositories
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2 font-mono text-xs">
              <span className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200">
                Total: {stats.n_total.toLocaleString()}
              </span>
              <span className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-300">
                Train {stats.n_per_split.train} / Val {stats.n_per_split.val} / Test {stats.n_per_split.test}
              </span>
              <span className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-300">
                Median {stats.token_length.overall.median} tok · &gt;256: {stats.token_length.pct_longer_than_256}%
              </span>
            </div>
          </div>

          {/* Class Distribution Bars */}
          <div className="space-y-2.5">
            <div className="text-xs font-medium text-slate-300">Class Distribution (Train / Val / Test)</div>
            {stats.classes.map((cls) => {
              const total = stats.class_distribution_total[cls] ?? 0;
              const tr = stats.class_distribution.train[cls] ?? 0;
              const va = stats.class_distribution.val[cls] ?? 0;
              const te = stats.class_distribution.test[cls] ?? 0;
              const widthPct = (total / maxClassCount) * 100;
              return (
                <div key={cls} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-white">{cls}</span>
                    <span className="font-mono text-slate-400">
                      {total.toLocaleString()} total ({tr} / {va} / {te})
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-sky-500 to-indigo-400"
                      style={{ width: `${Math.max(widthPct, 2)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Per-Repo Breakdown + Preprocessing Steps */}
          <div className="grid gap-5 pt-2 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
              <div className="mb-2.5 text-xs font-semibold text-white">Source Repositories</div>
              <div className="space-y-2 text-xs">
                {Object.entries(stats.per_repo)
                  .sort((a, b) => b[1].n - a[1].n)
                  .map(([repo, info]) => (
                    <div key={repo} className="flex items-center justify-between border-b border-slate-800/60 pb-1.5 last:border-0">
                      <span className="font-mono text-slate-200">{repo}</span>
                      <span className="font-mono text-sky-300">{info.n} issues</span>
                    </div>
                  ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
              <div className="mb-2.5 text-xs font-semibold text-white">Deterministic Text Cleaning Pipeline</div>
              <ol className="list-inside list-decimal space-y-1.5 text-xs text-slate-300">
                {stats.preprocessing.steps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6 text-center text-xs text-slate-400">
          Dataset statistics will appear here once <code className="font-mono">sync_kaggle_outputs.py</code> copies{" "}
          <code className="font-mono">dataset_stats.json</code> into <code className="font-mono">web/public/artifacts/</code>.
        </div>
      )}
    </div>
  );
}
