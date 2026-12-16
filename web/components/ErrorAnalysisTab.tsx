"use client";

import { useMemo, useState } from "react";
import { ArrowUpRight, CheckCircle2, ExternalLink, Filter, Search, XCircle } from "lucide-react";
import type {
  ExampleGroup,
  ExamplePrediction,
  ExamplePredictionsPayload,
  SampleIssue,
} from "@/lib/types";

interface Props {
  payload: ExamplePredictionsPayload | null;
  samples: SampleIssue[];
  onLoadIntoClassifier: (issue: {
    title: string;
    body: string;
    trueLabel: string;
    id: string;
    url: string;
  }) => void;
}

const FILTERS: Array<{ id: "all" | ExampleGroup; label: string; tone: string }> = [
  { id: "all", label: "All Curated Examples", tone: "border-slate-600 text-slate-200" },
  { id: "lstm_correct_rnn_wrong", label: "LSTM Wins", tone: "border-sky-500/40 text-sky-300" },
  { id: "both_correct", label: "Both Correct", tone: "border-emerald-500/40 text-emerald-300" },
  { id: "rnn_correct_lstm_wrong", label: "RNN Wins", tone: "border-orange-500/40 text-orange-300" },
  { id: "both_wrong", label: "Both Struggled", tone: "border-rose-500/40 text-rose-300" },
];

const GROUP_BADGE: Record<ExampleGroup, { label: string; cls: string }> = {
  lstm_correct_rnn_wrong: { label: "LSTM Wins", cls: "border-sky-500/40 bg-sky-500/15 text-sky-300" },
  both_correct: { label: "Both Correct", cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300" },
  rnn_correct_lstm_wrong: { label: "RNN Wins", cls: "border-orange-500/40 bg-orange-500/15 text-orange-300" },
  both_wrong: { label: "Both Struggled", cls: "border-rose-500/40 bg-rose-500/15 text-rose-300" },
};

function topProbs(probs: Record<string, number>) {
  return Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
}

export default function ErrorAnalysisTab({ payload, samples, onLoadIntoClassifier }: Props) {
  const [filter, setFilter] = useState<"all" | ExampleGroup>("all");
  const [query, setQuery] = useState("");

  const filtered = useMemo<ExamplePrediction[]>(() => {
    if (!payload) return [];
    return payload.examples.filter((ex) => {
      if (filter !== "all" && ex.group !== filter) return false;
      if (query.trim()) {
        const q = query.toLowerCase();
        return (
          ex.title.toLowerCase().includes(q) ||
          ex.true_label.toLowerCase().includes(q) ||
          ex.repo.toLowerCase().includes(q) ||
          ex.text_preview.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [payload, filter, query]);

  if (!payload || payload.examples.length === 0) {
    return (
      <div className="space-y-5">
        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-5 text-sm text-amber-100">
          <div className="font-semibold text-amber-200">
            Phase A Preview: Held Out Test Issues (Model Predictions Pending Phase B)
          </div>
          <p className="mt-1 text-xs text-amber-100/80">
            Once <code className="rounded bg-slate-900 px-1 py-0.5 font-mono">kaggle_outputs.zip</code> is synced,
            this explorer displays categorized Basic RNN vs LSTM predictions (&ldquo;LSTM Wins&rdquo;, &ldquo;Both
            Correct&rdquo;, &ldquo;RNN Wins&rdquo;, &ldquo;Both Struggled&rdquo;) with full probability distributions
            and qualitative error explanations.
          </p>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {samples.map((s) => (
            <div key={s.id} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex items-start justify-between gap-2">
                <span className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-xs font-semibold text-sky-300">
                  {s.true_label}
                </span>
                <span className="font-mono text-xs text-slate-400">{s.n_tokens} tokens</span>
              </div>
              <h3 className="mt-2.5 text-sm font-semibold text-white">{s.title}</h3>
              <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-slate-400">{s.body}</p>
              <div className="mt-3 flex items-center justify-between border-t border-slate-800 pt-2.5 text-xs">
                <a
                  href={s.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-slate-400 hover:text-sky-300"
                >
                  {s.id}
                  <ExternalLink className="h-3 w-3" />
                </a>
                <button
                  type="button"
                  onClick={() =>
                    onLoadIntoClassifier({
                      title: s.title,
                      body: s.body,
                      trueLabel: s.true_label,
                      id: s.id,
                      url: s.url,
                    })
                  }
                  className="inline-flex items-center gap-1 font-medium text-sky-300 hover:text-sky-200"
                >
                  Load in Classifier
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-wrap items-center gap-2">
          <Filter className="h-4 w-4 text-slate-400" />
          {FILTERS.map((f) => {
            const totalTestCount = f.id === "all" ? null : payload.group_counts[f.id];
            const active = filter === f.id;
            return (
              <button
                key={f.id}
                type="button"
                onClick={() => setFilter(f.id)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "border-sky-400 bg-sky-500/20 text-white"
                    : `${f.tone} bg-slate-950/60 hover:bg-slate-800`
                }`}
              >
                {f.label}
                {totalTestCount !== null && (
                  <span className="ml-1.5 font-mono text-[11px] opacity-75">({totalTestCount} in test)</span>
                )}
              </button>
            );
          })}
        </div>

        <div className="relative min-w-[220px] flex-1 sm:max-w-xs">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by repo, label, or text..."
            className="w-full rounded-xl border border-slate-700 bg-slate-950/80 py-1.5 pl-8 pr-3 text-xs text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Curated Example Cards */}
      <div className="grid gap-4 lg:grid-cols-2">
        {filtered.map((ex) => {
          const badge = GROUP_BADGE[ex.group];
          return (
            <div key={ex.id} className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${badge.cls}`}>
                      {badge.label}
                    </span>
                    <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 text-[11px] font-medium text-slate-200">
                      True: {ex.true_label}
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400">
                    {ex.n_tokens} tok · {ex.length_bucket}
                  </span>
                </div>

                <h3 className="mt-3 text-sm font-semibold text-white">{ex.title}</h3>
                <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-slate-400">{ex.text_preview}</p>

                {/* Model Comparison Boxes */}
                <div className="mt-4 grid grid-cols-2 gap-3">
                  {(
                    [
                      { key: "rnn", title: "Basic RNN", detail: ex.rnn, color: "text-orange-300" },
                      { key: "lstm", title: "LSTM", detail: ex.lstm, color: "text-sky-300" },
                    ] as const
                  ).map((m) => (
                    <div key={m.key} className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className={`font-semibold ${m.color}`}>{m.title}</span>
                        {m.detail.correct ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-rose-400" />
                        )}
                      </div>
                      <div className="mt-1 text-xs font-semibold text-white">{m.detail.pred}</div>
                      <div className="mt-2 space-y-1">
                        {topProbs(m.detail.probs).map(([lbl, p]) => (
                          <div key={lbl} className="flex items-center justify-between text-[10px] text-slate-400">
                            <span className="truncate pr-2">{lbl}</span>
                            <span className="font-mono">{(p * 100).toFixed(0)}%</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Error Analysis Explanation */}
                <div className="mt-3 rounded-xl border border-slate-800/80 bg-slate-950/50 p-3 text-xs leading-relaxed text-slate-300">
                  {ex.analysis}
                </div>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3 text-xs">
                <a
                  href={ex.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-slate-400 hover:text-sky-300"
                >
                  {ex.id}
                  <ExternalLink className="h-3 w-3" />
                </a>
                <button
                  type="button"
                  onClick={() =>
                    onLoadIntoClassifier({
                      title: ex.title,
                      body: ex.body,
                      trueLabel: ex.true_label,
                      id: ex.id,
                      url: ex.url,
                    })
                  }
                  className="inline-flex items-center gap-1 font-medium text-sky-300 hover:text-sky-200"
                >
                  Test Live in Browser
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
