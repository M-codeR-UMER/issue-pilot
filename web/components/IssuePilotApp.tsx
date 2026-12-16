"use client";

import { useCallback, useEffect, useState } from "react";
import { BarChart3, Cpu, GitBranch, Layers, SearchCode, Sparkles } from "lucide-react";
import ArchitectureDatasetTab from "./ArchitectureDatasetTab";
import ComparisonDashboardTab from "./ComparisonDashboardTab";
import ErrorAnalysisTab from "./ErrorAnalysisTab";
import LiveClassifierTab from "./LiveClassifierTab";
import type {
  ArtifactManifest,
  DatasetStats,
  ExamplePredictionsPayload,
  MetricsComparison,
  SampleIssuesPayload,
} from "@/lib/types";

type TabId = "classifier" | "comparison" | "errors" | "architecture";

async function safeFetchJson<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export default function IssuePilotApp() {
  const [activeTab, setActiveTab] = useState<TabId>("classifier");
  const [manifest, setManifest] = useState<ArtifactManifest | null>(null);
  const [metrics, setMetrics] = useState<MetricsComparison | null>(null);
  const [examplesPayload, setExamplesPayload] = useState<ExamplePredictionsPayload | null>(null);
  const [samplesPayload, setSamplesPayload] = useState<SampleIssuesPayload | null>(null);
  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [draftIssue, setDraftIssue] = useState<{
    title: string;
    body: string;
    trueLabel?: string;
    id?: string;
    url?: string;
  } | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      const m = await safeFetchJson<ArtifactManifest>("/artifacts/manifest.json");
      const [stats, samples, met, ex] = await Promise.all([
        safeFetchJson<DatasetStats>("/artifacts/dataset_stats.json"),
        safeFetchJson<SampleIssuesPayload>("/artifacts/sample_issues.json"),
        m?.results_available ? safeFetchJson<MetricsComparison>("/artifacts/metrics_comparison.json") : Promise.resolve(null),
        m?.results_available ? safeFetchJson<ExamplePredictionsPayload>("/artifacts/example_predictions.json") : Promise.resolve(null),
      ]);
      if (!active) return;
      setManifest(m);
      setDatasetStats(stats);
      setSamplesPayload(samples);
      setMetrics(met);
      setExamplesPayload(ex);
      setLoading(false);
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleLoadIntoClassifier = useCallback(
    (issue: { title: string; body: string; trueLabel: string; id: string; url: string }) => {
      setDraftIssue(issue);
      setActiveTab("classifier");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    },
    []
  );

  const handleClearDraft = useCallback(() => setDraftIssue(null), []);

  const tabs: Array<{ id: TabId; label: string; icon: typeof Sparkles }> = [
    { id: "classifier", label: "Live Classifier", icon: Sparkles },
    { id: "comparison", label: "Model Comparison", icon: BarChart3 },
    { id: "errors", label: "Error Analysis", icon: SearchCode },
    { id: "architecture", label: "Architecture & Dataset", icon: Layers },
  ];

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div className="flex items-center gap-3.5">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-sky-400/30 bg-gradient-to-br from-sky-500/20 to-orange-500/20 text-sky-300 shadow-lg shadow-sky-950/50">
            <GitBranch className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl font-bold tracking-tight text-white">Issue Pilot</h1>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-300">
                PyTorch From Scratch
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Basic RNN vs LSTM Sequence Classification on Self Collected GitHub Issues · Browser ONNX Demo
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {loading ? (
            <span className="rounded-full border border-slate-800 bg-slate-900 px-3 py-1 text-slate-400">
              Checking artifacts...
            </span>
          ) : manifest?.models_available ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-medium text-emerald-300">
              <Cpu className="h-3.5 w-3.5" />
              Phase B Live · ONNX Active
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 font-medium text-amber-300">
              <Cpu className="h-3.5 w-3.5" />
              Phase A Ready · Awaiting Kaggle Sync
            </span>
          )}
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="mb-6 flex flex-wrap gap-2" aria-label="Issue Pilot views">
        {tabs.map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-xs font-semibold transition ${
                active
                  ? "border-sky-400/70 bg-sky-500/15 text-white shadow-sm shadow-sky-500/10"
                  : "border-slate-800 bg-slate-900/50 text-slate-400 hover:border-slate-700 hover:text-slate-200"
              }`}
            >
              <tab.icon className={`h-3.5 w-3.5 ${active ? "text-sky-300" : "text-slate-500"}`} />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Active View */}
      <main className="flex-1">
        {activeTab === "classifier" && (
          <LiveClassifierTab
            manifest={manifest}
            examples={examplesPayload?.examples ?? []}
            samples={samplesPayload?.samples ?? []}
            draftIssue={draftIssue}
            onClearDraft={handleClearDraft}
          />
        )}
        {activeTab === "comparison" && <ComparisonDashboardTab manifest={manifest} metrics={metrics} />}
        {activeTab === "errors" && (
          <ErrorAnalysisTab
            payload={examplesPayload}
            samples={samplesPayload?.samples ?? []}
            onLoadIntoClassifier={handleLoadIntoClassifier}
          />
        )}
        {activeTab === "architecture" && <ArchitectureDatasetTab stats={datasetStats} metrics={metrics} />}
      </main>

      {/* Footer */}
      <footer className="mt-10 border-t border-slate-800/80 pt-5 text-xs text-slate-500">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <strong className="text-slate-300">Issue Pilot</strong> · Muhammad Alber · su92-bscsm-f23-353 · BSCS-6A
          </div>
          <div className="font-mono text-[11px]">
            Client side inference powered by ONNX Runtime Web (WASM) · Zero pretrained models
          </div>
        </div>
      </footer>
    </div>
  );
}
