"use client";

import { useCallback, useEffect, useState } from "react";
import { BarChart3, Database, Download, ExternalLink, FileText, GitBranch, Layers, NotebookText, Package, PlayCircle, SearchCode, Sparkles } from "lucide-react";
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

const PROJECT_LINKS: Array<{
  label: string;
  href: string;
  icon: typeof GitBranch;
  downloadName?: string;
}> = [
  {
    label: "GitHub",
    href: "https://github.com/M-codeR-UMER/issue-pilot",
    icon: GitBranch,
  },
  {
    label: "Model Weights (v1.0.0)",
    href: "https://github.com/M-codeR-UMER/issue-pilot/releases/tag/v1.0.0",
    icon: Package,
  },
  {
    label: "Kaggle Notebook",
    href: "https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch",
    icon: NotebookText,
  },
  {
    label: "Dataset",
    href: "https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data",
    icon: Database,
  },
  {
    label: "Technical Report",
    href: "/artifacts/Issue_Pilot_Technical_Report.docx",
    icon: FileText,
    downloadName: "Issue_Pilot_Technical_Report.docx",
  },
  {
    label: "Demo Video",
    href: "https://youtu.be/cDBJT4Rz_9g",
    icon: PlayCircle,
  },
];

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
    <div className="flex min-h-screen w-full flex-col px-4 py-6 sm:px-6 lg:px-10 xl:px-12">
      {/* Header */}
      <header className="mb-6 flex w-full flex-wrap items-center justify-between gap-4 border-b border-slate-800/90 pb-5">
        <div className="flex items-center gap-3.5">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl border border-sky-400/30 bg-gradient-to-br from-sky-500/20 to-orange-500/20 text-sky-300 shadow-lg shadow-sky-950/50">
            <GitBranch className="h-5 w-5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-xl font-bold tracking-tight text-white sm:text-2xl">Issue Pilot</h1>
              <span className="rounded-full border border-slate-700/80 bg-slate-900/90 px-2.5 py-0.5 font-mono text-[11px] font-medium text-slate-300">
                PyTorch From Scratch
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400 sm:text-sm">
              Basic RNN vs LSTM Sequence Classification on Self Collected GitHub Issues · Browser ONNX Inference
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PROJECT_LINKS.map((link) => (
            <a
              key={link.label}
              href={link.href}
              {...(link.downloadName
                ? { download: link.downloadName }
                : { target: "_blank", rel: "noreferrer" })}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/75 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-sky-500/50 hover:bg-slate-800/90 hover:text-white"
            >
              <link.icon className="h-3.5 w-3.5 text-sky-400" />
              {link.label}
              {link.downloadName ? (
                <Download className="h-3 w-3 opacity-75" />
              ) : (
                <ExternalLink className="h-3 w-3 opacity-60" />
              )}
            </a>
          ))}
        </div>
      </header>

      {/* Uniform Full Width Navigation Bar */}
      <nav
        className="mb-6 flex w-full flex-wrap items-center gap-2 rounded-2xl border border-slate-800/90 bg-slate-900/60 p-1.5"
        aria-label="Issue Pilot views"
      >
        {tabs.map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex flex-1 items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition sm:flex-none sm:text-sm ${
                active
                  ? "border border-sky-400/50 bg-sky-500/15 text-white shadow-sm shadow-sky-500/15"
                  : "border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-100"
              }`}
            >
              <tab.icon className={`h-4 w-4 ${active ? "text-sky-300" : "text-slate-500"}`} />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Active View */}
      <main className="w-full flex-1">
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
      <footer className="mt-10 w-full border-t border-slate-800/90 pt-5 text-xs text-slate-400">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <strong className="text-slate-200">Issue Pilot</strong> · Muhammad Alber · su92-bscsm-f23-353 · BSCS-7A
          </div>
          <div className="font-mono text-[11px] text-slate-500">
            Client side WebAssembly inference via ONNX Runtime Web · Zero pretrained models
          </div>
        </div>
      </footer>
    </div>
  );
}
