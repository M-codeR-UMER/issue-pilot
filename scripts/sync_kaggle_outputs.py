"""
Distribute the Kaggle training artifacts into the repository (Phase B).

Input  : kaggle_outputs.zip in the repo root (preferred) or an extracted kaggle_outputs/ folder.
Output :
  models/                 <- *.pt, *.onnx, vocab.json
  results/                <- metrics_comparison.json, training_history.json, example_predictions.json
  results/plots/          <- *.png
  web/public/artifacts/   <- *.onnx, vocab.json, JSON metrics/predictions, plots/, dataset_stats.json,
                             sample_issues.json (held out test presets), manifest.json

The script can also be run before Kaggle training (Phase A); it then only publishes the dataset
statistics and test set presets so the web app can show the dataset tab.

Usage
  python scripts/sync_kaggle_outputs.py                 # auto detect zip or folder
  python scripts/sync_kaggle_outputs.py --zip path/to/kaggle_outputs.zip
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
WEB_ARTIFACTS = ROOT / "web" / "public" / "artifacts"
PROCESSED = ROOT / "data" / "processed"

MODEL_FILES = ["rnn_weights.pt", "lstm_weights.pt", "rnn_model.onnx", "lstm_model.onnx", "vocab.json"]
RESULT_FILES = ["metrics_comparison.json", "training_history.json", "example_predictions.json"]
WEB_FILES = ["rnn_model.onnx", "lstm_model.onnx", "vocab.json", *RESULT_FILES]


def locate_source(zip_arg: str | None, dir_arg: str | None) -> tuple[Path | None, tempfile.TemporaryDirectory | None]:
    """Return the folder that directly contains the artifacts (and a temp dir handle to clean up)."""
    if dir_arg:
        return find_artifact_root(Path(dir_arg)), None
    zip_path = Path(zip_arg) if zip_arg else ROOT / "kaggle_outputs.zip"
    if zip_path.exists():
        tmp = tempfile.TemporaryDirectory(prefix="kaggle_outputs_")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp.name)
        print(f"Extracted {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)")
        return find_artifact_root(Path(tmp.name)), tmp
    folder = ROOT / "kaggle_outputs"
    if folder.exists():
        return find_artifact_root(folder), None
    return None, None


def find_artifact_root(base: Path) -> Path | None:
    hits = sorted(base.rglob("metrics_comparison.json"), key=lambda p: len(p.parts))
    return hits[0].parent if hits else None


def copy(src: Path, dst_dir: Path) -> bool:
    if not src.exists():
        print(f"  missing  {src.name}")
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)
    print(f"  copied   {src.name:<28} -> {dst_dir.relative_to(ROOT)}")
    return True


def publish_dataset_assets(n_per_class: int = 3) -> dict:
    """Copy dataset stats and build held out test presets (text + true label only, no predictions)."""
    info = {"dataset_stats": False, "sample_issues": 0}
    WEB_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    stats = PROCESSED / "dataset_stats.json"
    if stats.exists():
        shutil.copy2(stats, WEB_ARTIFACTS / "dataset_stats.json")
        info["dataset_stats"] = True
        print("  copied   dataset_stats.json           -> web/public/artifacts")
    test_csv = PROCESSED / "test.csv"
    if test_csv.exists():
        df = pd.read_csv(test_csv, encoding="utf-8", encoding_errors="replace", keep_default_na=False)
        filtered = df[(df["n_tokens"] >= 20) & (df["n_tokens"] <= 400)]
        source_df = filtered if not filtered.empty else df
        groups = [
            g.sample(n=min(len(g), n_per_class), random_state=42)
            for _, g in source_df.groupby("label", sort=False)
        ]
        samples = pd.concat(groups, ignore_index=True) if groups else source_df.head(0)
        records = [{"id": r.id, "url": r.url, "repo": r.repo, "title": r.title, "body": r.body_clean[:2500],
                    "true_label": r.label, "n_tokens": int(r.n_tokens)} for r in samples.itertuples()]
        (WEB_ARTIFACTS / "sample_issues.json").write_text(
            json.dumps({"source": "data/processed/test.csv (held out)", "samples": records}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        info["sample_issues"] = len(records)
        print(f"  wrote    sample_issues.json ({len(records)} held out test presets)")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", help="path to kaggle_outputs.zip (default: repo root)")
    parser.add_argument("--dir", help="path to an extracted kaggle_outputs folder")
    args = parser.parse_args()

    manifest: dict = {"synced_at": datetime.now(timezone.utc).isoformat(), "models_available": False,
                      "results_available": False, "files": []}
    print("Publishing dataset assets ...")
    manifest.update(publish_dataset_assets())

    src, tmp = locate_source(args.zip, args.dir)
    if src is None:
        print("\nNo Kaggle outputs found (expected kaggle_outputs.zip or kaggle_outputs/ in the repo root).")
        print("Phase A mode: only dataset assets were published.")
    else:
        print(f"\nSyncing Kaggle artifacts from {src} ...")
        metrics = json.loads((src / "metrics_comparison.json").read_text(encoding="utf-8"))
        if metrics.get("quick_run"):
            sys.exit("Refusing to sync: these artifacts come from a QUICK_RUN smoke test, not real training.")
        for name in MODEL_FILES:
            copy(src / name, MODELS_DIR)
        for name in RESULT_FILES:
            copy(src / name, RESULTS_DIR)
        for name in WEB_FILES:
            if copy(src / name, WEB_ARTIFACTS):
                manifest["files"].append(name)
        for png in sorted((src / "plots").glob("*.png")):
            copy(png, RESULTS_DIR / "plots")
            copy(png, WEB_ARTIFACTS / "plots")
            manifest["files"].append(f"plots/{png.name}")
        manifest["models_available"] = all((WEB_ARTIFACTS / f).exists() for f in ["rnn_model.onnx", "lstm_model.onnx", "vocab.json"])
        manifest["results_available"] = all((WEB_ARTIFACTS / f).exists() for f in RESULT_FILES)
        manifest["trained_at"] = metrics.get("generated_at")
        manifest["device"] = metrics.get("environment", {}).get("device")
        if tmp:
            tmp.cleanup()

    (WEB_ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nmanifest.json -> models_available={manifest['models_available']} "
          f"results_available={manifest['results_available']}")


if __name__ == "__main__":
    main()
