"""
Automate Kaggle dataset publishing, GPU notebook execution, polling, and output download.

Prerequisites
  1. Kaggle API credentials at %USERPROFILE%\\.kaggle\\kaggle.json (or ~/.kaggle/kaggle.json)
  2. `kaggle` CLI installed (`pip install kaggle`)
  3. Prepared dataset splits in data/processed/{train,val,test}.csv

Usage
  python scripts/run_kaggle_pipeline.py
  python scripts/run_kaggle_pipeline.py --sync   # also run sync_kaggle_outputs.py after download
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
NOTEBOOK = ROOT / "notebooks" / "train_rnn_vs_lstm_kaggle.ipynb"
STAGING = ROOT / ".kaggle_staging"
DATASET_STAGE = STAGING / "dataset"
KERNEL_STAGE = STAGING / "kernel"
OUTPUT_STAGE = STAGING / "output"

DATASET_SLUG = "issue-pilot-dataset"
KERNEL_SLUG = "issue-pilot-rnn-vs-lstm"


def read_kaggle_username() -> str:
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not cfg.exists():
        sys.exit(f"Kaggle credentials not found at {cfg}. Place kaggle.json there first.")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    username = str(data.get("username", "")).strip()
    if not username:
        sys.exit(f"No 'username' field found in {cfg}.")
    return username


def find_kaggle_exe() -> str:
    found = shutil.which("kaggle")
    if found:
        return found
    candidate = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if candidate.exists():
        return str(candidate)
    sys.exit("Could not find `kaggle` CLI. Install it with: pip install kaggle")


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print(">", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr)
    if check and proc.returncode != 0:
        sys.exit(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc


def stage_and_publish_dataset(kaggle_exe: str, username: str) -> str:
    dataset_id = f"{username}/{DATASET_SLUG}"
    for name in ("train.csv", "val.csv", "test.csv"):
        if not (PROCESSED / name).exists():
            sys.exit(f"Missing {PROCESSED / name}. Run scripts/prepare_dataset.py first.")

    if DATASET_STAGE.exists():
        shutil.rmtree(DATASET_STAGE)
    DATASET_STAGE.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "val.csv", "test.csv", "dataset_stats.json"):
        src = PROCESSED / name
        if src.exists():
            shutil.copy2(src, DATASET_STAGE / name)

    meta = {
        "title": "Issue Pilot GitHub Issues Dataset",
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DATASET_STAGE / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    listing = run_cmd([kaggle_exe, "datasets", "list", "--mine", "-v"], check=True)
    exists = dataset_id.lower() in (listing.stdout or "").lower()
    if exists:
        print(f"Dataset {dataset_id} exists -> uploading new version ...")
        run_cmd([kaggle_exe, "datasets", "version", "-p", str(DATASET_STAGE), "-m", "Update Issue Pilot dataset", "--dir-mode", "zip"])
    else:
        print(f"Creating new Kaggle dataset {dataset_id} ...")
        run_cmd([kaggle_exe, "datasets", "create", "-p", str(DATASET_STAGE), "--dir-mode", "zip"])

    print("Waiting 15s for Kaggle to index the dataset ...")
    time.sleep(15)
    return dataset_id


def stage_and_push_kernel(kaggle_exe: str, username: str, dataset_id: str) -> str:
    kernel_id = f"{username}/{KERNEL_SLUG}"
    if not NOTEBOOK.exists():
        sys.exit(f"Notebook not found: {NOTEBOOK}")

    if KERNEL_STAGE.exists():
        shutil.rmtree(KERNEL_STAGE)
    KERNEL_STAGE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NOTEBOOK, KERNEL_STAGE / NOTEBOOK.name)

    meta = {
        "id": kernel_id,
        "title": "Issue Pilot RNN vs LSTM From Scratch",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [dataset_id],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (KERNEL_STAGE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    run_cmd([kaggle_exe, "kernels", "push", "-p", str(KERNEL_STAGE)])
    return kernel_id


def poll_kernel(kaggle_exe: str, kernel_id: str, interval_sec: int = 20, timeout_min: int = 45) -> None:
    deadline = time.time() + timeout_min * 60
    print(f"Polling {kernel_id} every {interval_sec}s (timeout {timeout_min}m) ...")
    while time.time() < deadline:
        proc = run_cmd([kaggle_exe, "kernels", "status", kernel_id], check=False)
        out = ((proc.stdout or "") + " " + (proc.stderr or "")).lower()
        if "complete" in out:
            print("Kaggle GPU kernel completed successfully.")
            return
        if "error" in out or "cancel" in out:
            sys.exit(f"Kaggle kernel did not succeed:\n{proc.stdout}\n{proc.stderr}")
        time.sleep(interval_sec)
    sys.exit(f"Timed out after {timeout_min} minutes waiting for {kernel_id}.")


def download_outputs(kaggle_exe: str, kernel_id: str) -> Path:
    if OUTPUT_STAGE.exists():
        shutil.rmtree(OUTPUT_STAGE)
    OUTPUT_STAGE.mkdir(parents=True, exist_ok=True)
    run_cmd([kaggle_exe, "kernels", "output", kernel_id, "-p", str(OUTPUT_STAGE)])

    zips = list(OUTPUT_STAGE.rglob("kaggle_outputs.zip"))
    if zips:
        dest = ROOT / "kaggle_outputs.zip"
        shutil.copy2(zips[0], dest)
        print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    # Fallback: Kaggle CLI sometimes extracts files directly instead of keeping the zip
    if any(OUTPUT_STAGE.rglob("metrics_comparison.json")):
        dest_dir = ROOT / "kaggle_outputs"
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(OUTPUT_STAGE, dest_dir)
        print(f"Saved extracted outputs to {dest_dir}")
        return dest_dir

    sys.exit(f"Could not locate kaggle_outputs.zip or metrics_comparison.json in {OUTPUT_STAGE}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-dataset", action="store_true", help="skip uploading the dataset")
    parser.add_argument("--poll-interval", type=int, default=20)
    parser.add_argument("--sync", action="store_true", help="run sync_kaggle_outputs.py after download")
    args = parser.parse_args()

    username = read_kaggle_username()
    kaggle_exe = find_kaggle_exe()
    print(f"Kaggle username: {username} | CLI: {kaggle_exe}")

    dataset_id = f"{username}/{DATASET_SLUG}"
    if not args.skip_dataset:
        dataset_id = stage_and_publish_dataset(kaggle_exe, username)

    kernel_id = stage_and_push_kernel(kaggle_exe, username, dataset_id)
    poll_kernel(kaggle_exe, kernel_id, interval_sec=args.poll_interval)
    download_outputs(kaggle_exe, kernel_id)

    if args.sync:
        run_cmd([sys.executable, str(ROOT / "scripts" / "sync_kaggle_outputs.py")])


if __name__ == "__main__":
    main()
