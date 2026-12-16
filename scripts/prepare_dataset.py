"""
Prepare the Issue Pilot sequence classification dataset.

Pipeline
  raw JSON (data/raw/*__*.json)
    -> drop invalid/spam issues and issues without a mappable label
    -> deterministic label mapping (label_mapping.py, priority based)
    -> text cleaning (text_preprocessing.py): <CODE>, <URL>, template boilerplate removal
    -> title + body concatenation, empty / too short removal
    -> deduplication (repo#number, then exact cleaned text)
    -> rare class handling (--min-samples-per-class, --rare-strategy fold|drop)
    -> stratified 70/15/15 split with seed 42
    -> data/processed/{train,val,test}.csv + dataset_stats.json + data/DATA_CARD.md

Example
  python scripts/prepare_dataset.py --min-samples-per-class 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_mapping import (  # noqa: E402
    CANONICAL_CLASSES,
    CATEGORY_RULES,
    EXCLUDED_LABELS,
    OTHER_CLASS,
    PRIORITY,
    resolve_categories,
    should_drop_issue,
)
from text_preprocessing import PREPROCESSING_RULES, clean_text, strip_title_prefix, tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
DATA_CARD = ROOT / "data" / "DATA_CARD.md"

log = logging.getLogger("prepare_dataset")


def load_raw() -> pd.DataFrame:
    rows = []
    files = sorted(RAW_DIR.glob("*__*.json"))
    if not files:
        sys.exit(f"No raw files found in {RAW_DIR}. Run scripts/collect_issues.py first.")
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        rows.extend(payload.get("issues", []))
        log.info("loaded %5d issues from %s", payload.get("n_issues", 0), path.name)
    return pd.DataFrame(rows)


def stratified_split(df: pd.DataFrame, seed: int, val_frac: float, test_frac: float) -> dict[str, pd.DataFrame]:
    """Deterministic per class shuffle and split (no sklearn dependency)."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for label in sorted(df["label"].unique()):
        idx = df.index[df["label"] == label].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n_val = int(round(len(idx) * val_frac))
        n_test = int(round(len(idx) * test_frac))
        parts["test"].extend(idx[:n_test])
        parts["val"].extend(idx[n_test:n_test + n_val])
        parts["train"].extend(idx[n_test + n_val:])
    out = {}
    for name, ids in parts.items():
        split = df.loc[ids].copy()
        split = split.iloc[rng.permutation(len(split))].reset_index(drop=True)
        out[name] = split
    return out


def length_stats(series: pd.Series) -> dict:
    if series.empty:
        return {}
    return {
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "p95": round(float(series.quantile(0.95)), 2),
        "min": int(series.min()),
        "max": int(series.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-samples-per-class", type=int, default=50)
    parser.add_argument("--rare-strategy", choices=["fold", "drop"], default="fold",
                        help="fold rare classes into 'Other' or drop them")
    parser.add_argument("--max-per-class", type=int, default=0, help="optional cap per class (0 = no cap)")
    parser.add_argument("--min-tokens", type=int, default=5, help="drop issues shorter than this")
    parser.add_argument("--keep-title-prefixes", action="store_true",
                        help="keep label leaking prefixes like 'BUG:' in titles")
    parser.add_argument("--drop-ambiguous", action="store_true",
                        help="drop issues whose labels map to more than one category")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    counts: dict[str, int] = {}

    df = load_raw()
    counts["raw_issues"] = len(df)
    df["raw_labels"] = df["raw_labels"].apply(lambda v: list(v) if isinstance(v, list) else [])

    df = df[~df["raw_labels"].apply(should_drop_issue)]
    counts["after_dropping_invalid_spam"] = len(df)

    resolved = df["raw_labels"].apply(resolve_categories)
    df["label"] = resolved.apply(lambda r: r[0])
    df["candidate_labels"] = resolved.apply(lambda r: r[1])
    df = df[df["label"].notna()]
    counts["after_label_mapping"] = len(df)
    counts["multi_category_issues_resolved_by_priority"] = int((df["candidate_labels"].str.len() > 1).sum())
    if args.drop_ambiguous:
        df = df[df["candidate_labels"].str.len() == 1]
        counts["after_dropping_ambiguous"] = len(df)

    df = df.drop_duplicates(subset=["repo", "number"])
    counts["after_issue_id_dedup"] = len(df)

    # text = cleaned title (label leaking prefix removed) + " " + cleaned body
    # (identical to text_preprocessing.build_issue_text and the browser port)
    df["title_clean"] = df["title"].apply(clean_text)
    if not args.keep_title_prefixes:
        df["title_clean"] = df["title_clean"].apply(lambda s: strip_title_prefix(s).strip())
    df["body_clean"] = df["body"].apply(clean_text)
    df["text"] = (df["title_clean"] + " " + df["body_clean"]).str.strip()
    df["n_tokens"] = df["text"].apply(lambda s: len(tokenize(s)))
    df = df[df["n_tokens"] >= args.min_tokens]
    counts["after_short_or_empty_removal"] = len(df)

    df["_dedup_key"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"])
    counts["after_text_dedup"] = len(df)

    # ---- rare class handling --------------------------------------------------------------
    class_counts = df["label"].value_counts()
    rare = sorted(c for c, n in class_counts.items() if n < args.min_samples_per_class)
    warnings: list[str] = []
    if rare:
        msg = (f"Classes below {args.min_samples_per_class} samples: "
               + ", ".join(f"{c} ({class_counts[c]})" for c in rare)
               + f" -> strategy '{args.rare_strategy}'")
        log.warning(msg)
        warnings.append(msg)
        if args.rare_strategy == "fold":
            df.loc[df["label"].isin(rare), "label"] = OTHER_CLASS
            n_other = int((df["label"] == OTHER_CLASS).sum())
            if n_other < args.min_samples_per_class:
                msg = f"'Other' still has only {n_other} samples -> dropped"
                log.warning(msg)
                warnings.append(msg)
                df = df[df["label"] != OTHER_CLASS]
        else:
            df = df[~df["label"].isin(rare)]
    counts["after_rare_class_handling"] = len(df)

    if args.max_per_class > 0:
        df = pd.concat(
            [g.sample(n=min(len(g), args.max_per_class), random_state=args.seed) for _, g in df.groupby("label", sort=False)],
            ignore_index=True,
        )
        counts["after_max_per_class_cap"] = len(df)

    order = CANONICAL_CLASSES + [OTHER_CLASS]
    classes = [c for c in order if c in set(df["label"])]
    label2id = {c: i for i, c in enumerate(classes)}
    df["label_id"] = df["label"].map(label2id)
    df["id"] = df["repo"] + "#" + df["number"].astype(str)
    df["raw_labels"] = df["raw_labels"].apply(lambda v: ";".join(v))
    df = df.reset_index(drop=True)

    splits = stratified_split(df, args.seed, args.val_frac, args.test_frac)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["id", "repo", "number", "title", "body_clean", "text", "label", "label_id", "n_tokens",
            "raw_labels", "url", "created_at"]
    for name, split in splits.items():
        split[cols].to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8")
        log.info("%-5s -> %5d rows | %s", name, len(split), OUT_DIR / f"{name}.csv")

    # ---- statistics -------------------------------------------------------------------------
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "split_fractions": {"train": round(1 - args.val_frac - args.test_frac, 2),
                            "val": args.val_frac, "test": args.test_frac},
        "classes": classes,
        "label2id": label2id,
        "n_total": len(df),
        "n_per_split": {k: len(v) for k, v in splits.items()},
        "class_distribution": {
            name: {c: int((split["label"] == c).sum()) for c in classes} for name, split in splits.items()
        },
        "class_distribution_total": {c: int((df["label"] == c).sum()) for c in classes},
        "token_length": {
            "overall": length_stats(df["n_tokens"]),
            "per_class": {c: length_stats(df.loc[df["label"] == c, "n_tokens"]) for c in classes},
            "pct_longer_than_256": round(float((df["n_tokens"] > 256).mean() * 100), 2),
        },
        "per_repo": {
            repo: {"n": int(len(g)), "classes": {c: int(n) for c, n in g["label"].value_counts().items()}}
            for repo, g in df.groupby("repo")
        },
        "filtering_counts": counts,
        "warnings": warnings,
        "options": vars(args),
        "preprocessing": PREPROCESSING_RULES,
        "top_raw_labels": dict(Counter(l for v in df["raw_labels"] for l in v.split(";") if l).most_common(40)),
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    write_data_card(stats)
    log.info("Final classes (%d): %s", len(classes), classes)
    log.info("dataset_stats.json and DATA_CARD.md written")


def write_data_card(stats: dict) -> None:
    classes = stats["classes"]
    lines = [
        "# Issue Pilot Data Card",
        "",
        f"*Auto generated by `scripts/prepare_dataset.py` on {stats['generated_at']}.*",
        "",
        "## 1. Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        "| Task | Multi class sequence classification of GitHub issues (title + body) |",
        f"| Total labeled issues | {stats['n_total']} |",
        f"| Classes | {len(classes)}: {', '.join(classes)} |",
        f"| Repositories | {len(stats['per_repo'])} |",
        f"| Split (seed {stats['seed']}) | train {stats['n_per_split']['train']} / val {stats['n_per_split']['val']} / test {stats['n_per_split']['test']} (stratified 70/15/15) |",
        f"| Token length (mean / median / p95) | {stats['token_length']['overall'].get('mean')} / {stats['token_length']['overall'].get('median')} / {stats['token_length']['overall'].get('p95')} |",
        f"| Issues longer than 256 tokens | {stats['token_length']['pct_longer_than_256']}% |",
        "",
        "## 2. Collection Process",
        "",
        "* Source: public GitHub repositories, collected with the authenticated GitHub CLI (`gh api`) by `scripts/collect_issues.py`.",
        "* Label targeted collection: for each repository the label list is fetched, labels that map to an Issue Pilot category are kept, and issues are paged per label via the GitHub Search API (`is:issue label:\"<name>\"`, 100 per page) with a per label and per repository quota to limit class imbalance.",
        "* Pull requests are excluded both server side (`is:issue`) and locally (any item containing a `pull_request` key is dropped).",
        "* Rate limits are handled by reading `gh api rate_limit` and sleeping until the reset time; transient errors use exponential backoff.",
        "* Raw data is stored per repository in `data/raw/<owner>__<repo>.json` plus a combined `data/raw/issues_raw.csv` (UTF-8).",
        "",
        "## 3. Label Mapping Rules",
        "",
        "Raw labels are lowercased, emoji and decorations are removed, type namespaces (`type:`, `kind/`, `t:`) are unwrapped, and module/area/status/priority namespaces are ignored. Each normalized label is matched against whole word regex rules:",
        "",
        "| Category | Regex rule (on normalized label) |",
        "|---|---|",
    ]
    for cat in CANONICAL_CLASSES:
        lines.append(f"| {cat} | `{CATEGORY_RULES[cat].pattern}` |")
    lines += [
        "",
        f"* Multi category issues are resolved by priority (most specific first): {' > '.join(PRIORITY)}.",
        f"* Excluded workflow labels: {', '.join(sorted(EXCLUDED_LABELS))}. Note: `help wanted` is a maintainer call for contributors, not a support request, so it is not mapped to Question / Support.",
        "* Issues labeled `invalid` or `spam` are dropped.",
        f"* Rare classes (< {stats['options']['min_samples_per_class']} samples) use strategy `{stats['options']['rare_strategy']}`.",
        "",
        "## 4. Cleaning Pipeline",
        "",
    ]
    lines += [f"{i}. {s}" for i, s in enumerate(stats["preprocessing"]["steps"], 1)]
    lines += [
        "",
        f"Tokenizer: lowercase + regex `{stats['preprocessing']['tokenizer']['token_pattern']}` (identical in Python and the browser).",
        "",
        "## 5. Filtering Counts",
        "",
        "| Stage | Rows |",
        "|---|---|",
    ]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in stats["filtering_counts"].items()]
    lines += ["", "## 6. Class Distribution", "", "| Class | Train | Val | Test | Total |", "|---|---|---|---|---|"]
    for c in classes:
        d = stats["class_distribution"]
        lines.append(f"| {c} | {d['train'][c]} | {d['val'][c]} | {d['test'][c]} | {stats['class_distribution_total'][c]} |")
    lines += ["", "## 7. Per Repository Breakdown", "", "| Repository | Issues | Classes |", "|---|---|---|"]
    for repo, info in sorted(stats["per_repo"].items()):
        lines.append(f"| {repo} | {info['n']} | {', '.join(f'{k}: {v}' for k, v in info['classes'].items())} |")
    lines += ["", "## 8. Token Length per Class", "", "| Class | Mean | Median | P95 | Max |", "|---|---|---|---|---|"]
    for c in classes:
        s = stats["token_length"]["per_class"][c]
        lines.append(f"| {c} | {s.get('mean')} | {s.get('median')} | {s.get('p95')} | {s.get('max')} |")
    if stats["warnings"]:
        lines += ["", "## 9. Warnings", ""] + [f"* {w}" for w in stats["warnings"]]
    lines += [
        "",
        "## 10. Known Limitations",
        "",
        "* Labels are applied by maintainers and can be noisy or inconsistent across repositories.",
        "* Issue templates (for example `### Describe the bug`) are kept because they are part of the real input, but they correlate with the category; checkbox boilerplate and label leaking title prefixes are removed to reduce shortcut learning.",
        "* Class balance depends on how each repository uses labels; class weighted loss is used during training.",
        "* The vocabulary is fitted on `train.csv` only (in the training notebook) to avoid leakage.",
        "",
    ]
    DATA_CARD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
