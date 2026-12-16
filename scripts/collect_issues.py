"""
Collect human labeled GitHub issues for Issue Pilot using the authenticated GitHub CLI.

Strategy (label targeted collection):
  1. For every repository, list its labels via `gh api repos/{repo}/labels`.
  2. Keep only labels that map to an Issue Pilot category (see label_mapping.py).
  3. For every relevant label, page through the GitHub search API
     `search/issues?q=repo:{repo} is:issue label:"<label>"` (100 per page). The `is:issue`
     qualifier excludes pull requests server side, and any item that still contains a
     "pull_request" key is dropped as a second safety net.
  4. Deduplicate by issue number per repo and save incremental raw JSON per repo plus a
     combined CSV in data/raw/.

Examples
  Smoke test : python scripts/collect_issues.py --limit-per-repo 50
  Full run   : python scripts/collect_issues.py --limit-per-repo 900 --max-per-label 350
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_mapping import map_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

DEFAULT_REPOS = [
    "fastapi/fastapi",
    "pydantic/pydantic",
    "scikit-learn/scikit-learn",
    "pandas-dev/pandas",
    "pytest-dev/pytest",
    "fastapi/sqlmodel",  # formerly tiangolo/sqlmodel
    "numpy/numpy",
    "matplotlib/matplotlib",
    "python-poetry/poetry",
    "microsoft/vscode",
]

log = logging.getLogger("collect_issues")


class GhError(RuntimeError):
    pass


def run_gh(args: list[str], retries: int = 5) -> object:
    """Run `gh api ...` and return parsed JSON, handling rate limits and transient errors."""
    cmd = ["gh", "api", "-H", "Accept: application/vnd.github+json", *args]
    for attempt in range(1, retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0:
            try:
                return json.loads(proc.stdout or "null")
            except json.JSONDecodeError as exc:
                raise GhError(f"Invalid JSON from gh for {args}: {exc}") from exc
        err = (proc.stderr or proc.stdout or "").strip()
        lowered = err.lower()
        if "rate limit" in lowered or "403" in lowered or "429" in lowered:
            wait_for_rate_limit()
            continue
        if "404" in lowered or "not found" in lowered:
            raise GhError(f"Not found: {args[0]} ({err})")
        backoff = min(60, 2 ** attempt)
        log.warning("gh error (attempt %d/%d): %s | retrying in %ss", attempt, retries, err[:200], backoff)
        time.sleep(backoff)
    raise GhError(f"gh api failed after {retries} attempts: {args}")


def wait_for_rate_limit() -> None:
    """Sleep until the core rate limit resets (uses `gh api rate_limit`)."""
    proc = subprocess.run(
        ["gh", "api", "rate_limit"], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    reset_in = 60
    try:
        resources = json.loads(proc.stdout)["resources"]
        exhausted = [r for r in (resources["core"], resources["search"]) if r["remaining"] == 0]
        if exhausted:
            reset_in = max(5, int(max(r["reset"] for r in exhausted) - time.time()) + 5)
        else:
            log.warning("Secondary rate limit hit, cooling down 60s")
    except Exception:  # noqa: BLE001
        pass
    log.warning("Rate limited. Sleeping %ss ...", reset_in)
    time.sleep(reset_in)


def check_gh_ready() -> None:
    proc = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        sys.exit("GitHub CLI is not authenticated. Run `gh auth login` first.\n" + proc.stderr)
    limits = run_gh(["rate_limit"])
    core = limits["resources"]["core"]  # type: ignore[index]
    log.info("gh authenticated | core rate limit remaining %s/%s", core["remaining"], core["limit"])


def list_relevant_labels(repo: str) -> list[tuple[str, str]]:
    """Return [(label_name, mapped_category)] for labels that map to a category."""
    labels: list[tuple[str, str]] = []
    page = 1
    while True:
        data = run_gh([f"repos/{repo}/labels?per_page=100&page={page}"])
        if not data:
            break
        for item in data:  # type: ignore[union-attr]
            category = map_label(item.get("name", ""))
            if category:
                labels.append((item["name"], category))
        if len(data) < 100:  # type: ignore[arg-type]
            break
        page += 1
    return labels


def to_record(repo: str, item: dict) -> dict:
    return {
        "repo": repo,
        "number": item.get("number"),
        "title": item.get("title") or "",
        "body": item.get("body") or "",
        "state": item.get("state"),
        "state_reason": item.get("state_reason"),
        "raw_labels": [lbl.get("name", "") for lbl in item.get("labels", []) if isinstance(lbl, dict)],
        "created_at": item.get("created_at"),
        "url": item.get("html_url"),
    }


SEARCH_MIN_INTERVAL = 2.2  # search API allows 30 requests/minute when authenticated
_last_search = 0.0


def search_issues(query: str, page: int) -> dict:
    """Call the search API respecting its 30 req/min budget."""
    global _last_search
    wait = SEARCH_MIN_INTERVAL - (time.time() - _last_search)
    if wait > 0:
        time.sleep(wait)
    _last_search = time.time()
    q = urllib.parse.quote(query, safe="")
    return run_gh([f"search/issues?q={q}&sort=created&order=desc&per_page=100&page={page}"])  # type: ignore[return-value]


def collect_repo(repo: str, limit_per_repo: int, max_per_label: int, state: str) -> list[dict]:
    labels = list_relevant_labels(repo)
    if not labels:
        log.warning("[%s] no labels map to Issue Pilot categories, skipping", repo)
        return []
    log.info("[%s] relevant labels: %s", repo, ", ".join(f"{n} -> {c}" for n, c in labels))

    # Round robin quota: give every label a fair share of the per repo budget.
    per_label = max(1, min(max_per_label, -(-limit_per_repo // len(labels))))
    issues: dict[int, dict] = {}
    for name, category in labels:
        if len(issues) >= limit_per_repo:
            break
        got = 0
        page = 1
        query = f'repo:{repo} is:issue label:"{name}"' + ("" if state == "all" else f" state:{state}")
        while got < per_label and len(issues) < limit_per_repo and page <= 10:  # search caps at 1000 hits
            data = search_issues(query, page)
            items = (data or {}).get("items", [])
            if not items:
                break
            for item in items:
                if "pull_request" in item:
                    continue
                number = item.get("number")
                if number in issues:
                    continue
                issues[number] = to_record(repo, item)
                got += 1
                if got >= per_label or len(issues) >= limit_per_repo:
                    break
            if len(items) < 100:
                break
            page += 1
        log.info("[%s] label %-28r (%s): +%d issues (repo total %d)", repo, name, category, got, len(issues))
    return list(issues.values())


def save_repo_json(repo: str, records: list[dict]) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{repo.replace('/', '__')}.json"
    payload = {
        "repo": repo,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "n_issues": len(records),
        "issues": records,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def write_combined_csv() -> tuple[Path, int]:
    rows = []
    for path in sorted(RAW_DIR.glob("*__*.json")):
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        rows.extend(payload.get("issues", []))
    out = RAW_DIR / "issues_raw.csv"
    fields = ["repo", "number", "title", "body", "state", "state_reason", "raw_labels", "created_at", "url"]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r.get(k) for k in fields}, "raw_labels": ";".join(r.get("raw_labels", []))})
    return out, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repos", nargs="+", default=DEFAULT_REPOS, help="owner/name repositories")
    parser.add_argument("--limit-per-repo", type=int, default=900, help="max issues kept per repo")
    parser.add_argument("--max-per-label", type=int, default=350, help="max issues fetched per label")
    parser.add_argument("--state", choices=["all", "open", "closed"], default="all")
    parser.add_argument("--resume", action="store_true", help="skip repos whose raw JSON already exists")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    check_gh_ready()

    started = time.time()
    total = 0
    for idx, repo in enumerate(args.repos, 1):
        out_path = RAW_DIR / f"{repo.replace('/', '__')}.json"
        if args.resume and out_path.exists():
            log.info("(%d/%d) [%s] exists, skipping (--resume)", idx, len(args.repos), repo)
            continue
        log.info("(%d/%d) collecting %s", idx, len(args.repos), repo)
        try:
            records = collect_repo(repo, args.limit_per_repo, args.max_per_label, args.state)
        except GhError as exc:
            log.error("[%s] failed: %s", repo, exc)
            continue
        save_repo_json(repo, records)
        total += len(records)
        log.info("[%s] saved %d issues -> %s", repo, len(records), out_path.relative_to(ROOT))

    csv_path, n_rows = write_combined_csv()
    log.info("Collected %d issues this run in %.1fs | combined raw CSV: %s (%d rows)",
             total, time.time() - started, csv_path.relative_to(ROOT), n_rows)


if __name__ == "__main__":
    main()
