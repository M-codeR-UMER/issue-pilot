"""
Deterministic mapping from raw GitHub label names to Issue Pilot canonical categories.

Used by:
  * collect_issues.py : to decide which repository labels are worth fetching
  * prepare_dataset.py: to assign exactly one canonical category to every issue
"""

from __future__ import annotations

import re

# Canonical order (also the label_id order after rare classes are removed).
CANONICAL_CLASSES = [
    "Bug Report",
    "Feature Request",
    "Enhancement",
    "Documentation",
    "Question / Support",
    "Performance",
    "Testing",
]
OTHER_CLASS = "Other"

# When one issue carries labels from several categories, the most specific one wins.
# Example: ["bug", "performance"] -> Performance ; ["docs", "bug"] -> Documentation.
PRIORITY = [
    "Performance",
    "Testing",
    "Documentation",
    "Bug Report",
    "Feature Request",
    "Enhancement",
    "Question / Support",
]

# Regex rules are applied to a normalized label (lowercase, type/kind prefix removed).
CATEGORY_RULES: dict[str, re.Pattern[str]] = {
    "Bug Report": re.compile(r"\b(bug|bugs|defect|regression|crash|crashes|segfault|broken)\b"),
    "Feature Request": re.compile(r"\b(feature|features|feature request|new feature|proposal|feature proposal)\b"),
    "Enhancement": re.compile(r"\b(enhancement|enhancements|improvement|improvements|refactor|refactoring|enh)\b"),
    "Documentation": re.compile(r"\b(doc|docs|documentation)\b"),
    "Question / Support": re.compile(r"\b(question|questions|support|usage|usage question|qst)\b"),
    "Performance": re.compile(r"\b(performance|perf|speed|slow|memory|memory leak|optimization|optimisation|benchmark|benchmarks)\b"),
    "Testing": re.compile(r"\b(test|tests|testing|ci|selftests|test suite|flaky|flaky test)\b"),
}

# Label namespaces that describe the *type* of an issue are kept (prefix removed);
# namespaces that describe a module/area/status/priority are ignored because they say
# nothing about the issue category (e.g. "module:feature_extraction", "topic: tracebacks").
TYPE_PREFIX_RE = re.compile(r"^\s*(type|kind|t|category|issue type|issue)\s*[:/]\s*", re.IGNORECASE)
IGNORED_PREFIX_RE = re.compile(
    r"^\s*(module|area|component|topic|plugin|status|priority|platform|os|python|version|"
    r"good first issue|difficulty|effort|needs|resolution|stale|triage|sprint|release|"
    r"backend|scope|lang|language|team|domain|sub ?package|subpackage)\b",
    re.IGNORECASE,
)

# Labels explicitly excluded even though they superficially look relevant.
#  * "help wanted": a maintainer call for contributors, NOT a user support request.
#  * "good first issue", "duplicate", "invalid", "wontfix", "spam": workflow labels.
EXCLUDED_LABELS = {
    "help wanted", "good first issue", "duplicate", "invalid", "wontfix", "won't fix",
    "spam", "stale", "needs triage", "needs info", "awaiting response",
}

# Issues carrying one of these labels are dropped entirely (not real issues).
DROP_ISSUE_LABELS = {"invalid", "spam"}

# Normalized labels that look relevant but describe a workflow/status, not an issue type
# (e.g. numpy "59 - Needs tests" is a PR status, pytest "type: feature-branch" is a branch marker).
EXCLUDED_PATTERN = re.compile(r"\b(feature branch|needs tests?|needs test|needs docs|needs documentation|backport)\b")


def normalize_label(name: str) -> str | None:
    """Return a normalized label usable by the regex rules, or None if it must be ignored."""
    if not name:
        return None
    label = re.sub(r"[^\w\s:/\-]", " ", str(name))  # strip emoji and decorations
    label = re.sub(r"\s+", " ", label).strip().lower()
    if not label or label in EXCLUDED_LABELS:
        return None
    if TYPE_PREFIX_RE.match(label):
        label = TYPE_PREFIX_RE.sub("", label).strip()
    elif IGNORED_PREFIX_RE.match(label) or ":" in label:
        # any other namespaced label ("module:xyz", "a: something") is not a type label
        return None
    label = label.replace("-", " ").replace("/", " ").replace("_", " ")
    label = re.sub(r"\s+", " ", label).strip()
    if label in EXCLUDED_LABELS or EXCLUDED_PATTERN.search(label):
        return None
    return label or None


def map_label(name: str) -> str | None:
    """Map a single raw GitHub label to a canonical category (or None)."""
    label = normalize_label(name)
    if label is None:
        return None
    for category in PRIORITY:
        if CATEGORY_RULES[category].search(label):
            return category
    return None


def resolve_categories(raw_labels: list[str]) -> tuple[str | None, list[str]]:
    """Return (chosen_category, all_candidate_categories) for an issue's label list."""
    candidates = sorted({c for c in (map_label(l) for l in raw_labels) if c}, key=PRIORITY.index)
    return (candidates[0] if candidates else None), candidates


def should_drop_issue(raw_labels: list[str]) -> bool:
    return any(str(l).strip().lower() in DROP_ISSUE_LABELS for l in raw_labels)
