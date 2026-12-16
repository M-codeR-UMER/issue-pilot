"""
Shared, deterministic text preprocessing for Issue Pilot.

These exact rules are mirrored in three places and MUST stay in sync:
  1. scripts/text_preprocessing.py           (this file, used by prepare_dataset.py)
  2. notebooks/train_rnn_vs_lstm_kaggle.ipynb (clean_text / tokenize cells)
  3. web/lib/preprocess.ts                   (browser port used for ONNX inference)

`clean_text` is idempotent: running it on already cleaned text returns the same text,
so the notebook and the web app can safely re-apply it.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Regular expressions (keep identical to the JS port in web/lib/preprocess.ts)
# ---------------------------------------------------------------------------
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff\ufffd]")
HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?(?:-->|\Z)")
FENCED_CODE_RE = re.compile(r"(```|~~~)[\s\S]*?(?:\1|\Z)")
CHECKBOX_LINE_RE = re.compile(r"^[ \t]*[-*+][ \t]*\[[ xX]\].*$", re.MULTILINE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
INLINE_CODE_RE = re.compile(r"`([^`\n]*)`")
HTML_TAG_RE = re.compile(r"</?(?!(?:CODE|URL)>)[a-zA-Z][^>\n]*>")
WHITESPACE_RE = re.compile(r"\s+")

# Leading tags such as "BUG:", "DOC:", "ENH:", "[Feature Request]" literally leak the label
# (pandas, numpy and scikit learn use them). They are stripped so the models must learn from
# the issue content instead of a trivial prefix shortcut.
TITLE_PREFIX_RE = re.compile(
    r"^\s*(?:\[[^\]]{1,30}\]\s*"
    r"|(?:bug|doc|docs|enh|qst|perf|tst|api|bld|ci|depr|ref|cln|typ|sty|feat|feature|fix|"
    r"maint|mnt|test|tests|question|proposal|feature request|regression|performance|"
    r"documentation|enhancement)\s*[:\-]\s*)+",
    re.IGNORECASE,
)

TOKEN_RE = re.compile(r"<code>|<url>|[a-z0-9]+(?:'[a-z]+)?|[?!]")

CODE_TOKEN = "<CODE>"
URL_TOKEN = "<URL>"
MAX_RAW_CHARS = 15000

PREPROCESSING_RULES = {
    "unicode_normalization": "NFKC",
    "max_raw_chars": MAX_RAW_CHARS,
    "steps": [
        "NFKC normalize, remove control/zero width/replacement characters",
        "remove HTML comments (hidden issue template instructions)",
        "replace fenced code blocks (``` or ~~~) with <CODE>",
        "remove markdown checkbox lines (template boilerplate such as '[x] I searched...')",
        "replace URLs (http, https, www) with <URL>",
        "unwrap inline code (keep content, drop backticks)",
        "strip HTML tags except the <CODE>/<URL> placeholders",
        "strip label leaking title prefixes (BUG:, DOC:, [Feature] ...)",
        "collapse whitespace",
    ],
    "tokenizer": {
        "lowercase": True,
        "token_pattern": TOKEN_RE.pattern,
    },
}


def normalize_unicode(text: str | None) -> str:
    """UTF-8 safe normalization: NFKC + removal of invalid / invisible characters."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = str(text)
    if text.lower() == "nan":
        return ""
    text = unicodedata.normalize("NFKC", text)
    return CONTROL_CHARS_RE.sub(" ", text)


def strip_title_prefix(title: str) -> str:
    return TITLE_PREFIX_RE.sub("", title, count=1)


def clean_text(text: str | None) -> str:
    """Clean an issue body or a full title+body string (idempotent)."""
    text = normalize_unicode(text)[:MAX_RAW_CHARS]
    text = HTML_COMMENT_RE.sub(" ", text)
    text = FENCED_CODE_RE.sub(f" {CODE_TOKEN} ", text)
    text = CHECKBOX_LINE_RE.sub(" ", text)
    text = URL_RE.sub(f" {URL_TOKEN} ", text)
    text = INLINE_CODE_RE.sub(r" \1 ", text)
    text = HTML_TAG_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def build_issue_text(title: str | None, body: str | None, strip_prefix: bool = True) -> str:
    """Concatenate cleaned title and body into the single `text` sequence."""
    clean_title = clean_text(title)
    if strip_prefix:
        clean_title = strip_title_prefix(clean_title).strip()
    clean_body = clean_text(body)
    return f"{clean_title} {clean_body}".strip()


def tokenize(text: str) -> list[str]:
    """Word level tokenizer shared by training and browser inference."""
    return TOKEN_RE.findall(text.lower())
