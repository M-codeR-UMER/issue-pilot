/**
 * Exact TypeScript port of scripts/text_preprocessing.py and the Kaggle notebook tokenizer.
 * Keeping these rules identical guarantees browser ONNX predictions match PyTorch outputs.
 */

import type { VocabConfig } from "./types";

const CONTROL_CHARS_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff\ufffd]/g;
const HTML_COMMENT_RE = /<!--[\s\S]*?(?:-->|$)/g;
const FENCED_CODE_RE = /(```|~~~)[\s\S]*?(?:\1|$)/g;
const CHECKBOX_LINE_RE = /^[ \t]*[-*+][ \t]*\[[ xX]\].*$/gm;
const URL_RE = /https?:\/\/\S+|www\.\S+/gi;
const INLINE_CODE_RE = /`([^`\n]*)`/g;
const HTML_TAG_RE = /<\/?(?!(?:CODE|URL)>)[a-zA-Z][^>\n]*>/g;
const WHITESPACE_RE = /\s+/g;

const TITLE_PREFIX_RE =
  /^\s*(?:\[[^\]]{1,30}\]\s*|(?:bug|doc|docs|enh|qst|perf|tst|api|bld|ci|depr|ref|cln|typ|sty|feat|feature|fix|maint|mnt|test|tests|question|proposal|feature request|regression|performance|documentation|enhancement)\s*[:\-]\s*)+/i;

const TOKEN_RE = /<code>|<url>|[a-z0-9]+(?:'[a-z]+)?|[?!]/g;
const MAX_RAW_CHARS = 15000;

export function normalizeUnicode(text: string): string {
  if (!text) return "";
  return text.normalize("NFKC").replace(CONTROL_CHARS_RE, " ");
}

export function stripTitlePrefix(title: string): string {
  return title.replace(TITLE_PREFIX_RE, "");
}

export function cleanText(text: string): string {
  let out = normalizeUnicode(text).slice(0, MAX_RAW_CHARS);
  out = out.replace(HTML_COMMENT_RE, " ");
  out = out.replace(FENCED_CODE_RE, " <CODE> ");
  out = out.replace(CHECKBOX_LINE_RE, " ");
  out = out.replace(URL_RE, " <URL> ");
  out = out.replace(INLINE_CODE_RE, " $1 ");
  out = out.replace(HTML_TAG_RE, " ");
  return out.replace(WHITESPACE_RE, " ").trim();
}

export function buildIssueText(title: string, body: string, stripPrefix = true): string {
  let cleanTitle = cleanText(title);
  if (stripPrefix) {
    cleanTitle = stripTitlePrefix(cleanTitle).trim();
  }
  const cleanBody = cleanText(body);
  return `${cleanTitle} ${cleanBody}`.trim();
}

export function tokenize(text: string): string[] {
  const matches = text.toLowerCase().match(TOKEN_RE);
  return matches ?? [];
}

export function encodeTokens(
  tokens: string[],
  vocab: VocabConfig
): { ids: number[]; totalTokens: number; usedTokens: number; wasTruncated: boolean; oovCount: number } {
  const totalTokens = tokens.length;
  const maxLen = vocab.max_seq_len || 256;
  const sliced = tokens.slice(0, maxLen);
  const wasTruncated = totalTokens > maxLen;

  let oovCount = 0;
  const ids: number[] = [];
  for (const tok of sliced) {
    const id = Object.prototype.hasOwnProperty.call(vocab.word2idx, tok)
      ? vocab.word2idx[tok]
      : vocab.unk_idx;
    if (id === vocab.unk_idx) oovCount += 1;
    ids.push(id);
  }

  if (ids.length === 0) {
    ids.push(vocab.unk_idx);
    oovCount = 1;
  }

  return {
    ids,
    totalTokens,
    usedTokens: ids.length,
    wasTruncated,
    oovCount,
  };
}

export function softmax(logits: Float32Array | number[]): number[] {
  const arr = Array.from(logits);
  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}
