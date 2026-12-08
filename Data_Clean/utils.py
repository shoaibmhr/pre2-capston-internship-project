"""Cleaning and validation utilities: text normalisation, boilerplate removal, validation, de-duplication."""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)

_MOJIBAKE = re.compile("(\u00c3.|\u00e2\u20ac.|\u00c2[\u00a0-\u00bf]|\u00ef\u00bb\u00bf)")
_ENTITY = re.compile(r"&(?:#\d{1,6}|#x[0-9a-fA-F]{1,6}|[a-zA-Z]{2,8});")
_BLOCK = re.compile(r"(?is)<(script|style|noscript)\b.*?</\1\s*>")
_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s[^<>]*)?/?>")
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_SPACES = re.compile("[\u00a0\u2007\u202f\u2009\u200a\u2002\u2003]")


def load_config(path=None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "Data_Clean" / "config.json"
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve(rel: str) -> Path:
    return PROJECT_ROOT / rel


def setup_logging(log_file: str) -> None:
    path = resolve(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )


# ---------------------------------------------------------------- text normalisation
def _repair_mojibake(s: str):
    if not _MOJIBAKE.search(s):
        return s, False
    try:
        return s.encode("cp1252").decode("utf-8"), True
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s, False


def normalize_text(s: str, ops: Counter, single_line: bool = False) -> str:
    if not s:
        return ""
    s, fixed = _repair_mojibake(s)
    if fixed:
        ops["encoding_mojibake_repaired"] += 1
    else:
        s, n_loc = repair_mojibake_local(s)
        if n_loc:
            ops["encoding_mojibake_repaired_locally"] += 1
    s = unicodedata.normalize("NFC", s)
    if _ENTITY.search(s):
        s = html.unescape(s)
        ops["html_entities_decoded"] += 1
    s, n = _BLOCK.subn(" ", s)
    if n:
        ops["script_style_blocks_removed"] += 1
    s, n = _TAG.subn(" ", s)
    if n:
        ops["html_tags_removed"] += 1
    s, n = _INVISIBLE.subn("", s)
    if n:
        ops["invisible_chars_removed"] += 1
    s, n = _CONTROL.subn("", s)
    if n:
        ops["control_chars_removed"] += 1
    s = _SPACES.sub(" ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    if single_line:
        s = s.replace("\n", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def build_suffix_re(names):
    if not names:
        return None
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(r"\s*[\|\-\u2013\u2014:]\s*(?:" + alt + r")\s*$", re.I)


def normalize_title(s: str, suffix_re, ops: Counter) -> str:
    t = normalize_text(s, ops, single_line=True)
    if suffix_re is not None:
        t2 = suffix_re.sub("", t)
        if t2 != t and len(t2) >= 4:
            ops["title_site_suffix_removed"] += 1
            t = t2
    return t


# ---------------------------------------------------------------- boilerplate
def compile_patterns(patterns):
    return [re.compile(p, re.I) for p in patterns]


def find_repeated_lines(df: pd.DataFrame, bp: dict) -> dict:
    """Per source: short lines that appear in many articles are navigation/footer text."""
    out = {}
    max_len = bp["max_line_chars_for_frequency"]
    for src, grp in df.groupby("source"):
        cnt: Counter = Counter()
        for text in grp["content"]:
            seen = {ln.strip() for ln in text.split("\n") if ln.strip() and len(ln.strip()) <= max_len}
            cnt.update(seen)
        threshold = max(bp["repeated_line_min_docs"], int(bp["repeated_line_min_share"] * len(grp)))
        out[src] = {ln: c for ln, c in cnt.items() if c >= threshold}
    return out


def strip_lines(text: str, drop: dict, patterns):
    keep, n_freq, n_pat = [], 0, 0
    for line in text.split("\n"):
        s = line.strip()
        if s and s in drop:
            n_freq += 1
            continue
        if s and len(s) <= 160 and any(p.search(s) for p in patterns):
            n_pat += 1
            continue
        keep.append(line)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()
    return out, n_freq, n_pat


# ---------------------------------------------------------------- validation
def check_url(url: str, source: str, domains: dict) -> str:
    try:
        p = urlparse(url)
    except ValueError:
        return "invalid_url"
    if p.scheme not in ("http", "https") or not p.netloc:
        return "invalid_url"
    allowed = domains.get(source)
    if allowed and not any(p.netloc.lower().endswith(d) for d in allowed):
        return "url_domain_mismatch"
    return ""


def alpha_ratio(s: str) -> float:
    sample = s[:3000]
    if not sample:
        return 0.0
    return sum(ch.isalpha() for ch in sample) / len(sample)


def letter_count(s: str) -> int:
    return sum(ch.isalpha() for ch in s)


def mark(df: pd.DataFrame, mask, reason: str) -> int:
    """Flag still-valid rows matching mask with a reason; returns how many were flagged."""
    m = pd.Series(mask, index=df.index).fillna(False).astype(bool) & (df["_reason"] == "")
    df.loc[m, "_reason"] = reason
    return int(m.sum())


# ---------------------------------------------------------------- de-duplication
def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def duplicate_mask(df: pd.DataFrame, keycol: str, sort_cols, ascending) -> pd.Series:
    """Rows to drop: among still-valid rows sharing a non-empty key, keep the first after sorting."""
    sub = df[(df["_reason"] == "") & (df[keycol] != "")].sort_values(sort_cols, ascending=ascending, kind="mergesort")
    dup = sub.duplicated(keycol, keep="first").to_numpy()
    mask = pd.Series(False, index=df.index)
    mask.loc[sub.index[dup]] = True
    return mask

# ---------------------------------------------------------------- cleaning rules v2
_MOJI_PAIR = re.compile("[\u00c2-\u00df][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]")
_MOJI_LOST_HYPHEN = re.compile("(?<=[A-Za-z])\u00c3(?=[a-z])")
_URL_SAFE = "%:/?#[]@!$&'()*+,;=-._~"


def repair_mojibake_local(s: str):
    """Repair UTF-8-read-as-cp1252 sequences one by one (whole-string repair fails on mixed text).
    'A-tilde' followed by a lowercase letter inside a word is an i-acute whose soft hyphen was stripped."""
    n = 0

    def fix(m):
        nonlocal n
        try:
            out = m.group(0).encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group(0)
        n += 1
        return out

    s = _MOJI_PAIR.sub(fix, s)
    s, k = _MOJI_LOST_HYPHEN.subn("\u00ed", s)
    s, k2 = re.subn("(?<=[a-z])\u00c3(?= )", "\u00e0", s)   # "dej" + A-tilde + space -> "deja vu"
    k3 = s.count("\u00c3lys")
    s = s.replace("\u00c3lys", "\u00c9lys")                  # Elysee
    return s, n + k + k2 + k3


def encode_url(url: str) -> str:
    """Percent-encode spaces / non-ASCII characters so the stored URL is a valid, clickable URL."""
    u = url.strip()
    if re.search(r"[^\x21-\x7e]", u):
        return quote(u, safe=_URL_SAFE)
    return u


def listing_mask(df: pd.DataFrame, lp: dict) -> pd.Series:
    """Tag/topic pages and pages that are lists of 'By <author> . <date>' headlines are not articles."""
    url_hit = df["origin"].map(lambda o: any(p in o for p in lp["url_contains"]))
    rx = re.compile(lp["byline_regex"])
    n_by = df["content"].map(lambda c: sum(1 for ln in c.split("\n") if rx.match(ln.strip())))
    return url_hit | (n_by >= lp["min_byline_lines"])


def _strip_leading_title_once(text: str, title: str):
    """Drop the first line when it only repeats the headline (optionally followed by a short suffix)."""
    if not text or not title:
        return text, 0
    lines = text.split("\n")
    first_raw = lines[0].strip()
    first, t = norm_key(first_raw), norm_key(title)
    if t and first and (first == t or (first.startswith(t) and len(first_raw) <= len(title) + 30
                                       and not first_raw.endswith("."))):
        return "\n".join(lines[1:]).strip(), 1
    return text, 0


def strip_leading_title(text: str, title: str, max_copies: int = 3):
    """Some articles carry the headline two or three times; strip repeated copies."""
    removed = 0
    for _ in range(max_copies):
        text, n = _strip_leading_title_once(text, title)
        if not n:
            break
        removed += n
    return text, removed
