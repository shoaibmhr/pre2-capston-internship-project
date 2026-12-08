"""Shared helpers for the summarization stage: prompt, API client with retries, quality checks."""
import json
import logging
import re
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SYSTEM_PROMPT = (
    "You are a precise news summarizer. You receive several news articles, each starting with '### ID: <n>'. "
    "For every article write ONE summary in English of at most 5 sentences. "
    "Use ONLY facts stated in that same article: no outside knowledge, no opinions, no guesses, "
    "and never mix details between articles. Keep names, numbers and dates exactly as written. "
    "Do not begin with phrases like 'The article'. "
    'Reply with JSON only, in this exact shape: {"summaries": [{"id": 1, "summary": "..."}]} '
    "with exactly one entry per article, using the same ids."
)


def load_config():
    return json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))


def setup_logging(name="summarization"):
    (ROOT / "logs").mkdir(exist_ok=True)
    fh = logging.FileHandler(ROOT / "logs" / f"{name}.log", encoding="utf-8")
    sh = logging.StreamHandler()
    sh.setLevel(logging.ERROR)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[fh, sh], force=True)
    return logging.getLogger(name)


def article_text(row, max_chars):
    desc = f"\nDescription: {row['description']}" if row.get("description") else ""
    return f"Title: {row['title']}{desc}\nContent: {row['content'][:max_chars]}"


_last_call = [0.0]


def _throttle(interval):
    wait = interval - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def _retry_wait(resp, attempt):
    try:
        return min(float(resp.headers.get("Retry-After", "")), 60)
    except ValueError:
        return min(2 ** attempt, 60)


def summarize_batch(rows, cfg, key, log):
    """Summarize a list of articles in one request. Returns ({position(1-based): summary}, stats)."""
    stats = {"requests": 0, "retries": 0, "http_429": 0, "json_errors": 0, "tokens": 0}
    user = "\n\n".join(f"### ID: {i}\n{article_text(r, cfg['max_content_chars'])}" for i, r in enumerate(rows, 1))
    body = {"model": cfg["model"], "temperature": cfg["temperature"],
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}
    headers = {"Authorization": f"Bearer {key}"}
    for attempt in range(cfg["max_retries"]):
        _throttle(cfg["min_interval_sec"])
        stats["requests"] += 1
        try:
            resp = requests.post(cfg["api_url"], headers=headers, json=body, timeout=cfg["timeout_sec"])
        except requests.RequestException as e:
            stats["retries"] += 1
            log.warning("network error (attempt %d): %s", attempt + 1, type(e).__name__)
            time.sleep(min(2 ** attempt, 60))
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            stats["retries"] += 1
            stats["http_429"] += int(resp.status_code == 429)
            log.warning("HTTP %d (attempt %d)", resp.status_code, attempt + 1)
            time.sleep(_retry_wait(resp, attempt))
            continue
        if resp.status_code != 200:
            log.error("HTTP %d, not retryable: %s", resp.status_code, resp.text[:200])
            return {}, stats
        data = resp.json()
        stats["tokens"] += data.get("usage", {}).get("total_tokens", 0)
        try:
            items = json.loads(data["choices"][0]["message"]["content"])["summaries"]
            return {int(i["id"]): str(i["summary"]).strip() for i in items}, stats
        except (KeyError, ValueError, TypeError) as e:
            stats["json_errors"] += 1
            stats["retries"] += 1
            log.warning("bad JSON (attempt %d): %s", attempt + 1, type(e).__name__)
    return {}, stats


# ------------------------------------------------------------------ quality checks
_SENT_SPLIT = re.compile(r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bSt\.)\s+(?=[A-Z0-9\u201c\u2018'\"])")
_NUM = re.compile(r"\d[\d,]*\.?\d*")
_CAP = re.compile(r"\b[A-Z][A-Za-z\u00c0-\u024f-]{2,}\b")


def count_sentences(text):
    return len([s for s in _SENT_SPLIT.split(text.strip()) if s.strip()])


def _norm_num(s):
    return s.replace(",", "").rstrip(".")


def unsupported_numbers(summary, source):
    src = {_norm_num(m.group()) for m in _NUM.finditer(source)}
    return sorted(n for n in {_norm_num(m.group()) for m in _NUM.finditer(summary)} if n and n not in src)


def unsupported_entities(summary, source):
    low, bad = source.lower(), set()
    for sent in _SENT_SPLIT.split(summary):
        rest = " ".join(sent.split()[1:])
        for m in _CAP.finditer(rest):
            w = m.group().strip("-")
            if w.lower() not in low:
                bad.add(w)
    return sorted(bad)


def check_summary(summary, source, max_sentences):
    """Returns (issues, details). Empty issues list = summary passes."""
    if not summary:
        return ["empty_or_missing"], {}
    issues, details = [], {}
    if count_sentences(summary) > max_sentences:
        issues.append("too_many_sentences")
    if len(summary) < 40:
        issues.append("too_short")
    if summary[:120].lower() in source.lower():
        issues.append("copied_from_article")
    nums = unsupported_numbers(summary, source)
    if nums:
        issues.append("number_not_in_article")
        details["numbers"] = nums
    ents = unsupported_entities(summary, source)
    if len(ents) >= 2:
        issues.append("entities_not_in_article")
        details["entities"] = ents
    return issues, details
