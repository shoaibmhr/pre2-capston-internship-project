"""Shared scraping utilities: config, logging, URL normalisation, rate limiting, robots.txt, persistence."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import urllib.robotparser as robotparser
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_COLUMNS = ["article_id", "title", "source", "origin", "content", "time",
               "author", "description", "scraped_at", "discovery"]
logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    url: str
    publisher: str
    method: str            # "rss" | "sitemap"
    hint_date: str = ""    # RSS published date or sitemap lastmod (YYYY-MM-DD)
    hint_description: str = ""


@dataclass
class FetchResult:
    status: int | None = None
    html: str = ""
    error: str = ""
    blocked: bool = False


def load_config(path=None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "Scraping" / "config.json"
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve_path(rel: str) -> Path:
    return PROJECT_ROOT / rel


def setup_logging(log_file: str) -> None:
    path = resolve_path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_url(url: str) -> str:
    """Normalise for de-duplication: https, lower-case host, no query/fragment/trailing slash."""
    p = urlparse(url.strip())
    path = p.path.rstrip("/") or "/"
    return urlunparse(("https", p.netloc.lower(), path, "", "", ""))


def article_id(canonical: str) -> str:
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


class RateLimiter:
    """Per-domain spacing between request start times (thread-safe)."""

    def __init__(self) -> None:
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, key: str, delay: float) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(key, 0.0))
            self._next[key] = start + delay
        if start > now:
            time.sleep(start - now)


class RobotsCache:
    """robots.txt checks with caching. If robots.txt is unreachable (5xx/network), fetching is refused."""

    def __init__(self, user_agent: str, timeout: int = 15) -> None:
        self.ua = user_agent
        self.timeout = timeout
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _load(self, base: str):
        parser = robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": self.ua}, timeout=self.timeout)
        except requests.RequestException:
            return None, 120
        if r.status_code == 200:
            parser.parse(r.text.splitlines())
            return parser, 3600
        if r.status_code in (401, 403):
            parser.disallow_all = True
            return parser, 3600
        if 400 <= r.status_code < 500:
            parser.allow_all = True
            return parser, 3600
        return None, 120

    def _get(self, url: str):
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        with self._lock:
            entry = self._cache.get(base)
            if entry and entry[1] > time.time():
                return entry[0]
        parser, ttl = self._load(base)
        with self._lock:
            self._cache[base] = (parser, time.time() + ttl)
        return parser

    def allowed(self, url: str) -> bool:
        parser = self._get(url)
        return False if parser is None else parser.can_fetch(self.ua, url)

    def crawl_delay(self, url: str):
        parser = self._get(url)
        if parser is None:
            return None
        d = parser.crawl_delay(self.ua)
        return float(d) if d else None


class Store:
    """Thread-safe persistence: CSV for articles, SQLite for crawl state (resume + statistics)."""

    def __init__(self, db_path: Path, csv_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS pages(
                url TEXT PRIMARY KEY, publisher TEXT, status TEXT, reason TEXT,
                month TEXT, discovery TEXT, chars INTEGER,
                has_title INTEGER, has_author INTEGER, has_date INTEGER, has_desc INTEGER,
                fetched_at TEXT)"""
        )
        self.conn.commit()
        new_file = (not csv_path.exists()) or csv_path.stat().st_size == 0
        self._fh = open(csv_path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_COLUMNS)
        if new_file:
            self._writer.writeheader()
            self._fh.flush()
        self.done = {r[0] for r in self.conn.execute("SELECT url FROM pages")}
        self.ok_pub: Counter = Counter()
        self.ok_month: Counter = Counter()
        for pub, month, n in self.conn.execute(
            "SELECT publisher, month, COUNT(*) FROM pages WHERE status='ok' GROUP BY publisher, month"
        ):
            self.ok_pub[pub] += n
            self.ok_month[(pub, month)] += n
        self.total_ok = sum(self.ok_pub.values())
        self.attempts = 0

    def forget_failed(self) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM pages WHERE status='failed'")
            self.conn.commit()
            self.done = {r[0] for r in self.conn.execute("SELECT url FROM pages")}

    def record(self, url, publisher, status, reason="", month="", discovery="", row=None, meta=None) -> None:
        meta = meta or {}
        with self.lock:
            if row is not None:
                self._writer.writerow(row)
                self._fh.flush()
            self.conn.execute(
                "INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (url, publisher, status, reason, month, discovery, meta.get("chars", 0),
                 meta.get("has_title", 0), meta.get("has_author", 0), meta.get("has_date", 0),
                 meta.get("has_desc", 0), now_iso()),
            )
            self.conn.commit()
            self.done.add(url)
            self.attempts += 1
            if status == "ok":
                self.ok_pub[publisher] += 1
                self.ok_month[(publisher, month)] += 1
                self.total_ok += 1

    def close(self) -> None:
        with self.lock:
            self._fh.flush()
            self._fh.close()
            self.conn.close()


def build_summary(store: Store, cfg: dict, run_meta: dict) -> dict:
    """Write Scraper_Data/summary.json from the crawl-state database."""
    with store.lock:
        q = store.conn.execute
        total_ok = q("SELECT COUNT(*) FROM pages WHERE status='ok'").fetchone()[0]
        attempted = q("SELECT COUNT(*) FROM pages").fetchone()[0]
        by_pub = dict(q("SELECT publisher, COUNT(*) FROM pages WHERE status='ok' GROUP BY publisher ORDER BY 2 DESC").fetchall())
        by_month = dict(q("SELECT month, COUNT(*) FROM pages WHERE status='ok' GROUP BY month ORDER BY month").fetchall())
        by_method = dict(q("SELECT discovery, COUNT(*) FROM pages WHERE status='ok' GROUP BY discovery").fetchall())
        outcomes = [{"status": s, "reason": r, "count": n} for s, r, n in
                    q("SELECT status, reason, COUNT(*) FROM pages WHERE status!='ok' GROUP BY status, reason ORDER BY 3 DESC").fetchall()]
        missing = {
            "title": q("SELECT COUNT(*) FROM pages WHERE status='ok' AND has_title=0").fetchone()[0],
            "author": q("SELECT COUNT(*) FROM pages WHERE status='ok' AND has_author=0").fetchone()[0],
            "time": q("SELECT COUNT(*) FROM pages WHERE status='ok' AND has_date=0").fetchone()[0],
            "description": q("SELECT COUNT(*) FROM pages WHERE status='ok' AND has_desc=0").fetchone()[0],
        }
        avg_chars = q("SELECT AVG(chars) FROM pages WHERE status='ok'").fetchone()[0]
    summary = {
        "run": run_meta,
        "articles_collected": total_ok,
        "pages_attempted_total": attempted,
        "success_rate": round(total_ok / attempted, 4) if attempted else 0,
        "articles_per_publisher": by_pub,
        "publisher_share": {p: round(n / total_ok, 4) for p, n in by_pub.items()} if total_ok else {},
        "articles_per_month": by_month,
        "articles_per_discovery_method": by_method,
        "missing_fields_among_collected": missing,
        "non_ok_outcomes": outcomes,
        "avg_content_chars": round(avg_chars or 0, 1),
        "configuration": {
            "target_articles": cfg["target_articles"],
            "window_start": cfg["window_start"],
            "window_end": cfg.get("window_end") or "today",
            "default_max_share": cfg["default_max_share"],
            "max_share_per_publisher": cfg["max_share_per_publisher"],
            "per_publisher_month_cap": cfg["per_publisher_month_cap"],
            "workers_per_domain": cfg["workers_per_domain"],
            "respect_robots_txt": cfg["request"].get("respect_robots_txt", True),
            "rss_feeds": len(cfg["rss_feeds"]),
            "sitemap_sources": len(cfg["sitemaps"]),
        },
    }
    path = resolve_path(cfg["paths"]["summary_json"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return summary