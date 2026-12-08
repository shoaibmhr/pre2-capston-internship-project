"""Request-based scraping: polite HTTP fetching with retries, plus article extraction (trafilatura)."""
from __future__ import annotations

import json
import logging
import threading
import time
from urllib.parse import urlparse

import requests
import trafilatura

from utils import FetchResult, RateLimiter, RobotsCache

logger = logging.getLogger(__name__)


class RequestScraper:
    def __init__(self, cfg: dict, limiter: RateLimiter, robots: RobotsCache) -> None:
        self.cfg = cfg["request"]
        self.limiter = limiter
        self.robots = robots
        self._local = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            s = requests.Session()
            s.headers.update({"User-Agent": self.cfg["user_agent"],
                              "Accept": "text/html,application/xhtml+xml"})
            self._local.session = s
        return self._local.session

    def delay_for(self, url: str) -> float:
        netloc = urlparse(url).netloc.lower()
        delay = float(self.cfg["delay_between_requests_seconds"])
        for key, val in self.cfg.get("domain_delay_seconds", {}).items():
            if key in netloc:
                delay = float(val)
        crawl_delay = self.robots.crawl_delay(url)
        return max(delay, crawl_delay) if crawl_delay else delay

    def fetch(self, url: str) -> FetchResult:
        netloc = urlparse(url).netloc.lower()
        delay = self.delay_for(url)
        retries = int(self.cfg["max_retries"])
        backoff = float(self.cfg["backoff_seconds"])
        last = FetchResult(error="unknown")
        for attempt in range(retries + 1):
            self.limiter.wait(netloc, delay)
            try:
                r = self._session().get(url, timeout=self.cfg["timeout_seconds"])
            except requests.exceptions.Timeout:
                last = FetchResult(error="timeout")
                time.sleep(backoff * 2 ** attempt)
                continue
            except requests.exceptions.ConnectionError:
                last = FetchResult(error="connection_error", blocked=True)
                time.sleep(backoff * 2 ** attempt)
                continue
            except requests.RequestException as exc:
                return FetchResult(error=type(exc).__name__)
            code = r.status_code
            if code == 200:
                ctype = r.headers.get("Content-Type", "").lower()
                if ctype and "html" not in ctype:
                    return FetchResult(200, "", "not_html")
                return FetchResult(200, r.text)
            if code == 429:
                wait = min(int(r.headers.get("Retry-After", 30) or 30), 120) if str(r.headers.get("Retry-After", "30")).isdigit() else 30
                last = FetchResult(429, "", "rate_limited", blocked=True)
                time.sleep(wait)
                continue
            if code in (401, 403):
                return FetchResult(code, "", "forbidden", blocked=True)
            if code in (404, 410):
                return FetchResult(code, "", "not_found")
            if code >= 500:
                last = FetchResult(code, "", f"http_{code}")
                time.sleep(backoff * 2 ** attempt)
                continue
            return FetchResult(code, "", f"http_{code}")
        return last


def extract_article(html_text: str, url: str):
    """Return dict(title, author, date, description, text) or None."""
    try:
        out = trafilatura.extract(html_text, url=url, output_format="json",
                                  with_metadata=True, include_comments=False)
    except Exception:
        return None
    if not out:
        return None
    j = json.loads(out)
    return {
        "title": (j.get("title") or "").strip(),
        "author": (j.get("author") or "").strip(),
        "date": (j.get("date") or "")[:10],
        "description": (j.get("description") or j.get("excerpt") or "").strip(),
        "text": (j.get("text") or "").strip(),
    }