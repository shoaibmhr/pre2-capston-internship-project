"""URL discovery: RSS feeds and XML sitemaps (archive-capable)."""
from __future__ import annotations

import gzip
import html
import logging
import random
import re
import time

import feedparser
import requests

from utils import Candidate

logger = logging.getLogger(__name__)

BLOCK_RE = re.compile(r"<(url|sitemap)>(.*?)</\1>", re.S)
LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S)
LASTMOD_RE = re.compile(r"<lastmod>\s*(.*?)\s*</lastmod>", re.S)
DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    return re.sub(r"\s+", " ", text).strip()


def discover_rss(cfg: dict, robots, session: requests.Session) -> list[Candidate]:
    out: list[Candidate] = []
    timeout = cfg["request"]["timeout_seconds"]
    for feed in cfg["rss_feeds"]:
        url = feed["url"]
        if not robots.allowed(url):
            logger.warning("RSS skipped (robots.txt): %s", url)
            continue
        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("RSS failed %s: %s", url, type(exc).__name__)
            continue
        parsed = feedparser.parse(r.content)
        n = 0
        for e in parsed.entries:
            link = e.get("link")
            if not link:
                continue
            ts = e.get("published_parsed") or e.get("updated_parsed")
            hint = time.strftime("%Y-%m-%d", ts) if ts else ""
            out.append(Candidate(link, feed["publisher"], "rss", hint, strip_html(e.get("summary", ""))[:500]))
            n += 1
        logger.info("RSS %-18s %-22s %d items", feed["publisher"], feed["name"], n)
        time.sleep(0.5)
    return out


def _fetch_xml(session: requests.Session, url: str, timeout: int) -> str:
    r = session.get(url, timeout=timeout)
    r.raise_for_status()
    data = r.content
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", "ignore")


def _entries(xml: str):
    for m in BLOCK_RE.finditer(xml):
        loc = LOC_RE.search(m.group(2))
        if not loc:
            continue
        lm = LASTMOD_RE.search(m.group(2))
        yield html.unescape(loc.group(1)), (lm.group(1)[:10] if lm else "")


def _urlset_candidates(xml: str, publisher: str, url_re, window_start: str):
    for loc, lastmod in _entries(xml):
        if url_re and not url_re.search(loc):
            continue
        if lastmod and lastmod < window_start:   # lastmod >= publication date, so older lastmod = out of window
            continue
        yield Candidate(loc, publisher, "sitemap", lastmod)


def discover_sitemaps(cfg: dict, robots, session: requests.Session) -> list[Candidate]:
    out: list[Candidate] = []
    timeout = cfg["request"]["timeout_seconds"]
    delay = float(cfg["request"]["delay_between_requests_seconds"])
    window_start = cfg["window_start"]
    rng = random.Random(cfg["seed"])
    for sm in cfg["sitemaps"]:
        pub = sm["publisher"]
        if not robots.allowed(sm["url"]):
            logger.warning("Sitemap skipped (robots.txt): %s", sm["url"])
            continue
        try:
            xml = _fetch_xml(session, sm["url"], timeout)
        except Exception as exc:
            logger.warning("Sitemap failed %s: %s", sm["url"], type(exc).__name__)
            continue
        url_re = re.compile(sm["url_include"]) if sm.get("url_include") else None
        found: list[Candidate] = []
        if "<sitemapindex" in xml:
            child_re = re.compile(sm["child_include"]) if sm.get("child_include") else None
            children = []
            for loc, lastmod in _entries(xml):
                if child_re and not child_re.search(loc):
                    continue
                m = DATE_IN_NAME.search(loc)
                if m and m.group(1) < window_start:
                    continue
                if lastmod and lastmod < window_start:
                    continue
                children.append(loc)
            max_children = sm.get("max_children", 50)
            if len(children) > max_children:
                children = rng.sample(children, max_children)
            logger.info("Sitemap %-18s %d child sitemaps selected", pub, len(children))
            for child in children:
                time.sleep(delay)
                try:
                    found.extend(_urlset_candidates(_fetch_xml(session, child, timeout), pub, url_re, window_start))
                except Exception as exc:
                    logger.warning("Child sitemap failed %s: %s", child, type(exc).__name__)
        else:
            found.extend(_urlset_candidates(xml, pub, url_re, window_start))
        logger.info("Sitemap %-18s %d candidate URLs", pub, len(found))
        out.extend(found)
    return out