"""Scraping entry point: discover URLs (RSS + sitemaps), fetch articles, write Scraper_Data/."""
from __future__ import annotations

import argparse
import json
import logging
import queue
import random
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests

from feeds import discover_rss, discover_sitemaps
from request_scraper import RequestScraper, extract_article
from selenium_scraper import SeleniumScraper
from utils import (Candidate, RateLimiter, RobotsCache, Store, article_id, build_summary,
                   canonical_url, load_config, now_iso, resolve_path, setup_logging)

logger = logging.getLogger("scraper")


class Context:
    def __init__(self, cfg, store, scraper, selenium, robots, limit):
        self.cfg = cfg
        self.store = store
        self.scraper = scraper
        self.selenium = selenium
        self.robots = robots
        self.limit = limit
        self.start_attempts = store.attempts
        self.target = cfg["target_articles"]
        self.window_start = cfg["window_start"]
        self.window_end = cfg.get("window_end") or datetime.now(timezone.utc).date().isoformat()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.selenium_used = 0
        self._sel_lock = threading.Lock()
        self.blocked: set[str] = set()
        self.discovery_stats: dict = {}

    def cap(self, publisher: str) -> int:
        share = self.cfg["max_share_per_publisher"].get(publisher, self.cfg["default_max_share"])
        return int(self.target * share)

    def try_selenium(self) -> bool:
        sel = self.cfg["selenium"]
        if not sel.get("enabled", False):
            return False
        with self._sel_lock:
            if self.selenium_used >= sel.get("max_pages", 300):
                return False
            self.selenium_used += 1
            return True


def discover(cfg, robots) -> list[Candidate]:
    session = requests.Session()
    session.headers.update({"User-Agent": cfg["request"]["user_agent"]})
    cands = discover_rss(cfg, robots, session) + discover_sitemaps(cfg, robots, session)
    seen, unique = set(), []
    for c in cands:
        key = canonical_url(c.url)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    path = resolve_path(cfg["paths"]["candidates"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in unique:
            f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")
    logger.info("Discovery finished: %d unique candidate URLs -> %s", len(unique), path)
    return unique


def load_candidates(cfg) -> list[Candidate]:
    path = resolve_path(cfg["paths"]["candidates"])
    with open(path, "r", encoding="utf-8") as f:
        return [Candidate(**json.loads(line)) for line in f if line.strip()]


def process(c: Candidate, ctx: Context) -> bool:
    """Fetch and store one article. Returns True when the response looks like a block."""
    store, cfg = ctx.store, ctx.cfg
    key, pub = canonical_url(c.url), c.publisher
    if store.ok_pub[pub] >= ctx.cap(pub):
        return False
    if not ctx.robots.allowed(c.url):
        store.record(key, pub, "skipped", "robots_disallowed", discovery=c.method)
        return False
    res = ctx.scraper.fetch(c.url)
    if res.status != 200 or not res.html:
        store.record(key, pub, "failed", res.error or f"http_{res.status}", discovery=c.method)
        return res.blocked
    art = extract_article(res.html, c.url)
    chars = len(art["text"]) if art else 0
    if chars < cfg["selenium"]["fallback_below_chars"] and ctx.try_selenium():
        res2 = ctx.selenium.fetch(c.url)
        if res2.html:
            art2 = extract_article(res2.html, c.url)
            if art2 and len(art2["text"]) > chars:
                art, chars = art2, len(art2["text"])
    if not art or chars < cfg["min_chars_to_save"]:
        store.record(key, pub, "failed", "no_content", discovery=c.method)
        return False
    date = art["date"] or (c.hint_date if c.method == "rss" else "")
    month = date[:7] if date else "unknown"
    if date and not (ctx.window_start <= date <= ctx.window_end):
        store.record(key, pub, "skipped", "out_of_window", month=month, discovery=c.method)
        return False
    if store.ok_month[(pub, month)] >= cfg["per_publisher_month_cap"]:
        store.record(key, pub, "skipped", "month_cap", month=month, discovery=c.method)
        return False
    description = art["description"] or c.hint_description
    row = {"article_id": article_id(key), "title": art["title"], "source": pub, "origin": key,
           "content": art["text"], "time": date, "author": art["author"],
           "description": description, "scraped_at": now_iso(), "discovery": c.method}
    meta = {"chars": chars, "has_title": int(bool(art["title"])), "has_author": int(bool(art["author"])),
            "has_date": int(bool(date)), "has_desc": int(bool(description))}
    store.record(key, pub, "ok", month=month, discovery=c.method, row=row, meta=meta)
    return False


def worker(netloc: str, q: queue.Queue, state: dict, ctx: Context) -> None:
    while not ctx.stop.is_set() and not state["tripped"]:
        if ctx.store.total_ok >= ctx.target:
            ctx.stop.set()
            break
        if ctx.limit and ctx.store.attempts - ctx.start_attempts >= ctx.limit:
            ctx.stop.set()
            break
        try:
            c = q.get_nowait()
        except queue.Empty:
            break
        blocked = False
        try:
            blocked = process(c, ctx)
        except Exception:
            logger.exception("Unhandled error for %s", c.url)
            ctx.store.record(canonical_url(c.url), c.publisher, "failed", "exception", discovery=c.method)
        with state["lock"]:
            state["blocks"] = state["blocks"] + 1 if blocked else 0
            if state["blocks"] >= ctx.cfg["circuit_breaker_blocks"] and not state["tripped"]:
                state["tripped"] = True
                ctx.blocked.add(netloc)
                logger.error("%s keeps blocking the scraper; stopping this domain (no bypass attempted).", netloc)


def write_summary(ctx: Context, started: datetime, status: str) -> None:
    meta = {"status": status, "started_at": started.isoformat(timespec="seconds"),
            "updated_at": now_iso(),
            "pages_attempted_this_run": ctx.store.attempts - ctx.start_attempts,
            "blocked_domains": sorted(ctx.blocked),
            "selenium_pages_used": ctx.selenium_used,
            "discovery": ctx.discovery_stats}
    build_summary(ctx.store, ctx.cfg, meta)


def monitor(ctx: Context, started: datetime) -> None:
    while not ctx.done.wait(60):
        s = ctx.store
        logger.info("progress | ok=%d/%d attempts=%d | %s", s.total_ok, ctx.target,
                    s.attempts - ctx.start_attempts, dict(s.ok_pub))
        write_summary(ctx, started, "running")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", choices=["discover", "scrape", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="max page attempts this run (smoke test)")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["paths"]["log_file"])
    random.seed(cfg["seed"])
    started = datetime.now(timezone.utc)
    limiter = RateLimiter()
    robots = RobotsCache(cfg["request"]["user_agent"], cfg["request"]["timeout_seconds"])

    cands: list[Candidate] = []
    if args.phase in ("discover", "all"):
        cands = discover(cfg, robots)
    if args.phase == "discover":
        return
    if args.phase == "scrape":
        cands = load_candidates(cfg)

    store = Store(resolve_path(cfg["paths"]["state_db"]), resolve_path(cfg["paths"]["output_csv"]))
    if args.retry_failed:
        store.forget_failed()
    ctx = Context(cfg, store, RequestScraper(cfg, limiter, robots), SeleniumScraper(cfg, limiter, robots), robots, args.limit)
    ctx.discovery_stats = {"candidates_total": len(cands),
                           "candidates_per_publisher": dict(Counter(c.publisher for c in cands)),
                           "candidates_per_method": dict(Counter(c.method for c in cands))}

    by_pub = defaultdict(list)
    for c in cands:
        if canonical_url(c.url) not in store.done:
            by_pub[c.publisher].append(c)
    rng = random.Random(cfg["seed"])
    queues: dict[str, queue.Queue] = defaultdict(queue.Queue)
    for pub, items in by_pub.items():
        rng.shuffle(items)
        room = max(ctx.cap(pub) - store.ok_pub[pub], 0)
        for c in items[: int(room * cfg["queue_multiplier"])]:
            queues[urlparse(c.url).netloc].put(c)
        logger.info("Queue %-20s cap=%d already_ok=%d candidates=%d", pub, ctx.cap(pub), store.ok_pub[pub], len(items))

    threads = []
    for netloc, q in queues.items():
        state = {"lock": threading.Lock(), "blocks": 0, "tripped": False}
        for i in range(cfg["workers_per_domain"]):
            t = threading.Thread(target=worker, args=(netloc, q, state, ctx), daemon=True, name=f"{netloc}-{i}")
            t.start()
            threads.append(t)
    threading.Thread(target=monitor, args=(ctx, started), daemon=True, name="monitor").start()
    logger.info("Scraping started: %d domains, %d threads, target=%d", len(queues), len(threads), ctx.target)

    status = "finished"
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        status = "interrupted"
        logger.warning("Interrupted: stopping workers. Progress is saved; rerun with --phase scrape to resume.")
        ctx.stop.set()
        for t in threads:
            t.join(timeout=60)
    finally:
        ctx.done.set()
        ctx.selenium.close()
        write_summary(ctx, started, status)
        logger.info("Done (%s). Collected so far: %d articles.", status, store.total_ok)
        store.close()


if __name__ == "__main__":
    main()