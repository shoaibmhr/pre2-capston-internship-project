"""Dev utility: test article-page extraction per publisher (requests + trafilatura)."""
import gzip
import json
import re
import time
import urllib.robotparser as rp
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import requests
import trafilatura

ROOT = Path(__file__).resolve().parent.parent
cfg = json.load(open(ROOT / "Scraping" / "config.json", encoding="utf-8"))
UA = cfg["request"]["user_agent"]
H = {"User-Agent": UA}
_robots = {}


def robots_ok(url):
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        parser = rp.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers=H, timeout=15)
            parser.parse(r.text.splitlines() if r.status_code == 200 else [])
        except Exception:
            parser = None
        _robots[base] = parser
    parser = _robots[base]
    return "n/a" if parser is None else ("yes" if parser.can_fetch(UA, url) else "NO")


def sitemap_urls(url, n=3):
    r = requests.get(url, headers=H, timeout=30)
    data = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
    return re.findall(r"<loc>\s*(.*?)\s*</loc>", data.decode("utf-8", "ignore"))[:n]


samples = []  # (publisher, kind, url)
first_feed = {}
for f in cfg["rss_feeds"]:
    if f["publisher"] != "Al Jazeera":
        first_feed.setdefault(f["publisher"], f["url"])
for pub, feed_url in first_feed.items():
    try:
        d = feedparser.parse(requests.get(feed_url, headers=H, timeout=20).content)
        for e in d.entries[:2]:
            samples.append((pub, "rss", e.link))
    except Exception:
        pass
for pub, sm in {
    "Express Tribune": "https://tribune.com.pk/sitemap/posts-24.xml",
    "Nation": "https://www.nation.com.pk/sitemap_2017-11-27.xml",
    "Arab News Pakistan": "https://www.arabnews.pk/sitemap/25",
}.items():
    try:
        for u in sitemap_urls(sm, 2):
            samples.append((pub, "archive", u))
    except Exception:
        pass

print(f"{'HTTP':<6}{'CHARS':>7}  T D A  ROBOTS  KIND     PUBLISHER | URL")
for pub, kind, url in samples:
    time.sleep(1)
    code, chars, t = "ERR", 0, ("-", "-", "-")
    try:
        r = requests.get(url, headers=H, timeout=30)
        code = r.status_code
        out = trafilatura.extract(r.text, output_format="json", with_metadata=True)
        if out:
            j = json.loads(out)
            chars = len(j.get("text") or "")
            t = tuple("Y" if j.get(k) else "-" for k in ("title", "date", "author"))
    except Exception:
        pass
    flag = "  <-- selenium?" if code == 200 and chars < 500 else ""
    print(f"{code!s:<6}{chars:>7}  {' '.join(t)}  {robots_ok(url):<7}{kind:<9}{pub} | {url[:70]}{flag}")
