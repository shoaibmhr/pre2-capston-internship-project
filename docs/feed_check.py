"""Dev utility: verify RSS feeds in Scraping/config.json (status, items, full-content, robots.txt)."""
import json
import urllib.robotparser as rp
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import requests

ROOT = Path(__file__).resolve().parent.parent
cfg = json.load(open(ROOT / "Scraping" / "config.json", encoding="utf-8"))
UA = cfg["request"]["user_agent"]
_robots = {}


def robots_ok(url):
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        parser = rp.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=15)
            parser.parse(r.text.splitlines() if r.status_code == 200 else [])
            _robots[base] = parser
        except Exception:
            _robots[base] = None
    parser = _robots[base]
    return "n/a" if parser is None else ("yes" if parser.can_fetch(UA, url) else "NO")


print(f"{'HTTP':<6}{'ITEMS':>6}{'FULL':>6}  {'ROBOTS':<7} FEED")
for f in cfg["rss_feeds"]:
    try:
        r = requests.get(f["url"], headers={"User-Agent": UA}, timeout=20)
        d = feedparser.parse(r.content)
        n = len(d.entries)
        full = sum(1 for e in d.entries if e.get("content") and len(e.content[0].value) > 800)
        code = r.status_code
    except Exception:
        code, n, full = "ERR", 0, 0
    print(f"{code!s:<6}{n:>6}{full:>6}  {robots_ok(f['url']):<7} {f['publisher']} | {f['name']}")
