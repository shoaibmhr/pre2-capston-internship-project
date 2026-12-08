"""Dev utility: sample child sitemaps of archive-capable publishers to estimate URL volume."""
import gzip
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
UA = json.load(open(ROOT / "Scraping" / "config.json", encoding="utf-8"))["request"]["user_agent"]
TARGETS = {
    "Nation": "https://www.nation.com.pk/sitemap.xml",
    "Express Tribune": "https://tribune.com.pk/sitemap.xml",
    "Arab News Pakistan": "https://www.arabnews.pk/sitemap.xml",
}


def get(url):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    data = r.content
    if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", "ignore")


for name, idx_url in TARGETS.items():
    print(f"\n== {name}")
    try:
        children = re.findall(r"<loc>\s*(.*?)\s*</loc>", get(idx_url))
    except Exception as e:
        print("  index error:", type(e).__name__)
        continue
    mid = len(children) // 2
    sample = children[:3] + children[mid:mid + 2] + children[-3:]
    counts = []
    for c in sample:
        time.sleep(1)
        try:
            xml = get(c)
            n = len(re.findall(r"<loc>", xml))
            dates = re.findall(r"<lastmod>\s*(.*?)\s*</lastmod>", xml)
            span = f"{min(dates)[:10]} .. {max(dates)[:10]}" if dates else "no lastmod"
            counts.append(n)
            print(f"  {n:>6} urls  {span}  {c}")
        except Exception as e:
            print(f"  ERR {type(e).__name__}  {c}")
    if counts:
        est = int(sum(counts) / len(counts) * len(children))
        print(f"  children: {len(children)}  | rough estimate: ~{est:,} URLs")
