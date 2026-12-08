"""Dev utility: discover sitemaps via robots.txt and count URLs per publisher."""
import gzip
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parent.parent
cfg = json.load(open(ROOT / "Scraping" / "config.json", encoding="utf-8"))
UA = cfg["request"]["user_agent"]
bases = sorted({f"{urlparse(f['url']).scheme}://{urlparse(f['url']).netloc}" for f in cfg["rss_feeds"]})


def get(url):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    data = r.content
    if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", "ignore")


for base in bases:
    print(f"\n== {base}")
    try:
        robots = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=20).text
        maps = re.findall(r"(?im)^sitemap:\s*(\S+)", robots)
    except Exception as e:
        print("  robots error:", type(e).__name__)
        continue
    if not maps:
        print("  no sitemap listed in robots.txt")
        continue
    for m in maps[:5]:
        try:
            xml = get(m)
            n = len(re.findall(r"<loc>", xml))
            kind = "index" if "<sitemapindex" in xml else "urlset"
            print(f"  {kind:7}{n:>7}  {m}")
        except Exception as e:
            print(f"  ERR {type(e).__name__}  {m}")
