"""Dev utility: read-only audit of Scraper_Data/scrapped_data.csv."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "Scraper_Data" / "scrapped_data.csv", dtype=str, keep_default_na=False)
n = len(df)
print(f"rows={n} | columns={list(df.columns)}")
print(f"unique origin={df.origin.nunique()} | unique article_id={df.article_id.nunique()}")
print(f"duplicate (source,title)={df.duplicated(['source','title']).sum()}")
h = df.content.map(lambda s: hashlib.md5(s.encode('utf-8')).hexdigest())
print(f"duplicate content={h.duplicated().sum()}")

df["chars"] = df.content.str.len()
blank = lambda c: (df[c].str.strip() == "")
g = df.groupby("source")
t = pd.DataFrame({
    "n": g.size(),
    "share%": (g.size() / n * 100).round(1),
    "med_chars": g.chars.median().round(0),
    "p10_chars": g.chars.quantile(0.1).round(0),
    "<300%": (g.apply(lambda x: (x.chars < 300).mean() * 100)).round(1),
    "no_title%": g.apply(lambda x: (x.title.str.strip() == "").mean() * 100).round(1),
    "no_author%": g.apply(lambda x: (x.author.str.strip() == "").mean() * 100).round(1),
    "no_time%": g.apply(lambda x: (x.time.str.strip() == "").mean() * 100).round(1),
    "no_desc%": g.apply(lambda x: (x.description.str.strip() == "").mean() * 100).round(1),
}).sort_values("n", ascending=False)
print("\n", t.to_string())

dt = pd.to_datetime(df.time, errors="coerce")
print(f"\ntime: unparseable={dt.isna().sum()} | min={dt.min()} | max={dt.max()} | before 2024-12-01={(dt < '2024-12-01').sum()}")
top3 = df.source.value_counts().index[:3]
grp = df.source.where(df.source.isin(top3), "Other")
print("\narticles per month:\n", pd.crosstab(dt.dt.to_period("M").astype(str), grp).to_string())

print(f"\ncontent <300 chars: {(df.chars < 300).sum()} | >30000 chars: {(df.chars > 30000).sum()} | title <10 chars: {(df.title.str.len() < 10).sum()}")
nonascii = df.content.map(lambda s: sum(ord(c) > 127 for c in s[:500]) / max(len(s[:500]), 1))
print(f"mostly non-English (>30% non-ASCII): {(nonascii > 0.3).sum()}")
rep = df.content.str[:60].value_counts()
print("\nmost repeated content openings (possible boilerplate):\n", rep[rep > 30].head(5).to_string())

s = json.load(open(ROOT / "Scraper_Data" / "summary.json", encoding="utf-8"))
print("\nsummary.json: success_rate=", s["success_rate"], "| status=", s["run"]["status"])
print("non_ok:", s["non_ok_outcomes"][:6])
