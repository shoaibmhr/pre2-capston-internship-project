"""Read-only validation of Clean_Data/clean_data.csv."""
import json, re, hashlib, random
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "Clean_Data"
OUT = ROOT / "Validation" / "results"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(C / "clean_data.csv", dtype=str, keep_default_na=False)
summ = json.load(open(C / "summary.json", encoding="utf-8"))
res = []

def check(name, count, limit=0):
    st = "OK" if count <= limit else "CHECK"
    res.append({"check": name, "count": int(count), "status": st})
    print(f"{st:5} {name}: {int(count)}")

norm = lambda x: re.sub(r"\s+", " ", x.lower()).strip()
print("rows:", len(df), "| columns:", list(df.columns))

# 1. reconciliation and ids
def nrows(p):
    f = C / p
    return len(pd.read_csv(f, usecols=["article_id"], dtype=str)) if f.exists() else 0
rev, rem = nrows("review_records.csv"), nrows("removed_records.csv")
raw_ids = set(pd.read_csv(ROOT / "Scraper_Data" / "scrapped_data.csv", usecols=["article_id"], dtype=str).article_id)
print("raw", len(raw_ids), "| clean", len(df), "| review", rev, "| removed", rem)
check("raw != clean+review+removed", int(len(raw_ids) != len(df) + rev + rem))
check("clean ids not in raw", (~df.article_id.isin(raw_ids)).sum())
check("duplicate article_id", df.article_id.duplicated().sum())
check("duplicate origin (url)", df.origin.duplicated().sum())
for f in ("review_records.csv", "removed_records.csv"):
    if (C / f).exists():
        ids = set(pd.read_csv(C / f, usecols=["article_id"], dtype=str).article_id)
        check(f"ids of {f} also in clean", len(ids & set(df.article_id)))

# 2. required fields, urls
for c in ["title", "source", "origin", "content", "time"]:
    check(f"empty {c}", (df[c].str.strip() == "").sum())
print("missing author:", int((df.author.str.strip() == "").sum()), "| missing description:", int((df.description.str.strip() == "").sum()))
check("origin not http(s) url", (~df.origin.str.match(r"^https?://\S+$")).sum())
check("tag pages in clean", df.origin.str.contains("/tag/").sum())
check("content with >=5 By-X-date lines", df.content.map(lambda c: sum(bool(re.match(r"^By .{1,60} \u00b7 ", l.strip())) for l in c.splitlines()) >= 5).sum())
for _lab, _p in {"Dawn footer": r"(?m)^Published in Dawn", "Tribune COMMENTS": r"(?m)^COMMENTS(?: \(\d+\))?$", "BBC Get in touch": r"(?m)^Get in touch$", "Tribune disclaimer": r"(?m)^All facts and information", "HIGHLIGHTS": r"(?m)^HIGHLIGHTS$"}.items():
    check(f"footer left: {_lab}", df.content.str.contains(_p, regex=True).sum())

# 3. time
t = pd.to_datetime(df.time, errors="coerce", utc=True)
check("unparseable time", t.isna().sum())
print("time range:", t.min(), "->", t.max())
check("time in future", (t > pd.Timestamp.now(tz="UTC")).sum())

# 4. duplicates
cn = df.content.map(norm)
check("dup content (exact)", cn.map(lambda x: hashlib.md5(x.encode()).hexdigest()).duplicated().sum())
check("dup lead 400 chars", cn.str[:400].duplicated().sum())
tn = df.title.map(norm)
check("dup (source,title)", pd.Series(list(zip(df.source, tn))).duplicated().sum())
g = tn.value_counts()
check("titles repeated across rows (extra rows)", (g[g > 1] - 1).sum())
print("most repeated titles:", [(k[:60], int(v)) for k, v in g.head(5).items()])
lead = cn.str[:200]; gl = lead.value_counts()
print("most repeated 200-char leads:", [(k[:50], int(v)) for k, v in gl.head(3).items()])

# 5. text hygiene
pat = {
    "html tags": r"<[a-zA-Z/!][^>]*>",
    "html entities": r"&(nbsp|amp|quot|lt|gt|#\d+);",
    "mojibake": r"\u00c3.|\u00e2\u20ac|\u00c2 ",
    "replacement char": "\ufffd",
    "control chars": r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
    "zero-width": r"[\u200b-\u200f\ufeff]",
    "script/js text": r"(?i)<script|function\s*\(|document\.getElementById|googletag",
    "3+ newlines": r"\n{3,}",
    "double spaces": r"[ \t]{2,}",
}
for k, p in pat.items():
    check(f"content has {k}", df.content.str.contains(p, regex=True).sum())
    if k in ("html tags", "html entities", "mojibake", "replacement char"):
        check(f"title has {k}", df.title.str.contains(p, regex=True).sum())
print("content with urls (info):", int(df.content.str.contains(r"https?://").sum()))
check("content starts with title (repeated)", sum(c.lower().startswith(a.lower()) for a, c in zip(df.title, df.content) if len(a) > 20))

# 6. length / quality
L = df.content.str.len()
print("content length by source:")
print(L.groupby(df.source).describe(percentiles=[.01, .5, .99])[["count", "min", "1%", "50%", "99%", "max"]].round(0).to_string())
print("title length min/max:", df.title.str.len().min(), df.title.str.len().max())
alpha = df.content.map(lambda x: sum(ch.isalpha() for ch in x) / max(len(x), 1))
check("alpha ratio < 0.6", (alpha < 0.6).sum())
arab = df.content.map(lambda x: len(re.findall(r"[\u0600-\u06FF]", x)) / max(len(x), 1))
check("content mostly Arabic/Urdu script (>0.2)", (arab > 0.2).sum())

# 7. leftover boilerplate: lines repeated in many docs, plus common first/last lines
print("\nrepeated lines still in clean content (docs>=40):")
for src, sub in df.groupby("source"):
    cnt, first, last = Counter(), Counter(), Counter()
    for c in sub.content:
        ls = [x.strip() for x in c.splitlines() if x.strip()]
        cnt.update({x for x in ls if len(x) <= 150})
        if ls: first[ls[0][:100]] += 1; last[ls[-1][:100]] += 1
    top = [(k[:70], v) for k, v in cnt.most_common(4) if v >= 40]
    if top: print(" ", src, "repeated:", top)
    tf = [(k[:60], v) for k, v in first.most_common(2) if v >= 40]
    tl = [(k[:60], v) for k, v in last.most_common(2) if v >= 40]
    if tf: print(" ", src, "common first line:", tf)
    if tl: print(" ", src, "common last line:", tl)

# 8. samples (also saved to file)
rnd = random.Random(42)
out = []
for src, sub in df.groupby("source"):
    for i in rnd.sample(range(len(sub)), min(3 if len(sub) > 5000 else 1, len(sub))):
        r = sub.iloc[i]
        out.append(f"[{src}] {r.time} | {r.title}\n{r.origin}\nSTART: {r.content[:500]!r}\nEND: {r.content[-300:]!r}\n")
(OUT / "validation_samples.txt").write_text("\n".join(out), encoding="utf-8")
print("\nSAMPLES (short):")
for o in out[:6]:
    print(o[:700]); print("-" * 40)

bad = [r for r in res if r["status"] != "OK"]
json.dump({"results": res, "failed": len(bad)}, open(OUT / "validation.json", "w", encoding="utf-8"), indent=2)
print("\nCHECKS NEEDING ATTENTION:", len(bad), [r["check"] for r in bad])
