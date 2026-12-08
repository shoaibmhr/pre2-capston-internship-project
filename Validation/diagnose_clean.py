import re, pandas as pd
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT/"Clean_Data"/"clean_data.csv", dtype=str, keep_default_na=False)
def snip(txt, m, w=60): return txt[max(0,m.start()-w):m.end()+w].replace("\n"," | ")

print("== 1. bad origins (37):"); print(df[~df.origin.str.match(r"^https?://\S+$")].origin.head(8).tolist())

print("\n== 2. tag/listing pages still in clean")
tag = df.origin.str.contains(r"/(?:tag|topic|topics|author|category|section)/", regex=True)
print("origin has /tag/ etc:", int(tag.sum()), df[tag].source.value_counts().to_dict())
by = df.content.map(lambda c: sum(bool(re.match(r"^By .+ \u00b7 ", l)) for l in c.splitlines()))
lst = by >= 5
print("content with >=5 'By X . date' lines:", int(lst.sum()), df[lst].source.value_counts().to_dict())
print("examples:", df[lst].origin.head(4).tolist())

print("\n== 3. content starts with title, by source")
st = pd.Series([len(a)>20 and c.lower().startswith(a.lower()) for a,c in zip(df.title, df.content)], index=df.index)
print(df[st].source.value_counts().to_dict())

print("\n== 4. footer lines, counts of docs")
pats = {"Dawn 'Published in Dawn'": ("Dawn", r"^Published in Dawn"), "Tribune COMMENTS (n)": ("Express Tribune", r"^COMMENTS(?: \(\d+\))?$"),
        "BBC Get in touch": ("BBC", r"^Get in touch$"), "Tribune sole responsibility": ("Express Tribune", r"^All facts and information"),
        "Arab News HIGHLIGHTS": ("Arab News Pakistan", r"^HIGHLIGHTS$")}
for k,(s,p) in pats.items():
    sub = df[df.source==s]
    print(k, int(sub.content.map(lambda c: any(re.match(p,l.strip()) for l in c.splitlines())).sum()), "of", len(sub))

print("\n== 5. mojibake examples")
mj = re.compile("\u00c3.|\u00e2\u20ac|\u00c2 ")
for t in df.content[df.content.str.contains(mj)].head(5): print(" ", snip(t, mj.search(t)))

print("\n== 6. js regex matches (term counts + examples)")
js = re.compile(r"(?i)<script|function\s*\(|window\.|document\.getElementById|googletag")
cnt = Counter(m.group(0).lower() for t in df.content for m in [js.search(t)] if m)
print(cnt)
k = 0
for t in df.content:
    m = js.search(t)
    if m and "window" not in m.group(0).lower():
        print(" ", snip(t, m)); k += 1
        if k >= 4: break

print("\n== 7. low alpha ratio examples")
alpha = df.content.map(lambda x: sum(ch.isalpha() for ch in x)/max(len(x),1))
for _, r in df[alpha<0.6].head(5).iterrows(): print(" ", r.source, "|", r.title[:50], "|", round(sum(ch.isalpha() for ch in r.content)/len(r.content),2), "|", r.content[:100].replace("\n"," | "))

print("\n== 8. arabic-script examples")
arab = df.content.map(lambda x: len(re.findall(r"[\u0600-\u06FF]", x))/max(len(x),1))
print(df[arab>0.2][["source","title"]].head(5).values.tolist())

print("\n== 9. author values")
for s, sub in df.groupby("source"): print(s, sub.author.value_counts().head(3).to_dict())

print("\n== 10. generic repeated titles")
tn = df.title.str.lower().str.strip(); g = tn.value_counts()
for tt in g[g>1].head(6).index: print(tt[:40], dict(df[tn==tt].source.value_counts()))
