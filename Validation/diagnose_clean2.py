import re, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "Clean_Data"
rd = lambda p, **k: pd.read_csv(p, dtype=str, keep_default_na=False, **k)
df, rm, rv = rd(C / "clean_data.csv"), rd(C / "removed_records.csv"), rd(C / "review_records.csv")
print("== removed by source/reason"); print(rm.groupby(["source", "reason"]).size().to_string())
print("\n== review:", rv.reason.value_counts().to_dict(), rv.source.value_counts().to_dict())
lp = rm[rm.reason == "listing_or_tag_page"]; nt = lp[~lp.origin.str.contains("/tag/")]
print("\n== listing pages removed WITHOUT /tag/ in url:", len(nt), "of", len(lp))
raw = rd(ROOT / "Scraper_Data" / "scrapped_data.csv", usecols=["article_id", "content"]).set_index("article_id")
for _, r in nt.sample(min(6, len(nt)), random_state=1).iterrows():
    print(" ", r.origin[-60:], "|", r.title[:40], "|", raw.loc[r.article_id, "content"][:200].replace("\n", " | "))
st = pd.Series([len(a) > 20 and c.lower().startswith(a.lower()) for a, c in zip(df.title, df.content)], index=df.index)
print("\n== still starts with title:", int(st.sum()), df[st].source.value_counts().to_dict())
for _, r in df[st].sample(min(6, int(st.sum())), random_state=1).iterrows(): print(" ", repr(r.title[:50]), "->", repr(r.content[:120]))
d = df.content.str.extract(r"(?m)^(All facts and information[^\n]*)$")[0].dropna()
print("\n== disclaimer variants:", d.value_counts().head(3).to_dict())
mj = re.compile("\u00c3.|\u00e2\u20ac|\u00c2 ")
for t in df.content[df.content.str.contains(mj)].head(3):
    m = mj.search(t); print(" mojibake:", t[max(0, m.start() - 40):m.end() + 40].replace("\n", " | "))
