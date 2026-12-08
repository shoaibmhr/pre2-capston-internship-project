import pandas as pd
from pathlib import Path

FILES = [
    "Scraper_Data/scrapped_data.csv",
    "Clean_Data/clean_data.csv",
    "Clean_Data/removed_records.csv",
    "Clean_Data/review_records.csv",
    "Processed_Data/processed_data.csv",
    "Cluster_Data/cluster_data.csv",
    "Train-Test_Data/train.csv",
    "Train-Test_Data/val.csv",
    "Train-Test_Data/test.csv",
]
N, SEED = 200, 42

for f in FILES:
    p = Path(f)
    if not p.exists():
        print("MISSING:", f)
        continue
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    s = d.sample(n=min(N, len(d)), random_state=SEED)
    out = p.with_name(p.stem + "_sample.csv")
    s.to_csv(out, index=False, encoding="utf-8")
    print(out, "->", len(s), "rows of", len(d))
