import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_csv(Path("Scraper_Data/scrapped_data.csv"), dtype=str, keep_default_na=False)
b = df[df.content.str.startswith("Arab News PK\nEditions")]
print("boilerplate rows:", len(b), "| by source:", b.source.value_counts().to_dict())
for t in b.content.head(2):
    print("-----\n", ascii(t[:700]))
s = df[df.title.str.len() < 10]
print("\nshort titles by source:", s.source.value_counts().to_dict())
print(s[["source", "title"]].sample(15, random_state=1).to_string())
