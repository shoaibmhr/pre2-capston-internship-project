"""Cluster map and size chart with the final category labels.
Run from the project root:  python Clustering\\plot_labeled.py
Needs Processed_Data/processed_data.csv (row order = embedding order) and Cluster_Data/cluster_data.csv."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
COORDS = ROOT / "Processed_Data" / "features" / "embeddings_final_umap2.npy"
OUT = ROOT / "Cluster_Data" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

xy = np.load(COORDS)
ids = pd.read_csv(ROOT / "Processed_Data" / "processed_data.csv", usecols=["article_id"], dtype=str)["article_id"]
if len(ids) != len(xy):
    sys.exit(f"Row mismatch: {len(ids)} articles vs {len(xy)} coordinates. Tell me this message.")
cd = pd.read_csv(ROOT / "Cluster_Data" / "cluster_data.csv", dtype=str, keep_default_na=False)
df = pd.DataFrame({"article_id": ids, "x": xy[:, 0], "y": xy[:, 1]}).merge(
    cd[["article_id", "cluster_id", "cluster_label", "label_usable"]], on="article_id", how="inner")
print("plotted articles:", len(df))

def name(r):
    if r.cluster_id == "-1":
        return "Unassigned (low confidence)"
    if str(r.label_usable).lower() != "true":
        return f"Excluded: cluster {r.cluster_id} (mixed topics)"
    return r.cluster_label
df["name"] = df.apply(name, axis=1)

main = df[~df.name.str.startswith(("Unassigned", "Excluded"))]
order = main.name.value_counts().index.tolist()
cmap = plt.get_cmap("tab20")
colors = {n: cmap(i % 20) for i, n in enumerate(order)}

fig, ax = plt.subplots(figsize=(15, 10), dpi=150)
rest = df[df.name.str.startswith(("Unassigned", "Excluded"))]
ax.scatter(rest.x, rest.y, s=3, c="#cccccc", alpha=0.4, linewidths=0, label=f"Unassigned/excluded ({len(rest)})")
for n in order:
    s = main[main.name == n]
    ax.scatter(s.x, s.y, s=4, color=colors[n], alpha=0.7, linewidths=0, label=f"{n} ({len(s)})")
    cx, cy = s.x.median(), s.y.median()
    ax.text(cx, cy, n, fontsize=8, weight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colors[n], alpha=0.85))
ax.set_title("News clusters in 2-D UMAP space, with final category labels", loc="left", fontsize=13, pad=14)
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, markerscale=4, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "cluster_map_labeled.png", bbox_inches="tight")
plt.close(fig)

counts = main.name.value_counts()[::-1]
fig, ax = plt.subplots(figsize=(10, 0.45 * len(counts) + 2), dpi=150)
ax.barh(counts.index, counts.values, color=[colors[n] for n in counts.index])
for i, v in enumerate(counts.values):
    ax.text(v, i, f" {v}", va="center", fontsize=8)
ax.set_title("Articles per labelled category", loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "category_sizes_labeled.png", bbox_inches="tight")
print("saved:", OUT / "cluster_map_labeled.png", "|", OUT / "category_sizes_labeled.png")