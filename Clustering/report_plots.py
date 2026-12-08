"""Report figures that show how many clusters were formed, what they are about and how well they are separated.
Run:  python Clustering/report_plots.py     (after Clustering/main.py; re-run after label_cluster.py to get label names)

Writes to Cluster_Data/plots/: cluster_profile.png (size + typical words of every cluster), cluster_similarity.png
(how close the clusters are to each other), cluster_silhouette.png (separation per cluster), k_sweep.png (effect of k)
and cluster_map_tight.png (2-D UMAP with tighter settings, assigned articles only).
"""
from __future__ import annotations
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_samples

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils

log = logging.getLogger("report_plots")
INK, MUTED, GRID, GRAY, BLUE = "#191919", "#666666", "#e6e6e6", "#b8b8b8", "#257de0"
UMAP_CACHE = "Processed_Data/features/embeddings_final_umap2_tight.npy"


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def main() -> None:
    cfg = utils.load_config()
    utils.setup_logging(cfg["paths"]["log_file"])
    R, P, seed = utils.ROOT, cfg["paths"], cfg["seed"]
    out = R / P["out_dir"]
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    cd = pd.read_csv(out / "cluster_data.csv", dtype={"article_id": str}, keep_default_na=False)
    Xf = np.load(R / P["emb_full"])
    cid = cd["cluster_id"].to_numpy(int)
    sizes = {c: int((cid == c).sum()) for c in set(cid) - {-1}}
    ids = sorted(sizes, key=lambda c: -sizes[c])
    labels = {}
    if "cluster_label" in cd.columns:
        labels = cd[cd.cluster_id >= 0].drop_duplicates("cluster_id").set_index("cluster_id")["cluster_label"].to_dict()
    name = lambda c: f"{c} {labels[c]}" if c in labels else f"C{c}"
    samples = {c["cluster_id"]: c for c in json.loads((out / "cluster_samples.json").read_text(encoding="utf-8"))}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    # 1. profile: size and typical words of every cluster
    mx = max(sizes.values())
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(ids) + 1.6), dpi=160)
    for y, c in enumerate(ids):
        ax.barh(y, sizes[c], color=BLUE, height=0.6)
        ax.text(-mx * 0.01, y, name(c), ha="right", va="center", fontsize=9, color=INK)
        ax.text(sizes[c] + mx * 0.01, y, f"{sizes[c]:,}", va="center", fontsize=8, color=INK)
        ax.text(mx * 1.15, y, ", ".join(samples.get(c, {}).get("top_terms", [])[:6]), va="center", fontsize=8, color=MUTED, clip_on=False)
    ax.set_ylim(len(ids) - 0.4, -0.6); ax.set_xlim(0, mx * 1.1); ax.set_yticks([]); ax.set_xticks([])
    clean(ax)
    ax.set_title(f"{len(ids)} clusters: size and most typical words  ({int((cid == -1).sum()):,} articles unassigned)", loc="left", fontsize=12, color=INK)
    fig.savefig(plots / "cluster_profile.png", bbox_inches="tight"); plt.close(fig)

    # 2. similarity between cluster centres
    cent = np.vstack([Xf[cid == c].mean(0) for c in ids])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    S = cent @ cent.T
    D = 1 - S
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(np.clip(D, 0, None), checks=False), "average"))
    S2, nm = S[np.ix_(order, order)], [name(ids[i]) for i in order]
    lo = float(S[~np.eye(len(ids), dtype=bool)].min())
    fig, ax = plt.subplots(figsize=(9.5, 8.5), dpi=160)
    ax.imshow(S2, cmap="Blues", vmin=lo, vmax=1)
    for i in range(len(nm)):
        for j in range(len(nm)):
            ax.text(j, i, f"{S2[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if S2[i, j] > (lo + 1) / 2 else INK)
    ax.set_xticks(range(len(nm))); ax.set_xticklabels(nm, rotation=60, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(nm))); ax.set_yticklabels(nm, fontsize=8, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Cosine similarity between cluster centres (darker = closer topics)", loc="left", fontsize=12, color=INK)
    fig.savefig(plots / "cluster_similarity.png", bbox_inches="tight"); plt.close(fig)

    # 3. silhouette per cluster (random sample of assigned articles)
    rng = np.random.RandomState(seed)
    idx = rng.choice(np.where(cid >= 0)[0], size=min(10000, int((cid >= 0).sum())), replace=False)
    sv = silhouette_samples(Xf[idx], cid[idx], metric="cosine")
    rows = sorted(((name(c), float(sv[cid[idx] == c].mean()), float((sv[cid[idx] == c] < 0).mean())) for c in ids), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(rows) + 1.4), dpi=160)
    ax.barh([r[0] for r in rows], [r[1] for r in rows], color=BLUE, height=0.62)
    for y, r in enumerate(rows):
        ax.text(max(r[1], 0) + 0.002, y, f"{r[1]:.3f}  |  {r[2]:.0%} below 0", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.axvline(float(sv.mean()), color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_xlim(min(0, rows[0][1]) - 0.005, max(r[1] for r in rows) * 1.9)
    ax.set_title(f"Mean silhouette per cluster (dashed = overall {sv.mean():.3f}; low values = overlapping topics)", loc="left", fontsize=11, color=INK)
    clean(ax); ax.set_xticks([])
    fig.savefig(plots / "cluster_silhouette.png", bbox_inches="tight"); plt.close(fig)

    # 4. effect of k (KMeans experiments from Cluster_Data/summary.json)
    km = summary["experiments"]["kmeans"]
    ks = sorted(int(k) for k in km)
    fk = summary.get("refinement", {}).get("k_before", summary["final_model"]["k"])   # k of the KMeans sweep (before the split)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=160)
    for ax, key, title in zip(axes, ("silhouette_cosine", "davies_bouldin"), ("Silhouette (higher is better)", "Davies-Bouldin (lower is better)")):
        ys = [km[str(k)][key] for k in ks]
        ax.plot(ks, ys, color=BLUE, linewidth=2, marker="o", markersize=5)
        ax.plot([fk], [km[str(fk)][key]], marker="o", markersize=9, color=BLUE, markerfacecolor="white", markeredgewidth=2)
        ax.set_xticks(ks); ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.6); clean(ax); ax.set_xlabel("k (number of clusters)", fontsize=8, color=MUTED)
    fig.suptitle(f"KMeans: metrics are almost flat in k, so k = {fk} was chosen by cluster sizes and manual inspection (ring)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(plots / "k_sweep.png", bbox_inches="tight"); plt.close(fig)

    # 5. tighter 2-D UMAP, assigned articles only (viewing aid, not used by the clustering)
    p = R / UMAP_CACHE
    if p.exists():
        Z = np.load(p)
    else:
        import umap
        log.info("computing the 2-D UMAP (a few minutes) ...")
        Z = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.05, metric="cosine", random_state=seed).fit_transform(
            np.load(R / P["emb_pca"])).astype(np.float32)
        np.save(p, Z)
    tab = plt.get_cmap("tab20")
    col = lambda i: tab([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19][i % 20])
    fig, ax = plt.subplots(figsize=(11, 8), dpi=160)
    for i, c in enumerate(ids):
        m = cid == c
        ax.scatter(Z[m, 0], Z[m, 1], s=2.5, color=col(i), alpha=0.65, linewidths=0, rasterized=True)
    for c in ids:
        m = cid == c
        ax.text(np.median(Z[m, 0]), np.median(Z[m, 1]), name(c), fontsize=8.5, color=INK, ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("News article clusters (2-D UMAP, assigned articles only)", loc="left", fontsize=13, color=INK, pad=22)
    ax.text(0, 1.005, "a 2-D view of 384-d data cannot separate overlapping topics perfectly; labels sit at the median position of each cluster",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(plots / "cluster_map_tight.png", bbox_inches="tight"); plt.close(fig)
    log.info("report plots saved in %s", P["out_dir"] + "/plots")


if __name__ == "__main__":
    main()