"""Cluster visualisations and a text overview for the report.  Run:  python Clustering/visualize.py

Needs Cluster_Data/cluster_data.csv (and cluster_samples.json) from main.py; uses cluster_label if label_cluster.py has run.
Writes to Cluster_Data/plots/: cluster_map.png, cluster_panels.png, cluster_sizes.png, cluster_sources.png and
Cluster_Data/cluster_overview.txt (size, publisher mix, frequent terms and sample titles of every cluster).
The 2-D UMAP is only for viewing (cached in Processed_Data/features/embeddings_final_umap2.npy); clustering used other inputs.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils

log = logging.getLogger("visualize")
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
SERIES = ["#257de0", "#f47230", "#00b894"]  # fixed order: blue, orange, aqua
DEFAULTS = {"umap2d": "Processed_Data/features/embeddings_final_umap2.npy", "plots_dir": "Cluster_Data/plots"}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def get_umap2d(cfg, v, R):
    p = R / v["umap2d"]
    if p.exists():
        return np.load(p)
    import umap
    log.info("computing 2-D UMAP for viewing (a few minutes) ...")
    Z = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, metric="cosine", random_state=cfg["seed"]).fit_transform(
        np.load(R / cfg["paths"]["emb_pca"])).astype(np.float32)
    np.save(p, Z)
    return Z


def main() -> None:
    cfg = utils.load_config()
    utils.setup_logging(cfg["paths"]["log_file"])
    v = {**DEFAULTS, **cfg.get("visualization", {})}
    R = utils.ROOT
    out = R / cfg["paths"]["out_dir"]
    plots = R / v["plots_dir"]
    plots.mkdir(parents=True, exist_ok=True)
    cd = pd.read_csv(out / "cluster_data.csv", dtype={"article_id": str}, keep_default_na=False)
    Z = get_umap2d(cfg, v, R)
    assert len(Z) == len(cd), "UMAP rows and cluster_data rows differ"
    cid = cd["cluster_id"].to_numpy(int)
    ids = sorted(set(cid) - {-1})
    labels = {}
    if "cluster_label" in cd.columns:
        labels = cd[cd.cluster_id >= 0].drop_duplicates("cluster_id").set_index("cluster_id")["cluster_label"].to_dict()
    name = lambda c: f"{c} {labels[c]}" if c in labels else f"C{c}"
    sizes = {c: int((cid == c).sum()) for c in ids}
    tab = plt.get_cmap("tab20")
    cmap = lambda i: tab([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19][i % 20])  # strong colours first
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]

    # 1. map of all articles (identity comes from the direct labels, not from colour alone)
    fig, ax = plt.subplots(figsize=(11, 8), dpi=160)
    m = cid == -1
    ax.scatter(Z[m, 0], Z[m, 1], s=2, c=GRAY, alpha=0.35, linewidths=0, rasterized=True)
    for i, c in enumerate(ids):
        p = cid == c
        ax.scatter(Z[p, 0], Z[p, 1], s=2.5, color=cmap(i), alpha=0.6, linewidths=0, rasterized=True)
    for c in ids:
        p = cid == c
        ax.text(np.median(Z[p, 0]), np.median(Z[p, 1]), name(c), fontsize=8.5, color=INK, ha="center", va="center", path_effects=halo)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("News article clusters (2-D UMAP view)", loc="left", fontsize=13, color=INK, pad=22)
    ax.text(0, 1.005, "each dot is one article; grey dots are unassigned (low confidence); labels sit at the median position of a cluster",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    fig.savefig(plots / "cluster_map.png", bbox_inches="tight"); plt.close(fig)

    # 2. one small panel per cluster
    ncol = 5
    nrow = int(np.ceil(len(ids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.7 * nrow), dpi=140)
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, c in zip(np.ravel(axes), ids):
        ax.scatter(Z[:, 0], Z[:, 1], s=0.6, c="#dddddd", linewidths=0, rasterized=True)
        p = cid == c
        ax.scatter(Z[p, 0], Z[p, 1], s=1.5, c=SERIES[0], linewidths=0, rasterized=True)
        ax.set_title(f"{name(c)} ({sizes[c]:,})", fontsize=8.5, color=INK, loc="left")
    fig.suptitle("Where every cluster sits on the same map", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(plots / "cluster_panels.png", bbox_inches="tight"); plt.close(fig)

    # 3. sizes
    order = sorted(ids, key=lambda c: sizes[c])
    rows = [("Unassigned", int(m.sum()), GRAY)] + [(name(c), sizes[c], SERIES[0]) for c in order]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(rows) + 1.2), dpi=160)
    ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for y, r in enumerate(rows):
        ax.text(r[1] + max(sizes.values()) * 0.01, y, f"{r[1]:,}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.12)
    ax.set_title("Articles per cluster", loc="left", fontsize=12, color=INK)
    style(ax); ax.set_xticks([])
    fig.savefig(plots / "cluster_sizes.png", bbox_inches="tight"); plt.close(fig)

    # 4. publisher mix per cluster (are clusters topics or publishers?)
    top = cd.loc[cid >= 0, "source"].value_counts().index[:3].tolist()
    src = cd["source"].where(cd["source"].isin(top), "Other")
    mix = pd.crosstab(cid[cid >= 0], src[cid >= 0], normalize="index")[top + (["Other"] if "Other" in set(src) else [])]
    mix = mix.loc[order]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(order) + 1.6), dpi=160)
    left = np.zeros(len(mix))
    for col, color in zip(mix.columns, SERIES + [GRAY]):
        ax.barh([name(c) for c in mix.index], mix[col], left=left, color=color, height=0.62, edgecolor="white", linewidth=1.2, label=col)
        left += mix[col].to_numpy()
    ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK)
    ax.set_title("Publisher mix inside each cluster", loc="left", fontsize=12, color=INK, pad=24)
    style(ax)
    fig.savefig(plots / "cluster_sources.png", bbox_inches="tight"); plt.close(fig)

    # 5. text overview (table view of the clusters)
    samples = {c["cluster_id"]: c for c in json.loads((out / "cluster_samples.json").read_text(encoding="utf-8"))}
    lines = [f"CLUSTER OVERVIEW - {len(cd):,} articles, {len(ids)} clusters, {int(m.sum()):,} unassigned\n"]
    for c in sorted(ids, key=lambda c: -sizes[c]):
        s = samples.get(c, {})
        mixtxt = ", ".join(f"{k} {100 * x:.0f}%" for k, x in s.get("sources", {}).items())
        lines.append(f"\n=== cluster {name(c)} | {sizes[c]:,} articles ({100 * sizes[c] / len(cd):.1f}%) | {mixtxt}")
        lines.append("    terms: " + ", ".join(s.get("top_terms", [])[:10]))
        lines += [f"    - {x['title'][:100]}" for x in s.get("samples", [])[:6]]
    (out / "cluster_overview.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("plots saved in %s | overview: %s", v["plots_dir"], (out / "cluster_overview.txt").relative_to(R))


if __name__ == "__main__":
    main()