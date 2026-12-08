"""Clustering entry point.  Run:  python Clustering/main.py

Compares KMeans (several k) and HDBSCAN (several min_cluster_size), keeps the configured KMeans model as the final
clustering, marks low-confidence articles as unassigned (cluster_id = -1) and writes Cluster_Data/cluster_data.csv,
Cluster_Data/summary.json and Cluster_Data/cluster_samples.json (input for cluster labeling).
"""
from __future__ import annotations
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster
import eval_cluster
import utils

log = logging.getLogger("clustering")


def main() -> None:
    cfg = utils.load_config()
    utils.setup_logging(cfg["paths"]["log_file"])
    t0, started = time.time(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    seed, R, P = cfg["seed"], utils.ROOT, cfg["paths"]
    df = pd.read_csv(R / P["data"], dtype=str, keep_default_na=False)
    Xf, Xp, Xu = np.load(R / P["emb_full"]), np.load(R / P["emb_pca"]), np.load(R / P["emb_umap"])
    n = len(df)
    assert n == len(Xf) == len(Xp) == len(Xu), "rows and features do not match"
    assert (df["feature_row"].astype(int).to_numpy() == np.arange(n)).all(), "feature_row order is broken"
    sample = cfg["evaluation"]["silhouette_sample"]
    kcfg, hcfg = cfg["kmeans"], cfg["hdbscan"]

    experiments = {"kmeans": {}, "hdbscan": {}}
    for k in kcfg["k_values"]:
        lab = cluster.run_kmeans(Xp, k, kcfg["n_init"], seed).labels_
        experiments["kmeans"][str(k)] = eval_cluster.evaluate(Xf, lab, sample, seed)
        log.info("kmeans k=%d | %s", k, experiments["kmeans"][str(k)])
    hdb = {}
    for m in hcfg["min_cluster_size"]:
        lab = cluster.run_hdbscan(Xu, m, hcfg["min_samples"])
        hdb[m] = lab
        experiments["hdbscan"][str(m)] = eval_cluster.evaluate(Xf, lab, sample, seed)
        log.info("hdbscan min_cluster_size=%d | %s", m, experiments["hdbscan"][str(m)])

    # final model
    k = kcfg["final_k"]
    km = cluster.run_kmeans(Xp, k, kcfg["n_init"], seed)
    conf = cluster.assignment_confidence(km, Xp)
    thr = float(np.quantile(conf, cfg["unassigned_quantile"]))
    final = np.where(conf >= thr, km.labels_, -1)
    final_eval = eval_cluster.evaluate(Xf, final, sample, seed)
    log.info("final kmeans k=%d | confidence threshold %.4f | %s", k, thr, final_eval)

    ok = [m for m in hdb if experiments["hdbscan"][str(m)]["silhouette_cosine"] is not None]
    best_h = max(ok, key=lambda m: experiments["hdbscan"][str(m)]["silhouette_cosine"]) if ok else None

    out = R / P["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cd = df[["article_id", "title", "source", "summary"]].copy()
    cd["kmeans_cluster"] = km.labels_
    cd["cluster_id"] = final
    cd["assignment_confidence"] = np.round(conf, 4)
    if best_h is not None:
        cd["hdbscan_cluster"] = hdb[best_h]
    cd.to_csv(out / "cluster_data.csv", index=False, encoding="utf-8")

    # representative samples per cluster for the labeling step
    cent = np.vstack([Xf[final == c].mean(0) for c in range(k)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    dist = np.where(final >= 0, 1 - np.einsum("ij,ij->i", Xf, cent[np.maximum(final, 0)]), np.inf)
    tf = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)
    M = tf.fit_transform(df["text_for_embedding"])
    terms = np.array(tf.get_feature_names_out())
    rng = np.random.RandomState(seed)
    ns, nt = cfg["samples"]["per_cluster"], cfg["samples"]["top_terms"]
    clusters = []
    for c in np.argsort(-np.bincount(final[final >= 0], minlength=k)):
        idx = np.where(final == c)[0]
        near = idx[np.argsort(dist[idx])[: ns // 2]]
        rest = np.setdiff1d(idx, near)
        rand = rng.choice(rest, size=min(ns - len(near), len(rest)), replace=False)
        src = pd.Series(df["source"].to_numpy()[idx]).value_counts(normalize=True)
        clusters.append({
            "cluster_id": int(c), "size": int(len(idx)), "share": round(len(idx) / n, 4),
            "sources": {s: round(float(v), 3) for s, v in src.head(4).items()},
            "top_terms": terms[np.asarray(M[idx].mean(0)).ravel().argsort()[::-1][:nt]].tolist(),
            "samples": [{"article_id": df["article_id"].iat[i], "title": df["title"].iat[i], "summary": df["summary"].iat[i][:300]}
                        for i in list(near) + list(rand)]})
    (out / "cluster_samples.json").write_text(json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "started_at": started, "seconds": round(time.time() - t0, 1), "records": n, "seed": seed,
        "inputs": {"kmeans": "PCA-50 of the title+summary sentence embeddings", "hdbscan": "UMAP-15 of the same embeddings",
                   "evaluation_space": "full 384-d embeddings, cosine distance (noise excluded)"},
        "experiments": experiments,
        "final_model": {"algorithm": "KMeans", "k": k, "n_init": kcfg["n_init"], "evaluation": final_eval,
                        "why": "full coverage of the articles, interpretable and balanced clusters; the choice of k is based on the k sweep, the cluster size "
                               "distribution and the manual inspection of sampled titles, not on silhouette alone"},
        "unassigned_handling": {"rule": "assignment confidence = 1 - d1/d2 (nearest vs second nearest centroid); the lowest "
                                        f"{int(cfg['unassigned_quantile'] * 100)}% are marked cluster_id = -1 and are not used as training data",
                                "threshold": round(thr, 4), "unassigned_articles": int((final == -1).sum())},
        "density_based_comparison": {"best_min_cluster_size": best_h, "note": "HDBSCAN labels are kept in cluster_data.csv (hdbscan_cluster, -1 = noise) for comparison"},
        "cluster_sizes": {str(c["cluster_id"]): c["size"] for c in clusters},
        "sources_by_cluster": {str(c["cluster_id"]): c["sources"] for c in clusters},
        "caveats": ["silhouette values on sentence embeddings of news text are low because topics overlap; manual inspection is part of the evaluation",
                    "cluster labels are added in the next step (label_cluster.py)"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("done in %.0fs | %s", time.time() - t0, P["out_dir"])


if __name__ == "__main__":
    main()