"""Refinement of catch-all clusters (hierarchical split).

The manual purity check (15 random titles per cluster) showed that two clusters have no single topic
(C8 = local/civic news, C9 = world news + tech + health). They are split with KMeans *inside* the cluster
(parameters: config.json -> refinement); all other clusters stay exactly as they were.

Run:  python Clustering/refine_clusters.py      (after main.py; afterwards run label_cluster.py and report_plots.py)
Re-runnable: it always starts from the k=15 backups (cluster_data_k15.csv, summary_k15.json, cluster_samples_k15.json).
Writes: Cluster_Data/cluster_data.csv (cluster_id = refined, cluster_id_k15 = before), cluster_samples.json, summary.json.
"""
from __future__ import annotations
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cluster
import utils

log = logging.getLogger("refine")


def main() -> None:
    cfg = utils.load_config()
    utils.setup_logging(cfg["paths"]["log_file"])
    rc, seed, R, P = cfg["refinement"], cfg["seed"], utils.ROOT, cfg["paths"]
    out, t0 = R / P["out_dir"], time.time()
    for name, bak in (("cluster_data.csv", "cluster_data_k15.csv"), ("summary.json", "summary_k15.json"),
                      ("cluster_samples.json", "cluster_samples_k15.json")):
        if not (out / bak).exists():
            shutil.copy(out / name, out / bak)           # first run: keep the original k=15 result
    cd = pd.read_csv(out / "cluster_data_k15.csv", dtype={"article_id": str}, keep_default_na=False)
    cd = cd.drop(columns=[c for c in ("cluster_label", "cluster_id_k15") if c in cd.columns])
    pdf = pd.read_csv(R / P["data"], dtype=str, keep_default_na=False)
    assert (cd["article_id"].to_numpy() == pdf["article_id"].to_numpy()).all(), "row order differs from processed_data.csv"
    Xf, Xp = np.load(R / P["emb_full"]), np.load(R / P["emb_pca"])
    assert len(cd) == len(Xf) == len(Xp)
    sample = cfg["evaluation"]["silhouette_sample"]

    old = cd["cluster_id"].to_numpy(int)
    new = old.copy()
    next_id = int(old.max()) + 1
    split_info = {}
    for key, parts in rc["split_clusters"].items():
        c, parts = int(key), int(parts)
        idx = np.where(old == c)[0]
        part = KMeans(n_clusters=parts, n_init=rc["n_init"], random_state=seed).fit_predict(Xp[idx])
        split_info[str(c)] = []
        for s in range(parts):
            members = idx[part == s]
            nid = c if s == 0 else next_id               # first part keeps the old id, the others get new ids
            next_id += 0 if s == 0 else 1
            new[members] = nid
            split_info[str(c)].append({"new_cluster_id": nid, "size": int(len(members))})
    before = eval_cluster.evaluate(Xf, old, sample, seed)
    after = eval_cluster.evaluate(Xf, new, sample, seed)
    log.info("before %s", before)
    log.info("after  %s", after)

    ids = sorted(set(new) - {-1})
    dist = np.full(len(new), np.inf)
    for c in ids:
        m = new == c
        cen = Xf[m].mean(0)
        dist[m] = 1 - Xf[m] @ (cen / np.linalg.norm(cen))
    tf = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)
    M = tf.fit_transform(pdf["text_for_embedding"])
    terms = np.array(tf.get_feature_names_out())
    rng = np.random.RandomState(seed)
    ns, nt = cfg["samples"]["per_cluster"], cfg["samples"]["top_terms"]
    clusters = []
    for c in sorted(ids, key=lambda c: -int((new == c).sum())):
        idx = np.where(new == c)[0]
        near = idx[np.argsort(dist[idx])[: ns // 2]]
        rest = np.setdiff1d(idx, near)
        rand = rng.choice(rest, size=min(ns - len(near), len(rest)), replace=False)
        src = pd.Series(pdf["source"].to_numpy()[idx]).value_counts(normalize=True)
        clusters.append({
            "cluster_id": int(c), "size": int(len(idx)), "share": round(len(idx) / len(cd), 4),
            "sources": {s: round(float(v), 3) for s, v in src.head(4).items()},
            "top_terms": terms[np.asarray(M[idx].mean(0)).ravel().argsort()[::-1][:nt]].tolist(),
            "samples": [{"article_id": pdf["article_id"].iat[i], "title": pdf["title"].iat[i], "summary": pdf["summary"].iat[i][:300]}
                        for i in list(near) + list(rand)]})
    (out / "cluster_samples.json").write_text(json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8")
    cd["cluster_id_k15"] = old
    cd["cluster_id"] = new
    cd.to_csv(out / "cluster_data.csv", index=False, encoding="utf-8")

    sm = json.loads((out / "summary_k15.json").read_text(encoding="utf-8"))
    sm["refinement"] = {
        "refined_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1),
        "reason": "manual purity check (15 random titles per cluster) found no single topic in two clusters: C8 (local and civic news of Pakistan) "
                  "and C9 (world news, technology, health and society); the other 13 clusters were coherent",
        "method": "KMeans inside each of these clusters on the PCA-50 embeddings (split_clusters in config.json); other clusters unchanged",
        "split": split_info, "k_before": before["n_clusters"], "k_after": after["n_clusters"],
        "evaluation_before": before, "evaluation_after": after,
        "note": "silhouette stays around 0.05 because news topics overlap; the split was accepted because the parts have readable, different "
                "topics (checked by top terms and random titles), not because of the silhouette",
        "backups": ["cluster_data_k15.csv", "summary_k15.json", "cluster_samples_k15.json"]}
    sm["final_model"] = dict(sm["final_model"], algorithm="KMeans k=15 + hierarchical split of two catch-all clusters", k=after["n_clusters"], evaluation=after)
    sm["cluster_sizes"] = {str(c["cluster_id"]): c["size"] for c in clusters}
    sm["sources_by_cluster"] = {str(c["cluster_id"]): c["sources"] for c in clusters}
    sm["caveats"] = [x for x in sm.get("caveats", []) if "label_cluster" not in x] + ["cluster labels are added by label_cluster.py (run it after this step)"]
    (out / "summary.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False), encoding="utf-8")

    for c in sorted(split_info, key=int):
        for p in split_info[c]:
            cl = next(x for x in clusters if x["cluster_id"] == p["new_cluster_id"])
            print(f"C{c} -> cluster {p['new_cluster_id']} | {p['size']} articles | terms: {', '.join(cl['top_terms'][:8])}")
    log.info("done in %.0fs | %d clusters | files in %s", time.time() - t0, len(ids), P["out_dir"])


if __name__ == "__main__":
    main()