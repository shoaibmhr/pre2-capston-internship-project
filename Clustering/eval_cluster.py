"""Internal clustering evaluation (labels == -1 are noise / unassigned and are excluded from the scores)."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score


def evaluate(X, labels, sample: int, seed: int) -> dict:
    labels = np.asarray(labels)
    m = labels != -1
    ids = np.unique(labels[m])
    out = {"n_clusters": int(len(ids)), "noise_share": round(float(1 - m.mean()), 4)}
    if len(ids) < 2:
        return {**out, "silhouette_cosine": None, "davies_bouldin": None}
    sizes = np.bincount(np.searchsorted(ids, labels[m]))
    out.update({
        "silhouette_cosine": round(float(silhouette_score(X[m], labels[m], metric="cosine",
                                                          sample_size=min(sample, int(m.sum())), random_state=seed)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X[m], labels[m])), 4),
        "smallest_cluster_share": round(float(sizes.min() / m.sum()), 4),
        "largest_cluster_share": round(float(sizes.max() / m.sum()), 4),
    })
    return out