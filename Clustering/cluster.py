"""Clustering algorithms: KMeans (centroid-based) and HDBSCAN (density-based)."""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans


def run_kmeans(X, k: int, n_init: int, seed: int):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def run_hdbscan(X, min_cluster_size: int, min_samples: int) -> np.ndarray:
    from sklearn.cluster import HDBSCAN  # scikit-learn >= 1.3
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit(X).labels_


def assignment_confidence(km, X) -> np.ndarray:
    """1 - d1/d2 where d1, d2 are the distances to the nearest and second nearest centroid (0 = on the border, 1 = very clear)."""
    d = np.sort(km.transform(X), axis=1)
    return 1.0 - d[:, 0] / np.maximum(d[:, 1], 1e-12)