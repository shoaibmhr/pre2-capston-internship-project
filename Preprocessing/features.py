"""Feature engineering (PRD Step 5).

Text normalisation -> TF-IDF baseline -> sentence embeddings (title / summary / title+summary) -> comparison of the
variants with clustering metrics -> dimensionality reduction (PCA, UMAP) -> stored features, an updated
processed_data.csv (references to the stored features) and the feature_engineering section of Preprocessing/summary.json.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import re
import shutil
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("features")
_MODEL = {}


def resolve(rel: str) -> Path:
    return PROJECT_ROOT / rel


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- text preparation
def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s).strip()


def build_texts(df: pd.DataFrame) -> dict:
    title = df["title"].map(clean_text).tolist()
    summary = df["summary"].map(clean_text).tolist()
    combined = [((t.rstrip(" .!?:;") + ". " + s) if s else t).strip() for t, s in zip(title, summary)]
    return {"title": title, "summary": summary, "title_summary": combined}


def text_hash(texts) -> str:
    return hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- representations
def embed_texts(texts, fcfg: dict) -> np.ndarray:
    """Sentence embeddings with a pre-trained model (L2-normalised so that cosine similarity = dot product)."""
    from sentence_transformers import SentenceTransformer

    name = fcfg["embedding_model"]
    if name not in _MODEL:
        model = SentenceTransformer(name)
        model.max_seq_length = fcfg["max_seq_length"]
        _MODEL[name] = model
        logger.info("embedding model loaded: %s | device: %s | max_seq_length: %d", name, model.device, model.max_seq_length)
    vecs = _MODEL[name].encode(texts, batch_size=fcfg["batch_size"], show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=fcfg["normalize_embeddings"])
    return np.asarray(vecs, dtype=np.float32)


def get_embeddings(variant: str, texts, fcfg: dict, cache_dir: Path, meta: dict) -> np.ndarray:
    path = cache_dir / f"emb_{variant}.npy"
    h = text_hash(texts)
    m = meta.get(variant, {})
    if fcfg["reuse_cached_embeddings"] and path.exists() and m.get("text_md5") == h and m.get("model") == fcfg["embedding_model"]:
        X = np.load(path)
        if X.shape[0] == len(texts):
            logger.info("embeddings '%s' loaded from cache %s %s", variant, rel(path), X.shape)
            return X
    t0 = time.time()
    X = embed_texts(texts, fcfg)
    np.save(path, X)
    meta[variant] = {"text_md5": h, "model": fcfg["embedding_model"], "shape": list(X.shape)}
    logger.info("embeddings '%s' computed in %.0fs %s", variant, time.time() - t0, X.shape)
    return X


def tfidf_baseline(texts, tcfg: dict, seed: int):
    vec = TfidfVectorizer(max_features=tcfg["max_features"], ngram_range=tuple(tcfg["ngram_range"]),
                          min_df=tcfg["min_df"], max_df=tcfg["max_df"], sublinear_tf=tcfg["sublinear_tf"],
                          stop_words=tcfg["stop_words"], lowercase=True)
    M = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=tcfg["svd_components"], random_state=seed)
    Z = normalize(svd.fit_transform(M)).astype(np.float32)
    info = {"vocabulary_size": int(M.shape[1]), "svd_components": tcfg["svd_components"],
            "svd_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4)}
    return Z, info


# ---------------------------------------------------------------- evaluation
def evaluate(X, ks, ecfg: dict, seed: int, X_eval=None) -> dict:
    """Cluster X with KMeans for each k (two seeds); metrics are measured in X_eval (default: X) with cosine distance."""
    Xe = X if X_eval is None else X_eval
    s1, s2 = ecfg["stability_seeds"]
    out = {}
    for k in ks:
        l1 = KMeans(n_clusters=k, n_init=ecfg["n_init"], random_state=s1).fit(X).labels_
        l2 = KMeans(n_clusters=k, n_init=ecfg["n_init"], random_state=s2).fit(X).labels_
        sizes = np.bincount(l1, minlength=k)
        out[str(k)] = {
            "silhouette_cosine": round(float(silhouette_score(Xe, l1, metric="cosine",
                                                              sample_size=min(ecfg["silhouette_sample"], len(l1)), random_state=seed)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(Xe, l1)), 4),
            "stability_ari": round(float(adjusted_rand_score(l1, l2)), 4),
            "smallest_cluster_share": round(float(sizes.min() / len(l1)), 4),
            "largest_cluster_share": round(float(sizes.max() / len(l1)), 4),
        }
    return out


def mean_of(res: dict, key: str) -> float:
    return round(float(np.mean([v[key] for v in res.values()])), 4)


def summarize(res: dict) -> dict:
    return {"by_k": res, "mean_silhouette": mean_of(res, "silhouette_cosine"),
            "mean_davies_bouldin": mean_of(res, "davies_bouldin"), "mean_stability_ari": mean_of(res, "stability_ari")}


def source_dominance(labels, sources) -> dict:
    """How strongly clusters are driven by the publisher: weighted mean share of the largest source inside each cluster."""
    sources = np.asarray(sources)
    overall = pd.Series(sources).value_counts(normalize=True)
    tot, acc = len(labels), 0.0
    for c in np.unique(labels):
        share = pd.Series(sources[labels == c]).value_counts(normalize=True).iloc[0]
        acc += share * (labels == c).sum()
    return {"weighted_mean_largest_source_share_in_cluster": round(float(acc / tot), 4),
            "largest_source_share_overall": round(float(overall.iloc[0]), 4),
            "note": "if the first value is far above the second, clusters follow the publisher rather than the topic"}


def write_inspection(path: Path, df: pd.DataFrame, X, k: int, n_titles: int, seed: int) -> dict:
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(X)
    labels = km.labels_
    rng = np.random.RandomState(seed)
    lines = [f"Manual inspection sample: KMeans k={k} on the selected embeddings (seeded, {n_titles} random titles per cluster)\n"]
    for c in np.argsort(-np.bincount(labels, minlength=k)):
        idx = np.where(labels == c)[0]
        mix = pd.Series(df["source"].to_numpy()[idx]).value_counts(normalize=True).head(3)
        mix_txt = ", ".join(f"{s} {100 * v:.0f}%" for s, v in mix.items())
        lines.append(f"\n=== cluster {c} | {len(idx)} articles ({100 * len(idx) / len(df):.1f}%) | sources: {mix_txt} ===")
        for i in rng.choice(idx, size=min(n_titles, len(idx)), replace=False):
            lines.append(f"  [{df['source'].iat[i]}] {df['title'].iat[i][:110]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source_dominance(labels, df["source"].to_numpy())


# ---------------------------------------------------------------- pipeline
def run(cfg: dict) -> dict:
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seed, paths, fcfg = cfg["seed"], cfg["paths"], cfg["features"]
    set_seeds(seed)

    csv_path = resolve(paths["input_csv"])
    backup = resolve(paths["backup_before_features"])
    if not backup.exists():
        shutil.copy(csv_path, backup)
        logger.info("kept an untouched copy: %s", rel(backup))
    df = pd.read_csv(backup, dtype=str, keep_default_na=False)
    for col in ("article_id", "title", "source", "summary"):
        assert col in df.columns, f"missing column: {col}"
    assert df["article_id"].is_unique, "article_id must be unique"
    assert (df["summary"].str.strip() != "").all(), "every article must have a summary"
    n = len(df)
    logger.info("records: %d", n)

    texts = build_texts(df)
    fdir = resolve(paths["features_dir"])
    exp_dir = fdir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature_row": np.arange(n), "article_id": df["article_id"]}).to_csv(fdir / "article_ids.csv", index=False)

    meta_path = exp_dir / "cache_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    ecfg, ks = fcfg["experiment"], fcfg["experiment"]["k_values"]

    # 1. statistical baseline
    t0 = time.time()
    Z_tfidf, tfidf_info = tfidf_baseline(texts["title_summary"], fcfg["tfidf"], seed)
    np.save(exp_dir / "tfidf_svd.npy", Z_tfidf)
    res_tfidf = summarize(evaluate(Z_tfidf, ks, ecfg, seed))
    logger.info("TF-IDF baseline | mean silhouette %.4f | %.0fs", res_tfidf["mean_silhouette"], time.time() - t0)

    # 2. semantic embeddings for every variant
    emb, res_var = {}, {}
    for v in fcfg["variants"]:
        emb[v] = get_embeddings(v, texts[v], fcfg, exp_dir, meta)
        assert emb[v].shape[0] == n and np.isfinite(emb[v]).all(), f"bad embeddings for {v}"
        res_var[v] = summarize(evaluate(emb[v], ks, ecfg, seed))
        logger.info("variant %-14s | mean silhouette %.4f | DB %.3f | ARI %.3f", v, res_var[v]["mean_silhouette"],
                    res_var[v]["mean_davies_bouldin"], res_var[v]["mean_stability_ari"])
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 3. choose the representation
    cands = [v for v in fcfg["final_candidates"] if v in res_var]
    best = max(cands, key=lambda v: res_var[v]["mean_silhouette"])
    rule = "highest mean silhouette over the tested k among the candidate variants"
    pref = fcfg.get("preferred_variant")
    if pref in res_var and best != pref:
        gap = res_var[best]["mean_silhouette"] - res_var[pref]["mean_silhouette"]
        if gap < fcfg.get("switch_margin", 0.0):
            rule += (f"; '{pref}' was kept because it matches the classifier input (title + summary) and '{best}' "
                     f"was ahead by only {gap:.4f} (below the margin {fcfg['switch_margin']})")
            best = pref
        else:
            rule += f"; '{best}' beat the preferred '{pref}' by {gap:.4f} (margin {fcfg.get('switch_margin', 0.0)})"
    X = emb[best]
    np.save(fdir / "embeddings_final.npy", X)
    logger.info("selected representation: %s %s", best, X.shape)

    # 4. dimensionality reduction (clusters are found in the reduced space, quality is measured in the full embedding space)
    rcfg = fcfg["reduction"]
    reduction = {"raw": {"dimensions": int(X.shape[1]), **{k_: v for k_, v in res_var[best].items() if k_ == "mean_silhouette"}}}
    pca = PCA(n_components=rcfg["pca_components"], random_state=seed)
    X_pca = pca.fit_transform(X).astype(np.float32)
    np.save(fdir / f"embeddings_final_pca{rcfg['pca_components']}.npy", X_pca)
    res_pca = summarize(evaluate(X_pca, ks, ecfg, seed, X_eval=X))
    reduction["pca"] = {"dimensions": int(X_pca.shape[1]), "explained_variance": round(float(pca.explained_variance_ratio_.sum()), 4), **res_pca}
    ucfg = rcfg["umap"]
    X_umap = None
    if ucfg["enabled"]:
        try:
            import umap
            t0 = time.time()
            X_umap = umap.UMAP(n_components=ucfg["n_components"], n_neighbors=ucfg["n_neighbors"], min_dist=ucfg["min_dist"],
                               metric=ucfg["metric"], random_state=seed).fit_transform(X).astype(np.float32)
            np.save(fdir / f"embeddings_final_umap{ucfg['n_components']}.npy", X_umap)
            res_umap = summarize(evaluate(X_umap, ks, ecfg, seed, X_eval=X))
            reduction["umap"] = {"dimensions": int(X_umap.shape[1]), "parameters": ucfg, **res_umap}
            logger.info("UMAP done in %.0fs", time.time() - t0)
        except ImportError:
            reduction["umap"] = {"skipped": "umap-learn is not installed"}
            logger.warning("umap-learn not installed: UMAP skipped")
    logger.info("reduction | raw silhouette %.4f | pca %.4f | umap %s", res_var[best]["mean_silhouette"], res_pca["mean_silhouette"],
                reduction.get("umap", {}).get("mean_silhouette"))

    # 5. manual-inspection sample and publisher-bias check
    insp = write_inspection(fdir / f"inspection_{best}.txt", df, X, fcfg["inspection"]["k"], fcfg["inspection"]["titles_per_cluster"], seed)

    # 6. updated processed_data.csv (references to the stored features)
    out = df.copy()
    out["text_for_embedding"] = texts[best]
    out["feature_row"] = np.arange(n)
    out["feature_file"] = rel(fdir / "embeddings_final.npy")
    out["feature_dim"] = int(X.shape[1])
    tmp = csv_path.with_suffix(".tmp")
    out.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)

    # 7. summary.json (merged into the existing summarization record)
    norms = np.linalg.norm(X, axis=1)
    scores = ", ".join(f"{v}: {res_var[v]['mean_silhouette']}" for v in cands)
    justification = (
        f"Selected '{best}'. Mean silhouette over k={ks}: {scores}; TF-IDF+SVD baseline: {res_tfidf['mean_silhouette']}. Rule: {rule}. "
        "Sentence embeddings are the main representation because the PRD asks for representations that capture meaning rather than "
        "word occurrence. Silhouette values from different vector spaces are only indicative, so the choice should also be checked against "
        "cluster stability (ARI between two seeds) and the manual inspection sample (inspection file).")
    fe = {
        "started_at": started, "seconds": round(time.time() - t_start, 1), "records": n,
        "inputs": {"fields": ["title", "summary"], "source_file": rel(backup)},
        "text_normalisation": "Unicode NFC, whitespace collapsed; no stop-word removal or stemming for embeddings (the transformer needs full sentences); "
                              "TF-IDF baseline lowercases and removes English stop words",
        "combined_text_rule": "title (trailing punctuation removed) + '. ' + summary",
        "tfidf_baseline": {"config": fcfg["tfidf"], **tfidf_info, **res_tfidf},
        "embedding_model": {"name": fcfg["embedding_model"], "max_seq_length": fcfg["max_seq_length"],
                            "normalised": fcfg["normalize_embeddings"], "dimensions": int(X.shape[1])},
        "variant_comparison": res_var,
        "selected_variant": best,
        "selection_rule": rule,
        "justification": justification,
        "dimensionality_reduction": reduction,
        "publisher_bias_check": insp,
        "stored_features": {"final_embeddings": rel(fdir / "embeddings_final.npy"), "shape": list(X.shape),
                            "norm_min": round(float(norms.min()), 4), "norm_max": round(float(norms.max()), 4),
                            "reduced_pca": rel(fdir / f"embeddings_final_pca{rcfg['pca_components']}.npy"),
                            "reduced_umap": rel(fdir / f"embeddings_final_umap{ucfg['n_components']}.npy") if X_umap is not None else None,
                            "row_to_article": rel(fdir / "article_ids.csv"), "experiment_files": rel(exp_dir)},
        "processed_data_columns_added": ["text_for_embedding", "feature_row", "feature_file", "feature_dim"],
        "reproducibility": {"seed": seed, "python": platform.python_version(),
                            "numpy": np.__version__, "pandas": pd.__version__},
        "caveats": ["silhouette values are computed on a random sample and are not comparable across different vector spaces",
                    "KMeans with the tested k is used only to compare representations; the final clustering is done in the next stage"],
    }
    sj = resolve(paths["summary_json"])
    stats = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    stats["feature_engineering"] = fe
    sj.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("done in %.0fs | summary: %s", time.time() - t_start, rel(sj))
    return fe