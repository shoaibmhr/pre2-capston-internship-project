"""Train / validation / test split (input preparation for the classifier, PRD Step 8).

Reads Cluster_Data/cluster_data.csv (cluster ids + reviewed labels), keeps only usable articles, makes a stratified, seeded
70/15/15 split and writes Train-Test_Data/{train,val,test}.csv, label_map.json and summary.json (funnel, class
distribution, class weights, checksums).  Run:  python Preprocessing/split.py
Settings live in the "split" section of Preprocessing/config.json (missing keys fall back to DEFAULTS below).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("split")

DEFAULTS = {
    "seed": 42,
    "input_csv": "Cluster_Data/cluster_data.csv",
    "out_dir": "Train-Test_Data",
    "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
    "label_column": "cluster_label",
    "usable_column": "label_usable",
    "cluster_column": "cluster_id",
    "unassigned_cluster": "-1",
    "drop_title_patterns": ["removed: article"],
    "min_summary_chars": 20,
    "min_class_size": 300,
}
TRUE = {"true", "1", "yes", "y"}


def load_cfg() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    p = PROJECT_ROOT / "Preprocessing" / "config.json"
    if p.exists():
        user = json.loads(p.read_text(encoding="utf-8-sig")).get("split", {})
        for k, v in user.items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def distribution(df: pd.DataFrame) -> dict:
    vc = df["label"].value_counts()
    return {k: {"count": int(v), "share": round(float(v) / len(df), 4)} for k, v in vc.items()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_cfg()
    r = cfg["ratios"]
    assert abs(sum(r.values()) - 1.0) < 1e-9, "ratios must sum to 1"
    src = PROJECT_ROOT / cfg["input_csv"]
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    for c in ("article_id", "title", "summary", "source", cfg["label_column"], cfg["usable_column"], cfg["cluster_column"]):
        assert c in df.columns, f"missing column: {c}"
    assert df["article_id"].is_unique, "article_id must be unique"

    funnel = [("records in cluster_data.csv", len(df))]
    df = df[df[cfg["cluster_column"]] != cfg["unassigned_cluster"]]
    funnel.append(("after removing unassigned articles (cluster -1)", len(df)))
    unusable = df[~df[cfg["usable_column"]].str.lower().isin(TRUE)]
    excluded_clusters = {lb: int(n) for lb, n in unusable[cfg["label_column"]].value_counts().items()}
    df = df[df[cfg["usable_column"]].str.lower().isin(TRUE)]
    funnel.append(("after removing clusters marked unusable in the label review", len(df)))
    for col in ("title", "summary"):
        df = df.assign(**{col: df[col].str.replace(r"\s+", " ", regex=True).str.strip()})
    bad = df["title"].eq("") | df["summary"].str.len().lt(cfg["min_summary_chars"])
    for pat in cfg["drop_title_patterns"]:
        bad |= df["title"].str.lower().str.contains(pat, regex=False)
    df = df[~bad]
    funnel.append(("after removing empty / too short / placeholder articles", len(df)))
    df = df.assign(label=df[cfg["label_column"]].str.strip())
    sizes = df["label"].value_counts()
    small = sizes[sizes < cfg["min_class_size"]]
    df = df[~df["label"].isin(small.index)]
    funnel.append((f"after removing classes smaller than {cfg['min_class_size']}", len(df)))
    assert df["label"].nunique() >= 2, "need at least two classes"

    labels = sorted(df["label"].unique())
    label_map = {lb: i for i, lb in enumerate(labels)}
    df = df.assign(label_id=df["label"].map(label_map), cluster_id=df[cfg["cluster_column"]])
    cols = ["article_id", "title", "summary", "source", "cluster_id", "label", "label_id"]
    df = df[cols].reset_index(drop=True)

    seed = cfg["seed"]
    train, rest = train_test_split(df, test_size=r["val"] + r["test"], stratify=df["label_id"], random_state=seed)
    val, test = train_test_split(rest, test_size=r["test"] / (r["val"] + r["test"]), stratify=rest["label_id"], random_state=seed)
    ids = [set(x["article_id"]) for x in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "splits overlap"
    assert sum(len(x) for x in (train, val, test)) == len(df)

    out = PROJECT_ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        p = out / f"{name}.csv"
        part.sort_values("article_id").to_csv(p, index=False, encoding="utf-8")
        files[name] = {"rows": len(part), "md5": md5(p)}
    (out / "label_map.json").write_text(json.dumps({"label_to_id": label_map, "id_to_label": {str(v): k for k, v in label_map.items()}},
                                                   indent=2, ensure_ascii=False), encoding="utf-8")

    counts = train["label_id"].value_counts().sort_index()
    weights = {labels[i]: round(float(len(train) / (len(labels) * counts[i])), 4) for i in counts.index}
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg, "input": {"file": cfg["input_csv"], "md5": md5(src)},
        "funnel": [{"step": s, "records": n} for s, n in funnel],
        "excluded": {"unusable_clusters_removed_after_review": excluded_clusters,
                     "small_classes_removed": {k: int(v) for k, v in small.items()},
                     "unassigned_articles_not_used": int(funnel[0][1] - funnel[1][1])},
        "classes": {"count": len(labels), "label_to_id": label_map,
                    "imbalance_ratio_largest_to_smallest": round(float(sizes.max() / sizes.min()), 2) if len(sizes) else None},
        "splits": {k: {**v, "ratio": round(v["rows"] / len(df), 4)} for k, v in files.items()},
        "class_distribution": {"all": distribution(df), "train": distribution(train), "val": distribution(val), "test": distribution(test)},
        "source_distribution": {k: {s: int(n) for s, n in x["source"].value_counts().items()} for k, x in (("train", train), ("val", val), ("test", test))},
        "class_weights_train": {"method": "n_samples / (n_classes * n_class_samples), computed on the training set only", "weights": weights},
        "method": "stratified by label, two-step sklearn train_test_split with fixed seed; article_id is unique and the three files do not overlap (checked)",
        "caveats": ["labels come from clustering of the same text representations that feed the classifier, so test accuracy shows how well the model "
                    "reproduces the cluster definitions; it is not agreement with independent human categories",
                    "near-duplicate articles about the same event can fall in different splits"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("classes: %d | train %d | val %d | test %d | imbalance %.2f", len(labels), len(train), len(val), len(test),
             summary["classes"]["imbalance_ratio_largest_to_smallest"])
    for s, n in funnel:
        log.info("%-62s %7d", s, n)


if __name__ == "__main__":
    sys.exit(main())