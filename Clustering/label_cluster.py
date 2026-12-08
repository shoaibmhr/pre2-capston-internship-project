"""Cluster labeling (PRD Step 7).

For every cluster: sample representative articles (most central + random, titles and summaries), ask an open-source LLM
through an OpenAI-compatible API for the common topic, check the label (second independent sample, generic/duplicate/mixed
checks), support manual review (label_overrides.json) and store the approved labels.

Environment variables (never store keys in files):  LLM_API_KEY  [LLM_BASE_URL]  [LLM_MODEL]
Usage:  python Clustering/label_cluster.py [--dry-run]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("labeling")

DEFAULTS = {
    "cluster_column": "cluster_id",
    "confidence_column": "assignment_confidence",
    "unassigned_id": "-1",
    "paths": {
        "input_csv": "Cluster_Data/cluster_data.csv",
        "backup_csv": "Cluster_Data/cluster_data_before_labeling.csv",
        "labels_json": "Cluster_Data/labels.json",
        "review_txt": "Cluster_Data/labels_review.txt",
        "overrides_json": "Cluster_Data/label_overrides.json",
        "llm_cache": "Cluster_Data/labeling_llm_responses.jsonl",
        "summary_json": "Cluster_Data/summary.json",
        "log_file": "logs/labeling.log",
    },
    "sampling": {"central_primary": 10, "random_primary": 10, "central_stability": 5, "random_stability": 15,
                 "summary_chars": 350, "seed": 42},
    "llm": {"default_base_url": "https://api.groq.com/openai/v1", "default_model": "openai/gpt-oss-120b",
            "temperature": 0.2, "max_tokens": 2500, "reasoning_effort": "medium", "timeout_seconds": 90,
            "max_attempts": 5, "backoff_seconds": 3, "min_seconds_between_calls": 2.5},
    "label_rules": {"max_words": 6, "stability_min_jaccard": 0.34, "similar_label_jaccard": 0.67},
}

SYSTEM_PROMPT = (
    "You are an expert news editor who names topic categories. You receive a sample of news articles that a clustering "
    "algorithm grouped together (titles and short summaries). Identify the common subject shared by the MAJORITY of the "
    "articles and name it.\n"
    "Rules for the label: 2 to 4 words, Title Case, human-readable and specific (for example 'Cricket Tournaments' or "
    "'Pakistan Economy'). Never use words such as News, General, Miscellaneous, Various, Other, Mixed, Updates or Stories as "
    "the whole label. Do not name a publisher. Base the label only on the articles shown. If the articles clearly do not share "
    "one subject, still give your best label and set coherent to false.\n"
    'Reply with a single JSON object and nothing else: {"label": string, "description": string (one sentence saying what the '
    'cluster is about), "coherent": boolean, "subtopics": [up to 3 short strings]}')

GENERIC = {"news", "general", "miscellaneous", "misc", "various", "other", "others", "mixed", "updates", "update", "stories",
           "story", "articles", "article", "headlines", "topics", "topic", "reports", "report", "daily", "latest", "top"}
STOP = {"and", "of", "the", "in", "for", "to", "a", "an", "on", "with", "amp"}


# ---------------------------------------------------------------- helpers
def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(rel: str) -> Path:
    return PROJECT_ROOT / rel


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def tokens(label: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", label.lower()) if t not in STOP}


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0


def is_generic(label: str) -> bool:
    t = tokens(label)
    return not t or t <= GENERIC


def clean_label(label: str) -> str:
    return re.sub(r"\s+", " ", str(label)).strip().strip("\"'`.*:;").strip()


def extract_json(text: str):
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- sampling
def pick_sample(g: pd.DataFrame, conf: pd.Series, n_central: int, n_random: int, seed: int, exclude=frozenset()):
    """Most central articles (highest assignment confidence) plus a seeded random sample of the rest."""
    g = g.assign(_conf=conf.loc[g.index]).sort_values(["_conf", "article_id"], ascending=[False, True], kind="mergesort")
    central = g[~g["article_id"].isin(exclude)].head(n_central)
    rest = g[~g["article_id"].isin(set(central["article_id"]) | set(exclude))]
    rand = rest.sample(n=min(n_random, len(rest)), random_state=seed) if len(rest) else rest
    return central, rand


def build_user_prompt(sample: pd.DataFrame, chars: int) -> str:
    lines = [f"Articles in this cluster ({len(sample)} sampled):"]
    for i, (_, r) in enumerate(sample.iterrows(), 1):
        summ = re.sub(r"\s+", " ", r["summary"]).strip()
        lines.append(f"[{i}] Title: {r['title'].strip()}\n    Summary: {summ[:chars]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- LLM client
class LLM:
    def __init__(self, cfg: dict, cache_path: Path):
        llm = cfg["llm"]
        self.cfg = llm
        self.base_url = os.environ.get("LLM_BASE_URL", llm["default_base_url"]).rstrip("/")
        self.model = os.environ.get("LLM_MODEL", llm["default_model"])
        self.key = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
        self.cache_path = cache_path
        self.cache = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec
        self.stats = Counter()
        self._last = 0.0
        self.session = requests.Session()

    @property
    def provider(self) -> str:
        return urlparse(self.base_url).netloc

    def _key(self, messages) -> str:
        blob = json.dumps({"m": self.model, "t": self.cfg["temperature"], "e": self.cfg.get("reasoning_effort"),
                           "msgs": messages}, sort_keys=True)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def chat(self, messages, meta: dict) -> str:
        key = self._key(messages)
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[key]["content"]
        if not self.key:
            raise SystemExit("LLM_API_KEY is not set (set it in this PowerShell window, never in a file).")
        body = {"model": self.model, "messages": messages, "temperature": self.cfg["temperature"],
                "max_tokens": self.cfg["max_tokens"]}
        if self.cfg.get("reasoning_effort"):
            body["reasoning_effort"] = self.cfg["reasoning_effort"]
        last_err = ""
        for attempt in range(self.cfg["max_attempts"]):
            gap = self.cfg["min_seconds_between_calls"] - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()
            try:
                r = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.cfg["timeout_seconds"],
                                      headers={"Authorization": f"Bearer {self.key}"})
            except requests.RequestException as exc:
                last_err = type(exc).__name__
                self.stats["network_errors"] += 1
                time.sleep(self.cfg["backoff_seconds"] * 2 ** attempt)
                continue
            self.stats["http_calls"] += 1
            if r.status_code == 200:
                j = r.json()
                ch = j["choices"][0]
                content = (ch["message"].get("content") or "").strip()
                usage = j.get("usage", {})
                self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
                self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
                if not content and ch.get("finish_reason") == "length":
                    body["max_tokens"] = min(body["max_tokens"] * 2, 8000)
                    self.stats["length_retries"] += 1
                    last_err = "empty answer (token limit)"
                    continue
                rec = {"key": key, "content": content, "usage": usage, **meta}
                self.cache[key] = rec
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return content
            last_err = f"HTTP {r.status_code}"
            if r.status_code == 429:
                self.stats["rate_limited_429"] += 1
                wait = r.headers.get("retry-after", "")
                time.sleep(min(float(wait), 90) if wait.replace(".", "", 1).isdigit() else self.cfg["backoff_seconds"] * 2 ** attempt)
            elif r.status_code == 400 and "reasoning_effort" in body and "reasoning" in r.text.lower():
                body.pop("reasoning_effort")
                self.stats["dropped_reasoning_effort"] += 1
            elif r.status_code >= 500:
                time.sleep(self.cfg["backoff_seconds"] * 2 ** attempt)
            else:
                raise RuntimeError(f"LLM request failed: HTTP {r.status_code} {r.text[:200]}")
        raise RuntimeError(f"LLM request failed after {self.cfg['max_attempts']} attempts ({last_err})")


def ask_label(llm: LLM, user_prompt: str, rules: dict, meta: dict) -> dict:
    """One labeling request; invalid answers are sent back once or twice with a short correction."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    problem = ""
    for _ in range(3):
        content = llm.chat(messages, meta)
        data = extract_json(content)
        label = clean_label(data.get("label", "")) if isinstance(data, dict) else ""
        n_words = len(re.findall(r"[\w'&-]+", label))
        if label and 1 <= n_words <= rules["max_words"]:
            sub = data.get("subtopics", [])
            return {"label": label, "description": str(data.get("description", "")).strip(),
                    "coherent": bool(data.get("coherent", True)),
                    "subtopics": [str(s) for s in sub][:3] if isinstance(sub, list) else []}
        llm.stats["invalid_answers"] += 1
        problem = "it was not valid JSON with a short label" if not label else f"the label had {n_words} words"
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"Your reply was rejected because {problem}. Reply again with only the JSON object; "
                                                 f"the label must have 2 to 4 words."}]
    raise RuntimeError(f"no valid label after retries ({problem})")


# ---------------------------------------------------------------- pipeline
def run(cfg: dict, dry_run: bool = False) -> dict:
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    P, S, R = cfg["paths"], cfg["sampling"], cfg["label_rules"]
    col, ccol, unassigned = cfg["cluster_column"], cfg["confidence_column"], cfg["unassigned_id"]

    csv_path, backup = resolve(P["input_csv"]), resolve(P["backup_csv"])
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for c in ("article_id", "title", "summary", col, "source"):
        assert c in df.columns, f"missing column: {c}"
    assert df["article_id"].is_unique, "article_id must be unique"
    if not backup.exists() and "cluster_label" not in df.columns:
        shutil.copy(csv_path, backup)
        logger.info("kept an untouched copy: %s", rel(backup))
    df = df.drop(columns=[c for c in ("cluster_label", "label_usable") if c in df.columns])
    n = len(df)
    conf = pd.to_numeric(df[ccol], errors="coerce").fillna(0.0) if ccol in df.columns else pd.Series(0.0, index=df.index)
    clusters = sorted({c for c in df[col].unique() if c != unassigned}, key=int)
    sizes = df[col].value_counts()
    logger.info("records: %d | clusters to label: %d | unassigned: %d", n, len(clusters), int(sizes.get(unassigned, 0)))

    llm = LLM(cfg, resolve(P["llm_cache"]))
    results, primary_ids = {}, {}
    for c in clusters:
        g = df[df[col] == c]
        seed = S["seed"] + int(c)
        cen, rnd = pick_sample(g, conf, S["central_primary"], S["random_primary"], seed)
        sample_p = pd.concat([cen, rnd])
        cen2, rnd2 = pick_sample(g, conf, S["central_stability"], S["random_stability"], seed + 1000, exclude=set(rnd["article_id"]))
        sample_s = pd.concat([cen2, rnd2])
        results[c] = {"sample_primary": sample_p, "sample_stability": sample_s, "central": cen, "random": rnd}
        primary_ids[c] = list(cen["article_id"].head(5))
    if dry_run:
        c0 = clusters[0]
        print(f"--- DRY RUN: prompt for cluster {c0} (no API call) ---\n{SYSTEM_PROMPT}\n")
        print(build_user_prompt(results[c0]["sample_primary"], S["summary_chars"]))
        return {}

    for k, c in enumerate(clusters, 1):
        r = results[c]
        up = build_user_prompt(r["sample_primary"], S["summary_chars"])
        us = build_user_prompt(r["sample_stability"], S["summary_chars"])
        r["primary"] = ask_label(llm, up, R, {"cluster": c, "kind": "primary"})
        r["stability"] = ask_label(llm, us, R, {"cluster": c, "kind": "stability"})
        logger.info("cluster %-3s (%d/%d) | %-32s | check: %s", c, k, len(clusters), r["primary"]["label"], r["stability"]["label"])

    # manual review decisions
    ov_path = resolve(P["overrides_json"])
    overrides = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
    ov_labels = {str(k): v for k, v in overrides.get("labels", {}).items()}
    ov_unusable = {str(x) for x in overrides.get("unusable", [])}
    ov_notes = {str(k): v for k, v in overrides.get("notes", {}).items()}

    final = {}
    for c in clusters:
        r = results[c]
        flags = []
        label, source = r["primary"]["label"], "llm"
        if c in ov_labels:
            label, source = clean_label(ov_labels[c]), "manual_override"
        if is_generic(label):
            flags.append("generic_label")
        if not r["primary"]["coherent"] or not r["stability"]["coherent"]:
            flags.append("mixed_topics")
        sim = round(jaccard(r["primary"]["label"], r["stability"]["label"]), 2)
        if sim < R["stability_min_jaccard"]:
            flags.append("unstable_label")
        final[c] = {"label": label, "label_source": source, "stability_label": r["stability"]["label"],
                    "stability_similarity": sim, "flags": flags}
    for c in clusters:                                   # duplicate / near-duplicate labels
        for d in clusters:
            if c < d and (final[c]["label"].lower() == final[d]["label"].lower()
                          or jaccard(final[c]["label"], final[d]["label"]) >= R["similar_label_jaccard"]):
                for a, b in ((c, d), (d, c)):
                    final[a]["flags"].append(f"similar_to_cluster_{b}")
    for c in clusters:
        f = final[c]
        if c in ov_unusable:
            f["status"] = "unusable"
        elif c in ov_labels or c in ov_notes:
            f["status"] = "reviewed"
        else:
            f["status"] = "needs_review" if f["flags"] else "approved"

    # outputs
    label_of = {c: final[c]["label"] for c in clusters}
    out = df.copy()
    out["cluster_label"] = out[col].map(lambda x: "Unassigned" if x == unassigned else label_of[x])
    out["label_usable"] = out[col].map(lambda x: "false" if (x == unassigned or final[x]["status"] == "unusable") else "true")
    assert len(out) == n and out["cluster_label"].notna().all()
    tmp = csv_path.with_suffix(".tmp")
    out.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)

    src_mix = {c: df[df[col] == c]["source"].value_counts(normalize=True).head(3) for c in clusters}
    records = {}
    for c in clusters:
        r, f = results[c], final[c]
        records[c] = {"cluster_id": int(c), "size": int(sizes[c]), "share_pct": round(100 * sizes[c] / n, 2), **f,
                      "description": r["primary"]["description"], "subtopics": r["primary"]["subtopics"],
                      "stability_description": r["stability"]["description"],
                      "top_sources": {s: round(float(v), 3) for s, v in src_mix[c].items()},
                      "representative_article_ids": primary_ids[c],
                      "sampled_article_ids": {"primary": list(r["sample_primary"]["article_id"]),
                                              "stability": list(r["sample_stability"]["article_id"])}}
    resolve(P["labels_json"]).write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"CLUSTER LABEL REVIEW | {len(clusters)} clusters | model {llm.model} | {started}",
             "Review each label. To change a label or reject a cluster edit Cluster_Data/label_overrides.json, e.g.",
             '  {"labels": {"9": "Health and Society"}, "unusable": [18], "notes": {"18": "mixed topics"}}',
             "then run the script again (answers are cached, so no new API calls are needed).\n",
             f"{'id':>3} {'size':>6} {'status':<13} {'label':<34} flags"]
    for c in clusters:
        lines.append(f"{c:>3} {sizes[c]:>6} {final[c]['status']:<13} {final[c]['label'][:33]:<34} {', '.join(final[c]['flags'])}")
    for c in clusters:
        r, f = results[c], final[c]
        mix = ", ".join(f"{s} {100 * v:.0f}%" for s, v in src_mix[c].items())
        lines += ["", f"==== cluster {c} | {sizes[c]} articles ({100 * sizes[c] / n:.1f}%) | sources: {mix} ====",
                  f"label      : {f['label']}  [{f['label_source']}]   second check: {f['stability_label']} (similarity {f['stability_similarity']})",
                  f"description: {r['primary']['description']}", f"subtopics  : {', '.join(r['primary']['subtopics'])}",
                  f"status     : {f['status']}   flags: {', '.join(f['flags']) or '-'}"]
        if c in ov_notes:
            lines.append(f"note       : {ov_notes[c]}")
        lines.append("most central titles:")
        lines += [f"   - [{x.source}] {x.title[:105]}" for x in r["central"].head(6).itertuples()]
        lines.append("random titles:")
        lines += [f"   - [{x.source}] {x.title[:105]}" for x in r["random"].head(6).itertuples()]
    resolve(P["review_txt"]).write_text("\n".join(lines) + "\n", encoding="utf-8")

    usable_articles = int((out["label_usable"] == "true").sum())
    st = llm.stats
    sp = resolve(P["summary_json"])
    stats = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    live = dict(st) if st.get("http_calls") else stats.get("labeling", {}).get("api_statistics_live_run", {})
    stored = list(llm.cache.values())
    tot = {"llm_responses_stored": len(stored),
           "prompt_tokens": sum(x.get("usage", {}).get("prompt_tokens", 0) for x in stored),
           "completion_tokens": sum(x.get("usage", {}).get("completion_tokens", 0) for x in stored)}
    lab = {
        "started_at": started, "seconds": round(time.time() - t0, 1), "cluster_column": col,
        "clusters_labelled": len(clusters), "unassigned_articles": int(sizes.get(unassigned, 0)),
        "articles_with_usable_label": usable_articles, "articles_not_usable": n - usable_articles,
        "status_counts": dict(Counter(final[c]["status"] for c in clusters)),
        "methodology": ("For every cluster a primary sample (10 most central + 10 random articles, titles and summaries) was sent to an "
                        "open-source LLM through an OpenAI-compatible API, asking for the common subject of the majority of the articles "
                        "as a 2-4 word label. A second, independent sample (5 central + 15 random, different from the random articles of "
                        "the first) produced a check label; low similarity, generic words, mixed-topic answers and duplicate labels are "
                        "flagged for manual review. Reviewed decisions are stored in label_overrides.json and applied on every run. "
                        "Unassigned articles (cluster -1) get the label 'Unassigned' and are not used as training targets."),
        "provider": {"api_host": llm.provider, "model": llm.model, "api_key": "read from environment variable LLM_API_KEY"},
        "parameters": {"temperature": cfg["llm"]["temperature"], "reasoning_effort": cfg["llm"].get("reasoning_effort"),
                       "max_tokens": cfg["llm"]["max_tokens"], "sampling": S, "label_rules": R},
        "prompt": {"system": SYSTEM_PROMPT, "user_template": "Articles in this cluster (N sampled): [i] Title / Summary ..."},
        "api_statistics_live_run": live, "api_statistics_stored_responses": tot, "api_statistics_this_run": dict(st),
        "clusters": records,
        "files": {"labels": P["labels_json"], "review": P["review_txt"], "llm_responses": P["llm_cache"],
                  "untouched_input": P["backup_csv"], "overrides": P["overrides_json"]},
        "caveat": "Labels are LLM suggestions; they must be reviewed before they are used as ground-truth targets.",
    }
    stats["labeling"] = lab
    sp.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("done in %.0fs | status: %s | API stats: %s", time.time() - t0, lab["status_counts"], dict(st))
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None, help="Clustering/config.json (optional 'labeling' section)")
    ap.add_argument("--dry-run", action="store_true", help="show the prompt of the first cluster, no API call")
    args = ap.parse_args()
    user_cfg = {}
    cfg_path = args.config or Path(__file__).resolve().parent / "config.json"
    if cfg_path.exists():
        user_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("labeling", {})
    cfg = deep_merge(DEFAULTS, user_cfg)
    log_path = resolve(cfg["paths"]["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()], force=True)
    lab = run(cfg, dry_run=args.dry_run)
    if lab:
        need = [c for c, v in lab["clusters"].items() if v["status"] == "needs_review"]
        print(f"\nlabels saved. clusters that need your review: {need or 'none'}")
        print("read Cluster_Data/labels_review.txt, then (optional) edit Cluster_Data/label_overrides.json and run again.")


if __name__ == "__main__":
    main()