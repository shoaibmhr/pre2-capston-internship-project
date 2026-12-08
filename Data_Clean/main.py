"""Cleaning entry point: raw scraped data -> clean_data.csv, review_records.csv, removed_records.csv, summary.json."""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

import utils

logger = logging.getLogger("cleaning")
OUT_COLS = ["article_id", "title", "source", "origin", "content", "time", "author",
            "description", "scraped_at", "discovery"]
REVIEW_REASONS = {"content_short_borderline", "duplicate_same_source_title"}


def atomic_csv(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = utils.load_config(args.config)
    utils.setup_logging(cfg["paths"]["log_file"])
    started = datetime.now(timezone.utc)
    t0 = time.time()
    v, bp, dd, dcfg = cfg["validation"], cfg["boilerplate"], cfg["dedup"], cfg["date"]

    raw_path = utils.resolve(cfg["paths"]["input_csv"])
    if not raw_path.exists():
        raise SystemExit(f"Input not found: {raw_path}")
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    need = ["article_id", "title", "source", "origin", "content", "time", "author", "description"]
    missing_cols = [c for c in need if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Input is missing columns: {missing_cols}")
    received = len(df)
    logger.info("Records received: %d", received)

    ops: list = []

    def add(name: str, n, note: str = "") -> None:
        entry = {"operation": name, "records_affected": int(n)}
        if note:
            entry["note"] = note
        ops.append(entry)
        logger.info("%-48s %d", name, n)

    blank = lambda s: s.str.strip() == ""
    fields = ["title", "source", "origin", "content", "time", "author", "description"]
    missing_per_field = {f: int(blank(df[f]).sum()) for f in fields}
    any_missing = int(pd.concat([blank(df[f]) for f in fields], axis=1).any(axis=1).sum())
    raw_by_source = df["source"].str.strip().value_counts().to_dict()
    df["_reason"] = ""

    # 1. Text normalisation (encoding, HTML remnants, whitespace)
    c: Counter = Counter()
    suffix_re = utils.build_suffix_re(cfg["titles"]["suffix_publishers"])
    df["title"] = [utils.normalize_title(s, suffix_re, c) for s in df["title"]]
    df["content"] = [utils.normalize_text(s, c) for s in df["content"]]
    df["author"] = [utils.normalize_text(s, c, True) for s in df["author"]]
    df["description"] = [utils.normalize_text(s, c, True) for s in df["description"]]
    df["source"] = df["source"].str.strip()
    df["origin"] = df["origin"].str.strip()
    for k, n in sorted(c.items()):
        add(k, n, "counted per text field occurrence")

    # 2. Required fields
    for f in v["required_fields"]:
        add(f"removed_missing_{f}", utils.mark(df, blank(df[f]), f"missing_{f}"))

    # 3. URL validation
    enc = df["origin"].map(utils.encode_url)
    add("urls_percent_encoded", (enc != df["origin"]).sum(), "spaces/non-ASCII characters in URL encoded")
    df["origin"] = enc
    codes = pd.Series([utils.check_url(o, s, v["source_domains"]) for o, s in zip(df["origin"], df["source"])], index=df.index)
    for code in sorted(set(codes) - {""}):
        add(f"removed_{code}", utils.mark(df, codes == code, code))

    # 4. Date standardisation
    dt = pd.to_datetime(df["time"].str.strip(), errors="coerce")
    add("date_unparseable_set_to_empty", (dt.isna() & ~blank(df["time"])).sum())
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    out_range = (dt < pd.Timestamp(dcfg["window_start"])) | (dt > today)
    add("removed_date_out_of_range", utils.mark(df, out_range, "date_out_of_range"))
    df["time"] = dt.dt.strftime(dcfg["output_format"]).fillna("")

    # 4b. Listing / tag pages (headline lists, not articles)
    add("removed_listing_or_tag_page", utils.mark(df, utils.listing_mask(df, cfg["listing_pages"]), "listing_or_tag_page"),
        "tag/topic URLs and pages made mostly of 'By <author> . <date>' headline lines")

    # 5. Boilerplate / navigation removal
    nav_sigs = bp["nav_signatures"]
    nav = df["content"].map(lambda s: any(s.startswith(x) for x in nav_sigs))
    alive = df["_reason"] == ""
    drop = utils.find_repeated_lines(df[alive], bp)
    patterns = utils.compile_patterns(bp["line_patterns"])
    idx = list(df.index[alive])
    new_content = []
    n_freq = n_pat = changed = n_title = 0
    for text, src, ttl in zip(df.loc[alive, "content"], df.loc[alive, "source"], df.loc[alive, "title"]):
        out, nf, npat = utils.strip_lines(text, drop.get(src, {}), patterns)
        n_freq += nf
        n_pat += npat
        changed += int(out != text)
        out, st = utils.strip_leading_title(out, ttl)
        n_title += st
        new_content.append(out)
    df.loc[idx, "content"] = new_content
    add("boilerplate_lines_removed_by_frequency", n_freq, "short lines repeated across many articles of one source")
    add("boilerplate_lines_removed_by_pattern", n_pat, "ads, share buttons, read-more, copyright lines")
    add("records_with_boilerplate_removed", changed)
    add("leading_title_line_removed", n_title, "first line of content only repeated the headline")
    top_lines = sorted(((cnt, src, ln[:120]) for src, d in drop.items() for ln, cnt in d.items()), reverse=True)[:30]

    # 6. Content and title validation
    clen = df["content"].str.len()
    add("removed_navigation_only_page", utils.mark(
        df, nav & ((df["title"].str.len() < bp["tag_page_title_max_chars"]) | (clen < v["min_content_chars"])),
        "navigation_only_page"), "topic/tag pages whose text is site menu and headline lists")
    add("review_content_short_borderline", utils.mark(
        df, (clen >= v["review_min_content_chars"]) & (clen < v["min_content_chars"]), "content_short_borderline"),
        "kept out of clean data, preserved in review_records.csv")
    add("removed_content_too_short", utils.mark(df, clen < v["review_min_content_chars"], "content_too_short"))
    add("removed_content_too_long", utils.mark(df, clen > v["max_content_chars"], "content_too_long"))
    alive = df["_reason"] == ""
    ratio = pd.Series(1.0, index=df.index)
    ratio.loc[alive] = df.loc[alive, "content"].map(utils.alpha_ratio)
    add("removed_corrupted_low_alpha_ratio", utils.mark(df, ratio < v["min_alpha_ratio"], "corrupted_low_alpha_ratio"))
    add("removed_corrupted_encoding", utils.mark(
        df, df["content"].str.count("\ufffd") > v["max_replacement_chars"], "corrupted_encoding"))
    letters = df["title"].map(utils.letter_count)
    add("removed_invalid_title", utils.mark(
        df, (df["title"].str.len() < v["min_title_chars"]) | (letters < v["min_title_letters"]), "invalid_title"))

    # 7. De-duplication
    alive = df["_reason"] == ""
    norms = df.loc[alive, "content"].map(utils.norm_key)
    df["_hash"] = ""
    df["_lead"] = ""
    df.loc[alive, "_hash"] = norms.map(utils.md5)
    df.loc[alive, "_lead"] = norms.map(lambda s: s[: dd["lead_chars"]] if len(s) >= dd["min_lead_chars"] else "")
    tnorm = df["title"].map(utils.norm_key)
    tmask = tnorm.str.len() >= dd["title_min_chars"]
    df["_tkey"] = ""
    df.loc[tmask, "_tkey"] = df.loc[tmask, "source"] + "|" + tnorm[tmask]
    df["_clen"] = df["content"].str.len()
    n_a = utils.mark(df, utils.duplicate_mask(df, "_hash", ["time", "article_id"], [True, True]), "duplicate_exact_content")
    n_b = utils.mark(df, utils.duplicate_mask(df, "_lead", ["time", "article_id"], [True, True]), "duplicate_lead_text")
    n_c = utils.mark(df, utils.duplicate_mask(df, "_tkey", ["_clen", "time", "article_id"], [False, True, True]),
                     "duplicate_same_source_title")
    add("removed_duplicate_exact_content", n_a)
    add("removed_duplicate_lead_text", n_b, "same opening text, e.g. syndicated or wire copies")
    add("review_duplicate_same_source_title", n_c, "longest copy kept in clean data; others preserved in review_records.csv")

    # 8. Missing-value handling
    ok = df["_reason"] == ""
    fill_author = ok & blank(df["author"])
    df.loc[fill_author, "author"] = cfg["fill"]["author"]
    add("author_filled_unknown", fill_author.sum())
    add("description_left_empty", (ok & blank(df["description"])).sum(), "not synthesised; pipeline uses title + summary")
    add("date_missing_after_cleaning", (ok & (df["time"] == "")).sum())

    # 9. Outputs: clean / review / removed
    in_review = df["_reason"].isin(REVIEW_REASONS)
    clean = df[ok].sort_values(["time", "article_id"], kind="mergesort")
    cols = [c_ for c_ in OUT_COLS if c_ in df.columns]
    clean = clean[cols]
    review = df[in_review][cols + ["_reason"]].rename(columns={"_reason": "reason"})
    removed = df[(~ok) & (~in_review)][["article_id", "source", "origin", "title", "_reason"]].rename(columns={"_reason": "reason"})
    atomic_csv(clean, utils.resolve(cfg["paths"]["output_csv"]))
    atomic_csv(review, utils.resolve(cfg["paths"]["review_csv"]))
    atomic_csv(removed, utils.resolve(cfg["paths"]["removed_csv"]))

    remaining = len(clean)
    reconciled = received == remaining + len(review) + len(removed)
    rem_chars = clean["content"].str.len()
    summary = {
        "run": {"started_at": started.isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1)},
        "records_received": received,
        "valid_records_remaining": remaining,
        "records_in_review": len(review),
        "records_removed": len(removed),
        "row_reconciliation": {"received": received, "clean": remaining, "review": len(review),
                               "removed": len(removed), "balanced": bool(reconciled)},
        "removal_rate": round(len(removed) / received, 4) if received else 0,
        "meets_50k_minimum": remaining >= 50000,
        "removed_by_reason": removed["reason"].value_counts().to_dict(),
        "review_by_reason": review["reason"].value_counts().to_dict(),
        "duplicates_identified": {"exact_content": n_a, "same_opening_text": n_b,
                                  "same_source_title": n_c, "total": n_a + n_b + n_c},
        "records_with_missing_fields_in_raw": {"any_field": any_missing, "per_field": missing_per_field},
        "missing_value_handling": {"author": f"filled with '{cfg['fill']['author']}'",
                                   "description": "left empty",
                                   "required_fields": "records removed if missing"},
        "cleaning_operations_performed": ops,
        "by_source": {s: {"received": int(raw_by_source.get(s, 0)),
                          "remaining": int((clean["source"] == s).sum()),
                          "share_of_clean": round(float((clean["source"] == s).mean()), 4) if remaining else 0}
                      for s in sorted(raw_by_source, key=lambda k: -raw_by_source[k])},
        "removed_by_source_and_reason": {s: g["reason"].value_counts().to_dict() for s, g in removed.groupby("source")},
        "remaining_by_month": clean["time"].str[:7].value_counts().sort_index().to_dict(),
        "content_chars": {"min": int(rem_chars.min()), "median": float(rem_chars.median()),
                          "mean": round(float(rem_chars.mean()), 1), "max": int(rem_chars.max())},
        "top_removed_repeated_lines": [{"source": s, "documents": n, "line": ln} for n, s, ln in top_lines],
        "configuration": {k: cfg[k] for k in ("validation", "boilerplate", "dedup", "date", "fill", "listing_pages")},
    }
    sp = utils.resolve(cfg["paths"]["summary_json"])
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp = sp.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=int)
    os.replace(tmp, sp)

    logger.info("Done. received=%d clean=%d review=%d removed=%d reconciled=%s (%.1fs)",
                received, remaining, len(review), len(removed), reconciled, time.time() - t0)
    if remaining < 50000:
        logger.warning("Fewer than 50,000 valid articles remain. Scrape more before continuing.")


if __name__ == "__main__":
    main()