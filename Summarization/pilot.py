"""Pilot: run the SAME articles at different batch sizes, measure speed and summary quality."""
import json
import os
import random
import sys
import time
from collections import Counter

import pandas as pd
from utils import ROOT, article_text, check_summary, count_sentences, load_config, setup_logging, summarize_batch

cfg = load_config()
log = setup_logging("summarization_pilot")
key = os.environ.get("MISTRAL_API_KEY")
if not key:
    sys.exit("MISTRAL_API_KEY is not set in this PowerShell window.")

pc = cfg["pilot"]
df = pd.read_csv(ROOT / "Clean_Data" / "clean_data.csv", dtype=str, keep_default_na=False)
TOTAL = len(df)
sample = df.sample(pc["n_articles"], random_state=pc["seed"]).to_dict("records")
outdir = ROOT / "Summarization" / "pilot_results"
outdir.mkdir(parents=True, exist_ok=True)

report, all_rows = {}, {}
for bs in pc["batch_sizes"]:
    print(f"\n=== batch size {bs} ({len(sample)} articles) ===")
    t0, tot, rows = time.time(), Counter(), []
    for i in range(0, len(sample), bs):
        chunk = sample[i:i + bs]
        out, st = summarize_batch(chunk, cfg, key, log)
        tot.update(st)
        for pos, r in enumerate(chunk, 1):
            s = out.get(pos, "")
            issues, det = check_summary(s, article_text(r, cfg["max_content_chars"]), cfg["max_sentences"])
            rows.append({"article_id": r["article_id"], "source": r["source"], "title": r["title"],
                         "lead": r["content"][:500], "summary": s, "n_sentences": count_sentences(s) if s else 0,
                         "issues": issues, "details": det})
        print(f"  {min(i + bs, len(sample))}/{len(sample)}", end="\r")
    el = time.time() - t0
    n = len(rows)
    ic = Counter(x for r in rows for x in r["issues"])
    sents = [r["n_sentences"] for r in rows if r["summary"]]
    report[bs] = {"articles": n, "seconds": round(el), "requests": tot["requests"], "retries": tot["retries"],
                  "http_429": tot["http_429"], "json_errors": tot["json_errors"], "tokens": tot["tokens"],
                  "empty": ic["empty_or_missing"],
                  "pass_rate": round(100 * sum(1 for r in rows if not r["issues"]) / n, 1),
                  "avg_sentences": round(sum(sents) / max(len(sents), 1), 2),
                  "issues": dict(ic),
                  "est_hours_full": round(el / n * TOTAL / 3600, 1),
                  "est_tokens_full_M": round(tot["tokens"] / n * TOTAL / 1e6, 1)}
    all_rows[bs] = rows
    with open(outdir / f"batch{bs}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

(outdir / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n\n================ PILOT RESULT ================")
for bs, r in report.items():
    print(f"\nbatch {bs}: {r['articles']} articles in {r['seconds']}s | requests {r['requests']} | retries {r['retries']} "
          f"(429: {r['http_429']}) | json errors {r['json_errors']} | tokens {r['tokens']}")
    print(f"   empty/missing {r['empty']} | pass rate {r['pass_rate']}% | avg sentences {r['avg_sentences']}")
    print(f"   issues {r['issues']}")
    print(f"   estimate for {TOTAL} articles: ~{r['est_hours_full']} hours, ~{r['est_tokens_full_M']}M tokens")

lo, hi = pc["batch_sizes"][0], pc["batch_sizes"][-1]
ok = report[hi]["pass_rate"] >= report[lo]["pass_rate"] - 3 and report[hi]["empty"] <= report[lo]["empty"] + 1
print(f"\nAUTO HINT: batch {hi} is {'acceptable' if ok else 'WORSE than batch ' + str(lo)} (final decision after reading the samples)")

sample20 = random.Random(1).sample(all_rows[hi], min(20, len(all_rows[hi])))
with open(outdir / "review_sample.txt", "w", encoding="utf-8") as f:
    for k, r in enumerate(sample20, 1):
        f.write(f"#{k} [{r['source']}] {r['title']}\nARTICLE START: {r['lead'][:400]}\n"
                f"SUMMARY ({r['n_sentences']} sentences): {r['summary']}\nISSUES: {r['issues']} {r['details']}\n\n{'-' * 70}\n\n")
print(f"Manual review file: {outdir / 'review_sample.txt'}")
