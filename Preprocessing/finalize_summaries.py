"""Post-processing of the LLM summaries: enforce the 5-sentence limit and complete Preprocessing/summary.json.

Reads Processed_Data/processed_data.csv (first run keeps an untouched copy as processed_data_before_postprocessing.csv),
truncates any summary longer than 5 sentences to its first 5 sentences, and records the statistics in Preprocessing/summary.json.
Safe to re-run: it always starts again from the untouched copy.
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "Processed_Data" / "processed_data.csv"
BACKUP = ROOT / "Processed_Data" / "processed_data_before_postprocessing.csv"
SJ = ROOT / "Preprocessing" / "summary.json"
MAX_SENT = 5
_SENT_SPLIT = re.compile(r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bSt\.)(?<!\bJan\.)(?<!\bFeb\.)(?<!\bAug\.)(?<!\bSept\.)(?<!\bOct\.)(?<!\bNov\.)(?<!\bDec\.)(?<!\bSen\.)(?<!\bGen\.)(?<!\bRep\.)(?<!\bProf\.)(?<!\bInc\.)(?<!\bLtd\.)(?<!\bCo\.)(?<!\bvs\.)(?<!\bNo\.)(?<!\ba\.m\.)(?<!\bp\.m\.)\s+(?=[A-Z0-9\u201c\u2018'\"])")


def split(text):
    return [s for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


if not BACKUP.exists():
    shutil.copy(CSV, BACKUP)
df = pd.read_csv(BACKUP, dtype=str, keep_default_na=False)
n = len(df)
assert df["article_id"].is_unique, "article_id must be unique"

counts = df["summary"].map(lambda s: len(split(s)) if s else 0)
over = counts > MAX_SENT
before_flags = Counter(x for f in df["summary_flags"] for x in f.split(";") if x)
before_flagged = int((df["summary_flags"] != "").sum())
print(f"rows={n} | empty summaries={(df.summary == '').sum()} | summaries over {MAX_SENT} sentences={over.sum()}")

df.loc[over, "summary"] = df.loc[over, "summary"].map(lambda s: " ".join(split(s)[:MAX_SENT]))
df.loc[over, "summary_flags"] = df.loc[over, "summary_flags"].map(
    lambda f: ";".join([x for x in f.split(";") if x and x != "too_many_sentences"] + ["truncated_to_5_sentences"]))

after = df["summary"].map(lambda s: len(split(s)) if s else 0)
assert after.max() <= MAX_SENT, "some summary still has more than 5 sentences"
df.to_csv(CSV, index=False, encoding="utf-8")

flag_counts = Counter(x for f in df["summary_flags"] for x in f.split(";") if x)
flagged = int((df["summary_flags"] != "").sum())
stats = json.loads(SJ.read_text(encoding="utf-8")) if SJ.exists() else {}
stats["before_postprocessing"] = {"articles_with_any_flag": before_flagged,
                                  "pass_rate_pct": round(100 * (n - before_flagged) / n, 2),
                                  "flag_counts": dict(before_flags),
                                  "summaries_over_5_sentences": int(over.sum())}
stats.update({
    "articles_with_any_flag": flagged,
    "pass_rate_pct": round(100 * (n - flagged) / n, 2),
    "flag_counts": dict(flag_counts),
    "avg_sentences": round(float(after.mean()), 2),
    "max_sentences": int(after.max()),
    "articles_without_summary": int((df["summary"] == "").sum()),
    "post_processing": {"rule": "summaries longer than 5 sentences are cut to their first 5 sentences",
                        "truncated_summaries": int(over.sum()),
                        "untouched_copy": "Processed_Data/processed_data_before_postprocessing.csv"},
    "subset_selection": {"clean_records_available": 64848, "selected": n,
                         "method": "cap of 8000 articles for each of The Nation, Express Tribune and Arab News Pakistan, "
                                   "spread evenly over months (seed 42); all articles of the 6 smaller sources kept",
                         "reason": "time limit of the project; full run of 64,848 articles would take 9-12 hours on the available GPUs"},
    "provider": {"type": "self-hosted open-weight model served with vLLM (OpenAI-compatible endpoint) on Kaggle GPU T4 x2",
                 "api_key_used": False,
                 "deviation_from_prd": "PRD asks for API access to an open-source LLM from a provider; the model was served locally instead"},
    "retry_statistics_from_notebook_log": {
        "pass_A_strict_prompt": {"flagged": 507, "replaced": 345},
        "pass_B_round_1_feedback": {"flagged": 863, "replaced": 674},
        "pass_B_round_2_feedback": {"flagged": 191, "replaced": 1},
        "pass_C_unsupported_sentence_removed": 114},
    "pilot_200_articles": {"prompt_v1_pass_rate_pct": 91.0, "prompt_v2_pass_rate_pct": 94.5,
                           "pilot_of_final_run_pass_rate_pct": 93.5, "speed_articles_per_second": 1.83},
})
SJ.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"done | truncated={int(over.sum())} | max sentences now={int(after.max())} | flagged={flagged} ({round(100 * flagged / n, 2)}%)")
print("flags:", dict(flag_counts))
