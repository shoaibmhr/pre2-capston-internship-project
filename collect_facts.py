"""Collects the facts needed for README and report into one text file (read-only; changes nothing).
Run from project root:  python collect_facts.py   ->  writes facts.txt"""
from pathlib import Path
import re

R = Path(".")
CAP = 7000
files = [
    "requirements.txt",
    "Scraping/config.json", "Data_Clean/config.json", "Preprocessing/config.json", "Clustering/config.json", "Model/config.json",
    "Scraper_Data/summary.json", "Clean_Data/summary.json", "Preprocessing/summary.json", "Cluster_Data/summary.json",
    "Train-Test_Data/summary.json", "Model_Result/train_history.json", "Model_Result/test_report.txt",
    "Experiments/Exp1_distilroberta_4epochs/test_report.txt", "Experiments/Exp2_8epochs/test_report.txt",
    "Experiments/Exp3_roberta_base/train_history.json",
]
out = []
for f in files:
    p = R / f
    out.append(f"\n===== {f} =====")
    if not p.exists():
        out.append("(missing)")
        continue
    t = p.read_text(encoding="utf-8", errors="replace")
    out.append(t[:CAP] + (f"\n...[cut, {len(t)} chars total]" if len(t) > CAP else ""))
out.append("\n===== command-line options per stage =====")
for m in ["Scraping/main.py", "Data_Clean/main.py", "Preprocessing/main.py", "Clustering/main.py", "Clustering/cluster.py",
          "Clustering/label_cluster.py", "Clustering/refine_clusters.py", "Preprocessing/split.py", "Model/main.py"]:
    p = R / m
    if p.exists():
        lines = [l.strip() for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if "add_argument" in l or "os.environ" in l or "getenv" in l]
        out.append(f"-- {m}\n" + "\n".join(lines[:15]))
for d in ["Scraper_Data", "Clean_Data", "Processed_Data", "Cluster_Data", "Train-Test_Data"]:
    for p in sorted((R / d).glob("*.csv")):
        try:
            n = sum(1 for _ in open(p, encoding="utf-8", errors="replace")) - 1
        except Exception:
            n = "?"
        out.append(f"rows {d}/{p.name}: ~{n} lines (multi-line text may inflate)")
(R / "facts.txt").write_text("\n".join(out), encoding="utf-8")
print("written facts.txt:", (R / "facts.txt").stat().st_size, "bytes")