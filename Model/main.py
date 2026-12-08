"""Model stage entry point.

  python Model/main.py train                       fine-tune and save checkpoints + best_model.pt
  python Model/main.py test                        evaluate best_model.pt on Train-Test_Data/test.csv
  python Model/main.py all                         train, then test
  python Model/main.py predict --title "..." --summary "..."

Paths come from Model/config.json; --data-dir / --out-dir override them (used on Kaggle).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "test", "all", "predict"])
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--title", default="")
    ap.add_argument("--summary", default="")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    data_dir = a.data_dir or ROOT / cfg["paths"]["data_dir"]
    out_dir = a.out_dir or ROOT / cfg["paths"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.command in ("train", "all"):
        import train
        train.run(cfg, data_dir, out_dir)
    if a.command in ("test", "all"):
        import test
        test.run_test(cfg, data_dir, out_dir)
    if a.command == "predict":
        import test
        print(json.dumps(test.predict(a.title, a.summary, out_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
