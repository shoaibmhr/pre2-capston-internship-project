"""Evaluate the best model on the held-out test set and predict single articles."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import dataset as ds
import eval as ev
import model as mdl

log = logging.getLogger("test")


def run_test(cfg: dict, data_dir: Path, out_dir: Path, split: str = "test") -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(out_dir / "test.log", encoding="utf-8"), logging.StreamHandler()], force=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = mdl.load_checkpoint(out_dir / "best_model.pt", device)
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    data = ds.NewsDataset(data_dir / f"{split}.csv")
    loader = DataLoader(data, batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=ds.make_collate(tok, meta["max_length"]))
    res = ev.run_inference(model, loader, device, use_amp=device.type == "cuda")
    names = [lb for lb, _ in sorted(meta["label_to_id"].items(), key=lambda kv: kv[1])]
    y, p = res["y_true"], res["y_pred"]
    m = ev.compute_metrics(y, p)
    cm = ev.confusion(y, p, len(names))
    tops = ev.top_confusions(cm, names, cfg["test"]["top_confusions"])
    df = data.df.copy()
    df["predicted"] = [names[i] for i in p]
    df["confidence"] = res["probs"].max(1).round(4)
    df["correct"] = y == p
    by_source = df.groupby("source")["correct"].agg(["mean", "count"]).sort_values("count", ascending=False)
    pd.DataFrame(cm, index=names, columns=names).to_csv(out_dir / "confusion_matrix.csv", encoding="utf-8")
    ev.save_confusion_png(cm, names, out_dir / "confusion_matrix.png")
    wrong = df[~df["correct"]].sort_values("confidence", ascending=False)
    wrong[["article_id", "source", "title", "label", "predicted", "confidence"]].head(cfg["test"]["max_misclassified_saved"]).to_csv(
        out_dir / "misclassified.csv", index=False, encoding="utf-8")
    lines = [f"TEST REPORT | split: {split} ({len(df)} articles) | model: {meta['model_name']} | best checkpoint: epoch {meta['epoch']}", "",
             "Overall metrics:"] + [f"  {k:<20}{v:.4f}" for k, v in m.items()] + ["", "Per-class report:", ev.report_text(y, p, names),
             "Most frequent confusions (true -> predicted):"] + [f"  {r['true']} -> {r['predicted']}: {r['count']} ({100 * r['share_of_true_class']:.1f}% of the class)" for r in tops]
    lines += ["", "Accuracy by publisher (checks that the model does not only learn the source):"] + [
        f"  {s:<22}{r['mean']:.3f}  (n={int(r['count'])})" for s, r in by_source.iterrows()]
    lines += ["", f"Mean confidence: correct {df[df.correct].confidence.mean():.3f} | wrong {df[~df.correct].confidence.mean():.3f}",
              f"Most confident mistakes are saved in misclassified.csv for error analysis."]
    (out_dir / "test_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = {"split": split, "n": int(len(df)), "checkpoint_epoch": meta["epoch"], "metrics": m, "top_confusions": tops,
           "accuracy_by_source": {s: {"accuracy": round(float(r["mean"]), 4), "n": int(r["count"])} for s, r in by_source.iterrows()}}
    (out_dir / "test_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("TEST | accuracy %.4f | macro-F1 %.4f | weighted-F1 %.4f", m["accuracy"], m["f1_macro"], m["f1_weighted"])
    return out


def predict(title: str, summary: str, out_dir: Path, top_k: int = 3) -> dict:
    """Predicted category, category id and confidence for one article (title + summary)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = mdl.load_checkpoint(out_dir / "best_model.pt", device)
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    enc = tok(title, summary, truncation=True, max_length=meta["max_length"], return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits.float(), dim=-1)[0].cpu().numpy()
    names = [lb for lb, _ in sorted(meta["label_to_id"].items(), key=lambda kv: kv[1])]
    order = np.argsort(-probs)[:top_k]
    return {"category": names[order[0]], "category_id": int(order[0]), "confidence": round(float(probs[order[0]]), 4),
            "top": [{"category": names[i], "probability": round(float(probs[i]), 4)} for i in order]}
