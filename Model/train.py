"""Fine-tune a pre-trained transformer on the labelled news articles (input: title + summary, target: cluster label)."""
from __future__ import annotations

import json
import logging
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

import dataset as ds
import eval as ev
import model as mdl

log = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def setup_logging(path: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()], force=True)


def run(cfg: dict, data_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoint").mkdir(exist_ok=True)
    setup_logging(out_dir / "train.log")
    tc, mc, seed = cfg["train"], cfg["model"], cfg["seed"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["fp16"]) and device.type == "cuda"
    log.info("device: %s | amp: %s | torch %s | model: %s", device, use_amp, torch.__version__, mc["name"])

    label_to_id = ds.load_label_map(data_dir)
    names = [lb for lb, _ in sorted(label_to_id.items(), key=lambda kv: kv[1])]
    tok = mdl.build_tokenizer(mc["name"])
    collate = ds.make_collate(tok, mc["max_length"])
    train_ds, val_ds = ds.NewsDataset(data_dir / "train.csv"), ds.NewsDataset(data_dir / "val.csv")
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, collate_fn=collate, num_workers=tc["num_workers"], generator=g)
    val_loader = DataLoader(val_ds, batch_size=tc["eval_batch_size"], shuffle=False, collate_fn=collate, num_workers=tc["num_workers"])
    log.info("classes: %d | train %d | val %d", len(names), len(train_ds), len(val_ds))

    counts = np.bincount(train_ds.labels, minlength=len(names))
    weights = torch.tensor(len(train_ds) / (len(names) * np.maximum(counts, 1)), dtype=torch.float, device=device) if tc["use_class_weights"] else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    model = mdl.build_model(mc["name"], label_to_id).to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    named = list(model.named_parameters())
    opt = torch.optim.AdamW([
        {"params": [p for n, p in named if not any(x in n for x in no_decay)], "weight_decay": tc["weight_decay"]},
        {"params": [p for n, p in named if any(x in n for x in no_decay)], "weight_decay": 0.0}], lr=tc["learning_rate"])
    total = len(train_loader) * tc["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(tc["warmup_ratio"] * total), total)
    scaler = make_scaler(use_amp)

    history, best, bad, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        run_loss, seen, t_ep = 0.0, 0, time.time()
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = criterion(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["max_grad_norm"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss) * len(labels)
            seen += len(labels)
            if step % 100 == 0 or step == len(train_loader):
                log.info("epoch %d | step %d/%d | train loss %.4f", epoch, step, len(train_loader), run_loss / seen)
        res = ev.run_inference(model, val_loader, device, use_amp, criterion)
        m = ev.compute_metrics(res["y_true"], res["y_pred"])
        rec = {"epoch": epoch, "train_loss": round(run_loss / seen, 4), "val_loss": round(res["loss"], 4),
               "val_accuracy": round(m["accuracy"], 4), "val_f1_macro": round(m["f1_macro"], 4), "seconds": round(time.time() - t_ep, 1)}
        history.append(rec)
        log.info("EPOCH %d | %s", epoch, rec)
        meta = {"epoch": epoch, "model_name": mc["name"], "label_to_id": label_to_id, "max_length": mc["max_length"], "val_metrics": m, "config": cfg}
        mdl.save_checkpoint(out_dir / "checkpoint" / f"ckpkt_{epoch:03d}.pt", model, meta, tc["save_fp16_weights"])
        if m["f1_macro"] > best:
            best, bad = m["f1_macro"], 0
            shutil.copy(out_dir / "checkpoint" / f"ckpkt_{epoch:03d}.pt", out_dir / "best_model.pt")
            log.info("new best model (val macro-F1 %.4f) -> best_model.pt", best)
        else:
            bad += 1
            if bad >= tc["early_stopping_patience"]:
                log.info("early stopping: no improvement for %d epochs", bad)
                break
    summary = {"history": history, "best_val_f1_macro": round(best, 4), "epochs_run": len(history), "seconds": round(time.time() - t0, 1),
               "device": str(device), "config": cfg}
    (out_dir / "train_history.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("training finished in %.0fs | best val macro-F1 %.4f", time.time() - t0, best)
    return summary
