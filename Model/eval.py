"""Evaluation helpers: inference loop (needs torch) and metrics, confusion matrix and error analysis (numpy / scikit-learn only)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def run_inference(model, loader, device, use_amp: bool = False, criterion=None) -> dict:
    import torch
    model.eval()
    ys, probs, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            logits = logits.float()
            if criterion is not None:
                loss_sum += float(criterion(logits, labels)) * len(labels)
            n += len(labels)
            ys.append(labels.cpu().numpy())
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs)
    return {"y_true": np.concatenate(ys), "y_pred": probs.argmax(1), "probs": probs, "loss": loss_sum / max(n, 1)}


def compute_metrics(y_true, y_pred) -> dict:
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    return out


def report_text(y_true, y_pred, names) -> str:
    return classification_report(y_true, y_pred, labels=list(range(len(names))), target_names=names, digits=3, zero_division=0)


def confusion(y_true, y_pred, k: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(k)))


def top_confusions(cm: np.ndarray, names, n: int = 10) -> list[dict]:
    """Most frequent mistakes as (true class, predicted class, count, share of the true class)."""
    rows = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                rows.append({"true": names[i], "predicted": names[j], "count": int(cm[i, j]),
                             "share_of_true_class": round(float(cm[i, j] / max(cm[i].sum(), 1)), 4)})
    return sorted(rows, key=lambda r: -r["count"])[:n]


def save_confusion_png(cm: np.ndarray, names, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    k = len(names)
    fig, ax = plt.subplots(figsize=(0.55 * k + 5, 0.5 * k + 4), dpi=150)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}" if k > 12 else f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "#191919")
    ax.set_xticks(range(k)); ax.set_xticklabels(names, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(k)); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix (cell value = share of the true class)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
