"""Model construction and checkpoint helpers (pre-trained transformer + classification head)."""
from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def build_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(name)


def build_model(name: str, label_to_id: dict):
    """Pre-trained encoder with a new (randomly initialised) classification head."""
    id_to_label = {int(i): lb for lb, i in label_to_id.items()}
    return AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(label_to_id), id2label=id_to_label, label2id=dict(label_to_id))


def save_checkpoint(path, model, meta: dict, fp16: bool = True) -> None:
    """Save weights (optionally in half precision to keep the files small) together with everything needed to reload them."""
    state = {k: (v.half() if fp16 and v.is_floating_point() else v).cpu() for k, v in model.state_dict().items()}
    torch.save({"model_state": state, **meta}, path)


def load_checkpoint(path, device):
    """Rebuild the architecture from the config of the pre-trained model (no weight download) and load the saved weights."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    label_to_id = ckpt["label_to_id"]
    cfg = AutoConfig.from_pretrained(ckpt["model_name"], num_labels=len(label_to_id),
                                     id2label={int(i): lb for lb, i in label_to_id.items()}, label2id=dict(label_to_id))
    model = AutoModelForSequenceClassification.from_config(cfg)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model_state"].items()})
    return model.to(device).eval(), {k: v for k, v in ckpt.items() if k != "model_state"}
