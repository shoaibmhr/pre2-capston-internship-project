"""Dataset and batching: article title and summary are encoded as a sentence pair."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


def load_label_map(data_dir) -> dict:
    return json.loads((Path(data_dir) / "label_map.json").read_text(encoding="utf-8"))["label_to_id"]


class NewsDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        for c in ("title", "summary", "label_id"):
            assert c in df.columns, f"{csv_path}: missing column {c}"
        self.df = df
        self.titles = df["title"].tolist()
        self.summaries = df["summary"].tolist()
        self.labels = df["label_id"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        return self.titles[i], self.summaries[i], self.labels[i]


def make_collate(tokenizer, max_length: int):
    """Dynamic padding per batch; title is the first segment, summary the second (truncated if too long)."""
    def collate(batch):
        titles, summaries, labels = zip(*batch)
        enc = tokenizer(list(titles), list(summaries), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc
    return collate
