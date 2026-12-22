"""读取处理后的 CSV，使用 bert-base-chinese tokenizer 编码并提供 DataLoader。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class SentimentDataset(Dataset):
    def __init__(self, csv_path: Path, tokenizer, max_length: int = 128):
        df = pd.read_csv(csv_path, encoding="utf-8")
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def build_dataloader(
    csv_path: Path,
    tokenizer,
    max_length: int = 128,
    batch_size: int = 16,
    shuffle: bool = False,
) -> DataLoader:
    dataset = SentimentDataset(csv_path, tokenizer, max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
