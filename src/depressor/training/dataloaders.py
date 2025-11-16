# src/depressor/training/dataloaders.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Iterable, Tuple
import torch
from torch.utils.data import Dataset, DataLoader

@dataclass
class TextExample:
    text: str
    label_vec: List[float]  # length C

class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[List[float]]):
        assert len(texts) == len(labels)
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return {"text": self.texts[i], "labels": torch.tensor(self.labels[i], dtype=torch.float32)}

class Collator:
    def __init__(self, tokenizer, max_length: int = 256):
        self.tok = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.stack([b["labels"] for b in batch], dim=0)
        enc = self.tok(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

def make_loader(texts: List[str], labels: List[List[float]], tokenizer, batch_size: int, shuffle: bool, max_length: int):
    ds = TextDataset(texts, labels)
    collate = Collator(tokenizer, max_length=max_length)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, pin_memory=True)
