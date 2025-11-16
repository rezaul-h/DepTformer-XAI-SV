# src/depressor/data/datasets.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from .constants import EMOTION_LABELS, SEVERITY_LABELS
from .preprocess import preprocess_record
from ..utils.io import read_csv


@dataclass
class EmotionDataset:
    rows: List[Dict[str, Any]]
    label_names: List[str] = None

    @classmethod
    def from_csv(cls, path, label_names: Optional[List[str]] = None) -> "EmotionDataset":
        rows = read_csv(path)
        if label_names is None:
            label_names = EMOTION_LABELS
        return cls(rows=rows, label_names=label_names)

    def preprocess(self) -> "EmotionDataset":
        new_rows = []
        for r in self.rows:
            r2 = preprocess_record(r)
            if r2.get("_keep"):
                new_rows.append(r2)
        self.rows = new_rows
        return self

    def to_numpy(self, text_field: str = "text_norm") -> Tuple[List[str], np.ndarray]:
        texts = [r[text_field] for r in self.rows]
        labels = np.zeros((len(self.rows), len(self.label_names)), dtype=np.float32)
        for i, r in enumerate(self.rows):
            for j, name in enumerate(self.label_names):
                v = r.get(name, r.get(f"label_{name}", 0))
                labels[i, j] = float(v)
        return texts, labels


@dataclass
class SeverityDataset:
    rows: List[Dict[str, Any]]
    label_names: List[str] = None

    @classmethod
    def from_csv(cls, path, label_names: Optional[List[str]] = None) -> "SeverityDataset":
        rows = read_csv(path)
        if label_names is None:
            label_names = SEVERITY_LABELS
        return cls(rows=rows, label_names=label_names)

    def preprocess(self) -> "SeverityDataset":
        new_rows = []
        for r in self.rows:
            r2 = preprocess_record(r)
            if r2.get("_keep"):
                new_rows.append(r2)
        self.rows = new_rows
        return self

    def to_numpy(self, text_field: str = "text_norm") -> Tuple[List[str], np.ndarray]:
        texts = [r[text_field] for r in self.rows]
        labels = np.zeros((len(self.rows), len(self.label_names)), dtype=np.float32)
        name_to_idx = {n: i for i, n in enumerate(self.label_names)}
        for i, r in enumerate(self.rows):
            lab = str(r.get("label", r.get("severity", ""))).strip().lower()
            if lab not in name_to_idx:
                raise ValueError(f"Unknown severity label: {lab}")
            labels[i, name_to_idx[lab]] = 1.0
        return texts, labels
