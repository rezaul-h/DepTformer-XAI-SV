# src/depressor/data/schema.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class EmotionExample:
    text: str
    labels: Dict[str, int]  # multi-label: each of 0/1 for 8 emotions
    id: Optional[str] = None


@dataclass
class SeverityExample:
    text: str
    label: str            # one of {'minimal','mild','moderate','severe'}
    id: Optional[str] = None


def validate_emotion_labels(label_dict: Dict[str, int], allowed: List[str]) -> None:
    keys = set(label_dict.keys())
    missing = set(allowed) - keys
    extra = keys - set(allowed)
    if missing:
        raise ValueError(f"Missing emotion labels: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected emotion labels: {sorted(extra)}")
    for k, v in label_dict.items():
        if v not in (0, 1, False, True):
            raise ValueError(f"Label {k} must be 0/1, got {v}")


def validate_severity_label(label: str, allowed: List[str]) -> None:
    if label not in allowed:
        raise ValueError(f"Severity label must be one of {allowed}, got {label}")
