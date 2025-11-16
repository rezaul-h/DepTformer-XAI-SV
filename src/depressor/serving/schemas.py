# src/depressor/serving/schemas.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


@dataclass
class PredictRequest:
    texts: List[str]
    target_class: Optional[str] = None  # for multi-label explanations (when calling /explain)


@dataclass
class PredictResponse:
    task: str
    class_names: List[str]
    predictions: List[Dict[str, Any]]


@dataclass
class ExplainRequest:
    text: str
    target_class: Optional[str] = None
    num_features: int = 10
    num_samples: int = 500
