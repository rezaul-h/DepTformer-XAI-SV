# src/depressor/search/random_search.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Callable, Optional
import random
import numpy as np

@dataclass
class TrialResult:
    params: Dict[str, Any]
    metrics: Dict[str, float]

class RandomSearch:
    """
    Lightweight random search orchestrator. You pass in:
    - param_space: dict -> list of possible values
    - budget: number of trials
    - objective: callable(params) -> metrics dict (must contain 'f1_macro' or similar)
    """
    def __init__(self, param_space: Dict[str, List[Any]], budget: int, seed: int = 42):
        self.param_space = param_space
        self.budget = budget
        self.rng = random.Random(seed)
        self.results: List[TrialResult] = []

    def _sample(self) -> Dict[str, Any]:
        return {k: self.rng.choice(v) for k, v in self.param_space.items()}

    def run(self, objective: Callable[[Dict[str, Any]], Dict[str, float]], key: str = "f1_macro") -> TrialResult:
        best: Optional[TrialResult] = None
        for _ in range(self.budget):
            params = self._sample()
            metrics = objective(params)
            tr = TrialResult(params=params, metrics=metrics)
            self.results.append(tr)
            if best is None or metrics.get(key, -1.0) > best.metrics.get(key, -1.0):
                best = tr
        assert best is not None
        return best
