from __future__ import annotations

import os
import random
from typing import Dict, Any, List

from depressor.training.loop import TrainConfig
from depressor.utils.logging import get_logger

log = get_logger(__name__)


GRID = {
    "optimizer": ["Adam", "AdamW"],
    "lr": [1e-5, 2e-5, 3e-5, 5e-5],
    "schedule": ["linear", "cosine"],
    "warmup_ratio": [0.0, 0.1, 0.2],
    "batch_size": [8, 16, 32],
    "max_epochs": [10, 20, 50],
    "early_stop_patience": [2, 3, 5],
    "dropout": [0.1, 0.3, 0.5],
    "weight_decay": [0.0, 0.01, 0.05],
    "grad_clip": [0.0, 1.0],
    "max_len": [128, 256, 384],
}


def sample_configs(base: TrainConfig, budget: int = 12) -> List[TrainConfig]:
    """
    Randomly sample configs from the paper's grid (budget per model & task = 12).
    """
    rng = random.Random(base.seed)
    trials = []
    for _ in range(budget):
        kw = {}
        for k, vals in GRID.items():
            kw[k] = rng.choice(vals)
        cfg = TrainConfig(
            task=base.task,
            model_name=base.model_name,
            output_dir=base.output_dir,
            **kw,
            threshold_grid=base.threshold_grid,
            seed=base.seed,
            device=base.device,
        )
        trials.append(cfg)
    return trials
