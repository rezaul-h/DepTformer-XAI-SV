# src/depressor/training/optim.py
from __future__ import annotations
from typing import Literal, Tuple, Optional
import math
import torch
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import LambdaLR

OptName = Literal["Adam", "AdamW"]
SchedName = Literal["linear", "cosine"]

def build_optimizer(model, name: OptName, lr: float, weight_decay: float):
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    if name == "Adam":
        return Adam(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    elif name == "AdamW":
        return AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    else:
        raise ValueError(f"Unknown optimizer {name}")

def build_scheduler(optimizer, sched: SchedName, num_warmup_steps: int, num_training_steps: int):
    def lr_lambda(current_step: int):
        if sched == "linear":
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))
        elif sched == "cosine":
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unknown schedule {sched}")
    return LambdaLR(optimizer, lr_lambda)
