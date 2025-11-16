from __future__ import annotations

import os
import json
import math
import time
import shutil
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

from depressor.metrics.metrics import (
    multilabel_prf1, multiclass_prf1, macro_f1_from_counters,
)
from depressor.training.thresholds import calibrate_per_class_thresholds
from depressor.utils.torch_helpers import set_seed, move_to_device
from depressor.utils.io import ensure_dir, save_json
from depressor.utils.logging import get_logger


log = get_logger(__name__)


@dataclass
class TrainConfig:
    # Core
    task: str  # "emotion" | "severity"
    model_name: str  # HF id, e.g. "distilbert-base-uncased"
    output_dir: str

    # Data
    max_len: int = 256
    batch_size: int = 16
    num_workers: int = 2

    # Optim
    optimizer: str = "AdamW"           # {"Adam","AdamW"}
    lr: float = 2e-5                   # {1e-5, 2e-5, 3e-5, 5e-5}
    weight_decay: float = 0.01         # {0, 0.01, 0.05}
    dropout: float = 0.3               # {0.1, 0.3, 0.5}
    max_epochs: int = 10               # {10,20,50}
    grad_clip: float = 1.0             # {"no clip", 1.0}
    schedule: str = "linear"           # {"linear","cosine"}
    warmup_ratio: float = 0.1          # {0, 0.1, 0.2}
    early_stop_patience: int = 3       # {2,3,5}

    # Multi-label specifics
    threshold_grid: Tuple[float, float, float] = (0.3, 0.7, 0.05)  # start, end, step

    # Bookkeeping
    seed: int = 13
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class EarlyStopper:
    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = -math.inf if mode == "max" else math.inf
        self.count = 0

    def step(self, value: float) -> bool:
        improved = (value > self.best + self.min_delta) if self.mode == "max" else (value < self.best - self.min_delta)
        if improved:
            self.best = value
            self.count = 0
            return False
        self.count += 1
        return self.count > self.patience


def _build_optimizer(params, name: str, lr: float, wd: float):
    if name.lower() == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    # default: AdamW
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def _build_scheduler(name: str, optimizer, warmup_steps: int, total_steps: int):
    if name == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    return get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


class Trainer:
    """
    Generic trainer for both tasks. `model` must expose:
      - forward(input_ids, attention_mask) -> logits (B, C)
      - loss heads:
          * emotion: BCEWithLogits w/ class weights
          * severity: CrossEntropy w/ class weights
    """
    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        class_weights: Optional[torch.Tensor],
        num_classes: int,
    ):
        self.cfg = config
        self.model = model.to(config.device)
        self.num_classes = num_classes

        # losses
        if self.cfg.task == "emotion":
            assert class_weights is not None, "class_weights required for multi-label"
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights.to(config.device))
        else:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(config.device) if class_weights is not None else None)

        self.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer_name: str,
        fold_dir: str,
    ) -> Dict:
        set_seed(self.cfg.seed)
        ensure_dir(fold_dir)
        total_steps = len(train_loader) * self.cfg.max_epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        optimizer = _build_optimizer(self.model.parameters(), self.cfg.optimizer, self.cfg.lr, self.cfg.weight_decay)
        scheduler = _build_scheduler(self.cfg.schedule, optimizer, warmup_steps, total_steps)
        stopper = EarlyStopper(self.cfg.early_stop_patience, mode="max")

        best_val_macro = -1.0
        best_path = os.path.join(fold_dir, "best.pt")
        hist = []

        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            val_metrics = self._validate(val_loader)

            # early stopping on macro-F1
            macro = val_metrics["macro_f1"]
            hist.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

            save_json(os.path.join(fold_dir, "history.json"), hist)

            # checkpoint if improved
            if macro > best_val_macro:
                best_val_macro = macro
                torch.save({"model": self.model.state_dict(), "config": asdict(self.cfg), "epoch": epoch}, best_path)

            # log
            dt = time.time() - t0
            log.info(
                "[%s] epoch=%d train_loss=%.4f val_macro=%.4f (t=%.1fs)",
                self.cfg.task, epoch, train_loss, macro, dt
            )

            if stopper.step(macro):
                log.info("Early stopping triggered (best macro=%.4f)", best_val_macro)
                break

        # reload best
        self.model.load_state_dict(torch.load(best_path, map_location=self.cfg.device)["model"])

        # threshold calibration for multi-label
        cal = {}
        if self.cfg.task == "emotion":
            start, end, step = self.cfg.threshold_grid
            tau = calibrate_per_class_thresholds(self.model, val_loader, start, end, step, device=self.cfg.device)
            cal = {"per_class_thresholds": {str(i): float(t) for i, t in enumerate(tau.tolist())}}
            save_json(os.path.join(fold_dir, "thresholds.json"), cal)

        # persist model card
        card = {
            "task": self.cfg.task,
            "model_name": tokenizer_name,  # same id
            "config": asdict(self.cfg),
            "val_best_macro_f1": float(best_val_macro),
            **cal,
        }
        save_json(os.path.join(fold_dir, "model_card.json"), card)

        return {"history": hist, "best_macro": best_val_macro, **cal}

    def _train_epoch(self, loader: DataLoader, optimizer, scheduler) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for batch in loader:
            batch = move_to_device(batch, self.cfg.device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                if self.cfg.task == "emotion":
                    loss = self.criterion(logits, batch["labels"].float())
                else:
                    loss = self.criterion(logits, batch["labels"].long())

            self.scaler.scale(loss).backward()

            if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

            self.scaler.step(optimizer)
            self.scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            total += loss.item()
            n += 1

        return total / max(1, n)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        y_true, y_pred, y_prob = [], [], []

        for batch in loader:
            batch = move_to_device(batch, self.cfg.device)
            logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            probs = torch.sigmoid(logits) if self.cfg.task == "emotion" else torch.softmax(logits, dim=-1)

            if self.cfg.task == "emotion":
                y_prob.append(probs.detach().cpu().numpy())
                # temporary 0.5 for val monitoring; real thresholds are calibrated after fit()
                y_pred.append((probs > 0.5).int().cpu().numpy())
                y_true.append(batch["labels"].int().cpu().numpy())
            else:
                preds = torch.argmax(probs, dim=-1)
                y_pred.append(preds.cpu().numpy())
                y_true.append(batch["labels"].cpu().numpy())
                y_prob.append(probs.cpu().numpy())

        y_true = np.concatenate(y_true, axis=0)
        y_pred = np.concatenate(y_pred, axis=0)
        y_prob = np.concatenate(y_prob, axis=0)

        if self.cfg.task == "emotion":
            m = multilabel_prf1(y_true, y_pred)
        else:
            m = multiclass_prf1(y_true, y_pred)

        return m
