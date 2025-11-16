from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional

import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from depressor.training.loop import TrainConfig, Trainer
from depressor.utils.io import ensure_dir, save_json
from depressor.utils.logging import get_logger

log = get_logger(__name__)


def _build_kfold(task: str, n_splits: int, seed: int):
    if task == "emotion":
        # Multilabel stratification preserves label co-occurrence
        return MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate(
    task: str,
    model_factory,
    dataset,                     # torch Dataset with fields .labels and __getitem__
    tokenizer_name: str,
    class_weights,               # torch tensor or None
    num_classes: int,
    cfg: TrainConfig,
    n_splits: int = 5,
    batch_size: Optional[int] = None,
) -> Dict:
    ensure_dir(cfg.output_dir)
    batch_size = batch_size or cfg.batch_size

    # Prepare indices/targets for stratification
    y = dataset.labels  # np array: (N, C) for emotion; (N,) for severity
    kfold = _build_kfold(task, n_splits, cfg.seed)

    fold_metrics = []
    for f, (tr_idx, te_idx) in enumerate(kfold.split(np.zeros(len(y)), y), start=1):
        log.info("Fold %d/%d", f, n_splits)
        # Split train into train/val (90/10 of fold-train) deterministically
        n_tr = int(len(tr_idx) * 0.9)
        tr_sub = tr_idx[:n_tr]
        val_sub = tr_idx[n_tr:]

        ds_tr = dataset.subset(tr_sub)
        ds_val = dataset.subset(val_sub)
        ds_te = dataset.subset(te_idx)

        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
        dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
        dl_te  = DataLoader(ds_te,  batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

        model = model_factory(dropout=cfg.dropout)
        trainer = Trainer(model, cfg, class_weights=class_weights, num_classes=num_classes)

        fold_dir = os.path.join(cfg.output_dir, f"fold_{f}")
        out = trainer.fit(dl_tr, dl_val, tokenizer_name=tokenizer_name, fold_dir=fold_dir)

        # Evaluate best model on test split using calibrated thresholds if task==emotion
        test_metrics = _evaluate_best(trainer, dl_te, task, out.get("per_class_thresholds"))
        fold_metrics.append({"fold": f, **test_metrics})

        save_json(os.path.join(fold_dir, "test_metrics.json"), test_metrics)

    # Aggregate
    macro = [m["macro_f1"] for m in fold_metrics]
    summary = {
        "task": task,
        "folds": fold_metrics,
        "macro_f1_mean": float(np.mean(macro)),
        "macro_f1_std": float(np.std(macro, ddof=1)) if len(macro) > 1 else 0.0,
    }
    save_json(os.path.join(cfg.output_dir, "cv_summary.json"), summary)
    log.info("CV macro-F1 mean=%.4f (std=%.4f)", summary["macro_f1_mean"], summary["macro_f1_std"])
    return summary


@torch.no_grad()
def _evaluate_best(trainer: Trainer, dl, task: str, thresholds_dict):
    import numpy as np
    import torch
    from depressor.metrics.metrics import multilabel_prf1, multiclass_prf1

    trainer.model.eval()
    y_true, y_pred = [], []
    thresh = None
    if task == "emotion" and thresholds_dict:
        # convert dict {"0": 0.55, ...} -> np.array
        items = sorted(((int(k), v) for k, v in thresholds_dict.items()), key=lambda x: x[0])
        thresh = torch.tensor([v for _, v in items], device=trainer.cfg.device).view(1, -1)

    for batch in dl:
        batch = {k: v.to(trainer.cfg.device) if hasattr(v, "to") else v for k, v in batch.items()}
        logits = trainer.model(batch["input_ids"], batch["attention_mask"])
        if task == "emotion":
            probs = torch.sigmoid(logits)
            if thresh is None:
                pred = (probs > 0.5).int()
            else:
                pred = (probs >= thresh).int()
            y_pred.append(pred.cpu().numpy())
            y_true.append(batch["labels"].int().cpu().numpy())
        else:
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)
            y_pred.append(pred.cpu().numpy())
            y_true.append(batch["labels"].cpu().numpy())

    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)

    if task == "emotion":
        return multilabel_prf1(y_true, y_pred)
    return multiclass_prf1(y_true, y_pred)
