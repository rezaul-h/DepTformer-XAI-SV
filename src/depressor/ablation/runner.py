# src/depressor/ablation/runner.py
from __future__ import annotations
import json, os, copy, time
from typing import Dict, Any, List, Tuple, Optional

from depressor.ablation.specs import AblationSpec
from depressor.data.datasets import load_dataset
from depressor.training.train import train_single
from depressor.evaluation.metrics import compute_all

def _split_train_val(texts, y, val_frac: float = 0.1, seed: int = 42):
    import numpy as np
    n = len(texts)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    k = int(n * (1 - val_frac))
    tr, va = idx[:k], idx[k:]
    get = lambda arr, ids: [arr[i] for i in ids]
    return get(texts, tr), get(y, tr), get(texts, va), get(y, va)

def run_ablation_suite(
    dataset_name: str,
    task_type: str,  # "multilabel" | "multiclass"
    labels: List[str],
    base_config: Dict[str, Any],
    ablations: List[AblationSpec],
    out_dir: str = "runs/ablations",
    seed: int = 42,
    val_frac: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Runs each ablation spec as a short training run on the same data split.
    Saves a summary json per ablation.
    """
    os.makedirs(out_dir, exist_ok=True)

    texts, y, groups, meta = load_dataset(dataset_name, split="train", with_groups=True)
    tr_x, tr_y, va_x, va_y = _split_train_val(texts, y, val_frac=val_frac, seed=seed)

    all_results = []
    for spec in ablations:
        cfg = spec.apply_overrides(copy.deepcopy(base_config))
        cfg.setdefault("seed", seed)

        t0 = time.time()
        result = train_single(cfg, tr_x, tr_y, va_x, va_y)
        train_secs = time.time() - t0

        y_pred = result.get("preds_val") or result.get("preds")
        y_prob = result.get("probs_val") or result.get("probs")

        metrics = compute_all(va_y, y_pred, y_prob, task_type, labels)

        out = {
            "dataset": dataset_name,
            "task_type": task_type,
            "labels": labels,
            "ablation": spec.name,
            "config": cfg,
            "metrics": metrics,
            "train_time_sec": train_secs,
            "model_path": result.get("model_path"),
        }
        path = os.path.join(out_dir, f"{dataset_name}__{spec.name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[ablation] saved → {path}")
        all_results.append(out)

    # aggregate
    agg_path = os.path.join(out_dir, f"{dataset_name}__all.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[ablation] suite summary → {agg_path}")
    return all_results
