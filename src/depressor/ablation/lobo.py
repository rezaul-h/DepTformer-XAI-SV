# src/depressor/cv/lobo.py
from __future__ import annotations
import json, os, time, copy
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional, Iterable

from depressor.data.datasets import load_dataset
from depressor.training.train import train_single
from depressor.evaluation.metrics import compute_all

def lobo_evaluate(
    dataset_name: str,
    task_type: str,
    labels: List[str],
    base_config: Dict[str, Any],
    group_field: str = "group",  # whatever your loader returns as groups (e.g., subreddit/domain/lang)
    out_dir: str = "runs/lobo",
    min_group_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Leave-One-Group-Out evaluation:
      - For each group g: train on all examples not in g, validate/test on g only.
    Assumes `load_dataset(name, split="all", with_groups=True)` returns groups aligned with texts/y.
    """
    os.makedirs(out_dir, exist_ok=True)
    texts, y, groups, meta = load_dataset(dataset_name, split="all", with_groups=True)
    # group indices
    by_group: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[str(g)].append(i)

    results = []
    for grp, idx_test in sorted(by_group.items(), key=lambda kv: kv[0]):
        if len(idx_test) < min_group_size:
            print(f"[lobo] skip group={grp} (n={len(idx_test)} < {min_group_size})")
            continue

        idx_train = [i for i in range(len(texts)) if i not in idx_test]

        get = lambda arr, ids: [arr[i] for i in ids]
        tr_x, tr_y = get(texts, idx_train), get(y, idx_train)
        te_x, te_y = get(texts, idx_test), get(y, idx_test)

        cfg = copy.deepcopy(base_config)
        cfg.setdefault("exp", {})["lobo_group"] = grp
        cfg.setdefault("seed", seed)

        t0 = time.time()
        res = train_single(cfg, tr_x, tr_y, te_x, te_y)  # same API, will treat te as val here
        secs = time.time() - t0

        y_pred = res.get("preds_val") or res.get("preds")
        y_prob = res.get("probs_val") or res.get("probs")

        metrics = compute_all(te_y, y_pred, y_prob, task_type, labels)
        row = {
            "group": grp,
            "n_test": len(idx_test),
            "metrics": metrics,
            "train_time_sec": secs,
            "model_path": res.get("model_path"),
        }
        results.append(row)
        out_path = os.path.join(out_dir, f"{dataset_name}__group={grp}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2)
        print(f"[lobo] saved → {out_path}")

    # aggregate macro across groups (size-weighted and unweighted)
    import numpy as np

    def pick(d, path):
        cur = d
        for p in path.split("."):
            cur = cur[p]
        return cur

    metrics_keys = list(results[0]["metrics"].keys()) if results else []
    macro = {}
    macro_w = {}
    sizes = np.array([r["n_test"] for r in results], dtype=float)
    sizes = sizes / max(sizes.sum(), 1.0)
    for k in metrics_keys:
        vals = np.array([results[i]["metrics"][k] for i in range(len(results))], dtype=float)
        macro[k] = float(vals.mean()) if len(vals) else None
        macro_w[k] = float((vals * sizes).sum()) if len(vals) else None

    summary = {
        "dataset": dataset_name,
        "task_type": task_type,
        "labels": labels,
        "results": results,
        "macro_unweighted": macro,
        "macro_weighted": macro_w,
    }
    agg = os.path.join(out_dir, f"{dataset_name}__LOBO_summary.json")
    with open(agg, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[lobo] summary → {agg}")
    return summary
