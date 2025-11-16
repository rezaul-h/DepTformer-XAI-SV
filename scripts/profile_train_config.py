# scripts/profile_train_config.py
from __future__ import annotations
import argparse, json, time
from depressor.training.train import train_single
from depressor.data.datasets import load_dataset
from depressor.efficiency.profiler import (
    get_cuda_mem_bytes, get_cuda_peak_bytes, reset_cuda_peak,
)
from depressor.efficiency.gpu import nvml_snapshot, nvml_is_available
from depressor.efficiency.report import EfficiencyReport, save_report_json

def _split(texts, y, frac=0.9, seed=42):
    import numpy as np
    n = len(texts)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    k = int(n * frac)
    tr, va = idx[:k], idx[k:]
    get = lambda arr, ids: [arr[i] for i in ids]
    return get(texts, tr), get(y, tr), get(texts, va), get(y, va)

def main():
    ap = argparse.ArgumentParser(description="Coarse training profile: walltime & GPU peak.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--base_config", required=True, help="JSON config used by train_single")
    ap.add_argument("--task_type", required=True, choices=["multilabel", "multiclass"])
    ap.add_argument("--labels_json", required=True, help="List of labels (str) for metrics")
    ap.add_argument("--epochs_override", type=int, default=None, help="Optional: override epochs for quick run")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.epochs_override is not None:
        # best-effort override common field names
        for k in ["max_epochs", "epochs", "train_epochs"]:
            if k in cfg:
                cfg[k] = args.epochs_override
        # also disable heavy validation if your trainer supports it
        if "eval_every_steps" in cfg:
            cfg["eval_every_steps"] = max(200, cfg["eval_every_steps"])
    with open(args.labels_json, "r", encoding="utf-8") as f:
        labels = json.load(f)

    texts, y, groups, meta = load_dataset(args.dataset, split="train", with_groups=True)
    tr_x, tr_y, va_x, va_y = _split(texts, y)

    reset_cuda_peak()
    t0 = time.perf_counter()
    result = train_single(cfg, tr_x, tr_y, va_x, va_y)
    elapsed = time.perf_counter() - t0

    cuda_mem = get_cuda_mem_bytes()
    cuda_peak = get_cuda_peak_bytes()

    meta = {
        "dataset": args.dataset,
        "gpu_snapshot": nvml_snapshot() if nvml_is_available() else {},
        "config_used": cfg,
    }
    metrics = {
        "elapsed_sec": elapsed,
        "cuda_mem_bytes": int(cuda_mem),
        "cuda_peak_bytes": int(cuda_peak),
        "model_path": result.get("model_path"),
    }
    rep = EfficiencyReport(meta=meta, metrics=metrics)

    if args.out_json:
        save_report_json(args.out_json, rep)
    print(json.dumps({"elapsed_sec": elapsed, "cuda_peak_bytes": cuda_peak}, indent=2))

if __name__ == "__main__":
    main()
