# scripts/fit_ensemble_weights.py
from __future__ annotations
import argparse, json, os
import numpy as np

from depressor.ensemble.fusion import EnsembleConfig, weight_search_random
from depressor.ensemble.thresholds import search_thresholds_grid

def main():
    ap = argparse.ArgumentParser(description="Random search for ensemble weights on val probs.")
    ap.add_argument("--task", choices=["severity_multiclass","emotion_multilabel"], required=True)
    ap.add_argument("--val_npzs", nargs="+", required=True, help="List of per-model NPZ paths each with 'probs' [N,C]")
    ap.add_argument("--y_true", required=True, help="Path to NPZ with 'y' ([N] for multiclass) or 'Y' ([N,C] for multilabel)")
    ap.add_argument("--model_ids", nargs="+", required=True, help="IDs in same order as --val_npzs")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--rng", type=int, default=13)
    ap.add_argument("--thresholds_json", default=None, help="If multilabel and precomputed thresholds JSON path provided, use it.")
    ap.add_argument("--out_config", required=True, help="Where to save ensemble config JSON")
    args = ap.parse_args()

    # Load val probs per model
    probs_list = []
    for p in args.val_npzs:
        d = np.load(p)
        probs_list.append(d["probs"])

    # Load y_true
    yd = np.load(args.y_true)
    if args.task == "severity_multiclass":
        y = yd["y"].astype(int)
        th = None
    else:
        y = yd["Y"].astype(int)
        if args.thresholds_json:
            import json as _json
            with open(args.thresholds_json, "r", encoding="utf-8") as f:
                tj = _json.load(f)
            th = tj["thresholds"]
        else:
            # derive thresholds from simple average of models (good warm start)
            avg = np.mean(np.stack(probs_list, axis=0), axis=0)
            tj = search_thresholds_grid(avg, y)
            th = tj["thresholds"]

    best = weight_search_random(
        task=args.task,
        probs_val_per_model=probs_list,
        y_val=y,
        num_trials=args.trials,
        rng_seed=args.rng,
        thresholds=th,
    )

    cfg = EnsembleConfig(
        model_ids=args.model_ids,
        weights=best["weights"],
        thresholds=th if args.task == "emotion_multilabel" else None,
        strategy="average",
    )
    os.makedirs(os.path.dirname(args.out_config), exist_ok=True)
    cfg.save(args.out_config)

    out = {"best_f1": best["score"], "weights": best["weights"], "thresholds": th}
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
