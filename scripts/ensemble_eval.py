# scripts/ensemble_eval.py
from __future__ import annotations
import argparse, json
import numpy as np
from depressor.ensemble.fusion import EnsembleConfig, EnsembleFusion, macro_f1_multiclass, macro_f1_multilabel

def main():
    ap = argparse.ArgumentParser(description="Evaluate a saved ensemble config on validation or test probs.")
    ap.add_argument("--task", choices=["severity_multiclass","emotion_multilabel"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--npzs", nargs="+", required=True, help="Per-model probs npz list, order must match config.model_ids")
    ap.add_argument("--y_true", required=True, help="Path to NPZ with y ([N]) or Y ([N,C])")
    args = ap.parse_args()

    cfg = EnsembleConfig.load(args.config)
    fuser = EnsembleFusion(cfg)

    probs_list = [np.load(p)["probs"] for p in args.npzs]
    ydata = np.load(args.y_true)

    if args.task == "severity_multiclass":
        fused, y_hat = fuser.fuse_multiclass(probs_list)
        score = macro_f1_multiclass(ydata["y"].astype(int), y_hat, num_classes=fused.shape[1])
        out = {"macro_f1": float(score)}
    else:
        fused, yb = fuser.fuse_multilabel(probs_list)
        score = macro_f1_multilabel(ydata["Y"].astype(int), yb)
        out = {"macro_f1": float(score), "thresholds": cfg.thresholds}

    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
