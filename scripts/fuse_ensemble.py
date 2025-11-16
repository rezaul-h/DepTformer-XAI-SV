# scripts/fit_thresholds.py
from __future__ import annotations
import argparse, json, os
import numpy as np
from depressor.ensemble.thresholds import search_thresholds_grid

def main():
    ap = argparse.ArgumentParser(description="Grid search per-class thresholds on validation predictions.")
    ap.add_argument("--val_probs", required=True, help="Path to npz with 'probs' [N,C] and 'y_true' [N,C] binary")
    ap.add_argument("--out_json", required=True, help="Where to save thresholds JSON")
    ap.add_argument("--low", type=float, default=0.30)
    ap.add_argument("--high", type=float, default=0.70)
    ap.add_argument("--step", type=float, default=0.05)
    args = ap.parse_args()

    data = np.load(args.val_probs)
    probs = data["probs"]
    y_true = data["y_true"].astype(int)

    res = search_thresholds_grid(probs, y_true, low=args.low, high=args.high, step=args.step)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
