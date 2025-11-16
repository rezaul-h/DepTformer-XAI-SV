# scripts/fig_calibration.py
from __future__ import annotations
import argparse, json, numpy as np
from typing import List, Tuple
from depressor.viz import use_paper_style, savefig, plot_calibration_curve

def _from_bins_json(path: str):
    """
    Expected format:
    {
      "prob_pred":[...],   # mean predicted prob per bin
      "prob_true":[...]    # empirical positives per bin
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return np.array(d["prob_pred"], dtype=float), np.array(d["prob_true"], dtype=float)

def main():
    ap = argparse.ArgumentParser(description="Plot calibration curve (binary or one-vs-rest).")
    ap.add_argument("--bins_json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Calibration curve")
    args = ap.parse_args()

    use_paper_style()
    prob_pred, prob_true = _from_bins_json(args.bins_json)
    plot_calibration_curve(prob_true=prob_true, prob_pred=prob_pred, title=args.title)
    savefig(args.out)

if __name__ == "__main__":
    main()
