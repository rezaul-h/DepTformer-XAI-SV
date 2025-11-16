# scripts/fig_threshold_heatmap.py
from __future__ import annotations
import argparse, json, numpy as np
from depressor.viz import use_paper_style, savefig, plot_threshold_heatmap

def main():
    ap = argparse.ArgumentParser(description="Plot threshold sweep heatmap from JSON.")
    ap.add_argument("--sweep_json", required=True,
                    help="JSON with {'thresholds':[...], 'classes':[...], 'metric':'F1', 'matrix': [[...]] }")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Threshold sweep (multi-label)")
    args = ap.parse_args()

    use_paper_style()
    with open(args.sweep_json, "r", encoding="utf-8") as f:
        d = json.load(f)

    thresholds = d["thresholds"]
    classes = d["classes"]
    metric = d.get("metric", "F1")
    matrix = np.array(d["matrix"], dtype=float)  # [C, T]
    plot_threshold_heatmap(thresholds, classes, matrix, metric_name=metric, title=args.title)
    savefig(args.out)

if __name__ == "__main__":
    main()
