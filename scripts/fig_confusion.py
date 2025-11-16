# scripts/fig_confusion.py
from __future__ import annotations
import argparse, json, numpy as np
from depressor.viz import use_paper_style, savefig, plot_confusion_matrix

def main():
    ap = argparse.ArgumentParser(description="Plot confusion matrix from metrics JSON")
    ap.add_argument("--metrics_json", required=True, help="JSON with {'confusion': [[...]], 'labels': [...]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw_counts", action="store_true", help="If set, do not normalize rows.")
    ap.add_argument("--title", default="Confusion matrix")
    args = ap.parse_args()

    use_paper_style()
    with open(args.metrics_json, "r", encoding="utf-8") as f:
        m = json.load(f)

    cm = np.array(m["confusion"], dtype=float)
    labels = m["labels"]
    plot_confusion_matrix(cm, labels, normalize=not args.raw_counts, title=args.title)
    savefig(args.out)

if __name__ == "__main__":
    main()
