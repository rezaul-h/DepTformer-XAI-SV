# scripts/fig_model_compare.py
from __future__ import annotations
import argparse, json
from depressor.viz import use_paper_style, savefig, plot_metric_bars

def main():
    ap = argparse.ArgumentParser(description="Bar chart comparing a metric across models.")
    ap.add_argument("--metrics_json", required=True,
                    help="JSON dict: {'ModelA': 0.83, 'ModelB': 0.86, ...}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Macro-F1 by model")
    ap.add_argument("--ylabel", default="Macro-F1")
    args = ap.parse_args()

    use_paper_style()
    with open(args.metrics_json, "r", encoding="utf-8") as f:
        d = json.load(f)
    plot_metric_bars(d, title=args.title, ylabel=args.ylabel)
    savefig(args.out)

if __name__ == "__main__":
    main()
