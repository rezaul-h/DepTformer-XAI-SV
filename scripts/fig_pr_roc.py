# scripts/fig_pr_roc.py
from __future__ import annotations
import argparse, json
from depressor.viz import use_paper_style, savefig, plot_pr_curves, plot_roc_curves

def main():
    ap = argparse.ArgumentParser(description="Plot PR and/or ROC curves from curves JSON.")
    ap.add_argument("--curves_json", required=True,
                    help="JSON with {'pr': {cls:{precision,recall,ap}}, 'roc': {cls:{fpr,tpr,auc}} }")
    ap.add_argument("--out_pr", default=None)
    ap.add_argument("--out_roc", default=None)
    ap.add_argument("--title_pr", default="Precision–Recall Curves")
    ap.add_argument("--title_roc", default="ROC Curves")
    args = ap.parse_args()

    use_paper_style()
    with open(args.curves_json, "r", encoding="utf-8") as f:
        d = json.load(f)

    if args.out_pr and "pr" in d:
        plot_pr_curves(d["pr"], title=args.title_pr, show_ap=True)
        savefig(args.out_pr)
    if args.out_roc and "roc" in d:
        plot_roc_curves(d["roc"], title=args.title_roc, show_auc=True)
        savefig(args.out_roc)

if __name__ == "__main__":
    main()
