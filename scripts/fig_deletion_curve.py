# scripts/fig_deletion_curve.py
from __future__ import annotations
import argparse, json, numpy as np
from depressor.viz import use_paper_style, savefig, plot_deletion_curve

def main():
    ap = argparse.ArgumentParser(description="Plot deletion curve from XAI record JSON.")
    ap.add_argument("--xai_json", required=True, help="JSON from Phase-7 (rb.save json). Use first record or --index.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", type=int, default=0, help="Record index in the JSON list.")
    ap.add_argument("--title", default="Deletion curve (faithfulness)")
    args = ap.parse_args()

    use_paper_style()
    with open(args.xai_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    rec = records[args.index]
    curve = rec.get("faithfulness", {}).get("curve", None)
    if curve is None:
        raise ValueError("No faithfulness.curve present in the chosen record.")
    k = np.array(curve["k_list"], dtype=float)
    x = k / max(k[-1], 1.0)  # fraction removed
    probs = np.array(curve["probs"], dtype=float)
    plot_deletion_curve(k_frac=x.tolist(), probs=probs.tolist(), title=args.title)
    savefig(args.out)

if __name__ == "__main__":
    main()
