# scripts/stats_compare.py
from __future__ import annotations
import argparse, json
from typing import List
from depressor.stats import (
    bootstrap_ci_mean,
    paired_randomization_test,
    mcnemar_test,
    paired_ttest,
)

def _load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser(description="Compare two systems with multiple statistical tests.")
    ap.add_argument("--gold", required=True, help="JSON list of gold labels")
    ap.add_argument("--pred_a", required=True, help="JSON list of predictions (A)")
    ap.add_argument("--pred_b", required=True, help="JSON list of predictions (B)")
    ap.add_argument("--per_item_scores_a", required=False, help="JSON list of per-item scores for A (e.g., per-item F1 or log-loss)")
    ap.add_argument("--per_item_scores_b", required=False, help="JSON list of per-item scores for B")
    ap.add_argument("--print_mcnemar", action="store_true")
    ap.add_argument("--out", default=None, help="Where to save the JSON summary")
    args = ap.parse_args()

    y = _load(args.gold)
    a = _load(args.pred_a)
    b = _load(args.pred_b)

    out = {}

    # Paired t-test and randomization test if per-item scores are available
    if args.per_item_scores_a and args.per_item_scores_b:
        sva = _load(args.per_item_scores_a)
        svb = _load(args.per_item_scores_b)
        t_stat, t_p = paired_ttest(sva, svb)
        p_rand = paired_randomization_test(sva, svb)
        mean_a, lo_a, hi_a = bootstrap_ci_mean(sva)
        mean_b, lo_b, hi_b = bootstrap_ci_mean(svb)
        out["paired_ttest"] = {"t": t_stat, "p": t_p}
        out["randomization_test"] = {"p": p_rand}
        out["bootstrap_a"] = {"mean": mean_a, "lo": lo_a, "hi": hi_a}
        out["bootstrap_b"] = {"mean": mean_b, "lo": lo_b, "hi": hi_b}

    # McNemar on hard predictions
    if args.print_mcnemar:
        stat, p, b_ct, c_ct = mcnemar_test(y, a, b, exact=False)
        out["mcnemar"] = {"chi2_cc": stat, "p": p, "b_AwrongBright": b_ct, "c_ArightBwrong": c_ct}

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[stats] saved → {args.out}")
    else:
        print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
