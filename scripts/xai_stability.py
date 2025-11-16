# scripts/xai_stability.py
from __future__ import annotations
import argparse, json
from typing import List
import numpy as np

from depressor.inference.predictor import Predictor
from depressor.xai.stability import run_lime_many, stability_report

def main():
    ap = argparse.ArgumentParser(description="Explanation stability across seeds")
    ap.add_argument("--ckpt_dirs", nargs="+", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 21, 34, 55, 89])
    ap.add_argument("--num_features", type=int, default=10)
    ap.add_argument("--num_samples", type=int, default=500)
    ap.add_argument("--target_class", default=None, help="Required for multi-label")
    args = ap.parse_args()

    predictor = Predictor(args.ckpt_dirs)
    class_names = predictor.class_names
    if predictor.task == "emotion_multilabel":
        if args.target_class is None:
            raise SystemExit("For multi-label, --target_class (name) required.")
        cidx = class_names.index(args.target_class)
        task = "emotion_multilabel"
    else:
        # multiclass: use predicted label implicitly in explain_multiclass_text()
        cidx = None
        task = "severity_multiclass"

    exps = run_lime_many(
        task=task,
        text=args.text,
        class_names=class_names,
        predict_proba_fn=predictor.predict_proba,
        seeds=args.seeds,
        num_features=args.num_features,
        num_samples=args.num_samples,
        target_class_index=cidx if cidx is not None else None,
    )
    stab = stability_report(explanations=exps, topk_list=[5, 10])
    out = {"task": predictor.task, "class_names": class_names, "stability": stab}
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
