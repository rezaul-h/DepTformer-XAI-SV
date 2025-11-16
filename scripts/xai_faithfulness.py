# scripts/xai_faithfulness.py
from __future__ import annotations
import argparse, json
from typing import List
import numpy as np

from depressor.inference.predictor import Predictor, InferenceError
from depressor.xai.deletion_curve import deletion_curve

def main():
    ap = argparse.ArgumentParser(description="Faithfulness via deletion curves")
    ap.add_argument("--ckpt_dirs", nargs="+", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--target_class", default=None, help="For multi-label: class name; for multiclass, defaults to predicted")
    ap.add_argument("--num_features", type=int, default=10)
    ap.add_argument("--num_samples", type=int, default=500)
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    predictor = Predictor(args.ckpt_dirs)
    res = predictor.predict([args.text])
    probs = np.array(res["predictions"][0]["proba"])
    class_names: List[str] = res["class_names"]

    if predictor.task == "emotion_multilabel":
        if not args.target_class:
            raise SystemExit("For multi-label, --target_class is required.")
        cidx = class_names.index(args.target_class)
        exp = predictor.explain(args.text, target_class=args.target_class, num_features=args.num_features, num_samples=args.num_samples)
    else:
        cidx = int(np.argmax(probs))
        exp = predictor.explain(args.text, num_features=args.num_features, num_samples=args.num_samples)

    contribs = exp["contributions"]
    curve = deletion_curve(
        text=args.text,
        predict_proba_fn=predictor.predict_proba,
        class_index=cidx,
        contributions=contribs,
        steps=args.steps,
    )
    out = {
        "task": predictor.task,
        "class_names": class_names,
        "target_index": cidx,
        "target_label": class_names[cidx],
        "explanation": exp,
        "deletion_curve": curve,
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
