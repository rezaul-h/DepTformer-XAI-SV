# scripts/xai_lime_single.py
from __future__ import annotations
import argparse, json
from depressor.inference.predictor import Predictor

def main():
    ap = argparse.ArgumentParser(description="Run a single LIME explanation")
    ap.add_argument("--ckpt_dirs", nargs="+", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--task_hint", choices=["auto","multiclass","multilabel"], default="auto")
    ap.add_argument("--target_class", default=None, help="Required for multilabel explanations")
    ap.add_argument("--num_features", type=int, default=10)
    ap.add_argument("--num_samples", type=int, default=500)
    args = ap.parse_args()

    pred = Predictor(args.ckpt_dirs)
    info = pred.predict([args.text])
    task = pred.task
    if args.task_hint == "multiclass":
        task = "severity_multiclass"
    elif args.task_hint == "multilabel":
        task = "emotion_multilabel"

    if task == "emotion_multilabel":
        if args.target_class is None:
            raise SystemExit("For multi-label, --target_class (name) is required.")
        exp = pred.explain(args.text, target_class=args.target_class, num_features=args.num_features, num_samples=args.num_samples)
    else:
        exp = pred.explain(args.text, num_features=args.num_features, num_samples=args.num_samples)

    print(json.dumps(exp, indent=2))

if __name__ == "__main__":
    main()
