# scripts/predict_cli.py
from __future__ import annotations
import argparse
import json
import os
from typing import List
from depressor.inference.predictor import Predictor


def main():
    p = argparse.ArgumentParser(description="CLI prediction for DepTformer-XAI-SV")
    p.add_argument("--ckpt_dirs", nargs="+", required=True, help="One or more checkpoint directories")
    p.add_argument("--text", nargs="+", required=True, help="Text(s) to score")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--explain", action="store_true", help="Run a single explanation for the first text")
    p.add_argument("--target_class", default=None, help="For multi-label explain")
    args = p.parse_args()

    pred = Predictor(args.ckpt_dirs, max_length=args.max_len)
    res = pred.predict(args.text)

    print(json.dumps(res, indent=2))

    if args.explain:
        exp = pred.explain(args.text[0], target_class=args.target_class)
        print("\n# Explanation")
        print(json.dumps(exp, indent=2))


if __name__ == "__main__":
    main()
