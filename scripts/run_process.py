# scripts/run_preprocess.py
from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

from depressor.data.preprocess import (
    preprocess_emotion_multilabel,
    preprocess_severity_multiclass,
)
from depressor.data.tokenize import tokenize_processed_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess raw datasets for emotion & severity tasks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Emotion
    pe = sub.add_parser("emotion", help="Preprocess EMOTION (multi-label) dataset")
    pe.add_argument("--raw", required=True, help="Path to raw JSONL")
    pe.add_argument("--text-field", default="text")
    pe.add_argument("--labels-field", default="labels")
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--val", type=float, default=0.10)
    pe.add_argument("--test", type=float, default=0.10)
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--label-list", default=None, help="Optional path to JSON array of known labels")
    pe.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name to tokenized-cache")
    pe.add_argument("--max-length", type=int, default=256)

    # Severity
    ps = sub.add_parser("severity", help="Preprocess SEVERITY (multi-class) dataset")
    ps.add_argument("--raw", required=True, help="Path to raw JSONL")
    ps.add_argument("--text-field", default="text")
    ps.add_argument("--label-field", default="label")
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--val", type=float, default=0.10)
    ps.add_argument("--test", type=float, default=0.10)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--label-order", default=None, help="Optional JSON array defining class order")
    ps.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name to tokenized-cache")
    ps.add_argument("--max-length", type=int, default=256)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.cmd == "emotion":
        label_list = None
        if args.label_list:
            with open(args.label_list, "r", encoding="utf-8") as f:
                label_list = json.load(f)
        meta = preprocess_emotion_multilabel(
            raw_path=args.raw,
            text_field=args.text_field,
            labels_field=args.labels_field,
            out_dir=args.out_dir,
            split=(1 - args.val - args.test, args.val, args.test),
            random_state=args.seed,
            known_label_set=label_list,
        )
        print(json.dumps(meta, indent=2))
        if args.tokenizer:
            paths = tokenize_processed_dataset(
                processed_dir=args.out_dir,
                tokenizer_name=args.tokenizer,
                max_length=args.max_length,
            )
            print("Tokenized caches:", json.dumps(paths, indent=2))

    elif args.cmd == "severity":
        label_order = None
        if args.label_order:
            with open(args.label_order, "r", encoding="utf-8") as f:
                label_order = json.load(f)
        meta = preprocess_severity_multiclass(
            raw_path=args.raw,
            text_field=args.text_field,
            label_field=args.label_field,
            out_dir=args.out_dir,
            split=(1 - args.val - args.test, args.val, args.test),
            random_state=args.seed,
            label_order=label_order,
        )
        print(json.dumps(meta, indent=2))
        if args.tokenizer:
            paths = tokenize_processed_dataset(
                processed_dir=args.out_dir,
                tokenizer_name=args.tokenizer,
                max_length=args.max_length,
            )
            print("Tokenized caches:", json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
