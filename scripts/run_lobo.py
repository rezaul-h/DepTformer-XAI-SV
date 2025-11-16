# scripts/lobo_eval.py
from __future__ import annotations
import argparse, json
from depressor.cv import lobo_evaluate

def main():
    ap = argparse.ArgumentParser(description="Leave-One-Group-Out (LOBO) evaluation.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task_type", required=True, choices=["multilabel", "multiclass"])
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--base_config", required=True)
    ap.add_argument("--group_field", default="group")
    ap.add_argument("--out_dir", default="runs/lobo")
    ap.add_argument("--min_group_size", type=int, default=20)
    args = ap.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    with open(args.labels_json, "r", encoding="utf-8") as f:
        labels = json.load(f)

    # Note: group_field is informative; group names/values are provided by dataset loader.
    lobo_evaluate(
        dataset_name=args.dataset,
        task_type=args.task_type,
        labels=labels,
        base_config=base_cfg,
        group_field=args.group_field,
        out_dir=args.out_dir,
        min_group_size=args.min_group_size,
    )

if __name__ == "__main__":
    main()
