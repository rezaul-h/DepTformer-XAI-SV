# scripts/ablate.py
from __future__ import annotations
import argparse, json
from depressor.ablation.specs import AblationGrid
from depressor.ablation.runner import run_ablation_suite

def main():
    ap = argparse.ArgumentParser(description="Run a curated ablation suite.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task_type", required=True, choices=["multilabel", "multiclass"])
    ap.add_argument("--labels_json", required=True, help="JSON list of class labels")
    ap.add_argument("--base_config", required=True, help="JSON file with training config")
    ap.add_argument("--out_dir", default="runs/ablations")
    args = ap.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    with open(args.labels_json, "r", encoding="utf-8") as f:
        labels = json.load(f)

    grid = AblationGrid().default_suite()
    run_ablation_suite(
        dataset_name=args.dataset,
        task_type=args.task_type,
        labels=labels,
        base_config=base_cfg,
        ablations=grid,
        out_dir=args.out_dir,
    )

if __name__ == "__main__":
    main()
