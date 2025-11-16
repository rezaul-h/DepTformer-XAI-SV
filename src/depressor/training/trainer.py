#!/usr/bin/env python
"""
Train entrypoint.

Examples
--------
Emotion (multi-label):
  python scripts/train.py \
    --task emotion \
    --model_name distilbert-base-uncased \
    --out runs/emotion/distilbert \
    --budget 12

Severity (multi-class):
  python scripts/train.py \
    --task severity \
    --model_name distilbert-base-uncased \
    --out runs/severity/distilbert \
    --budget 12
"""
from __future__ import annotations

import argparse
import os
import torch
from transformers import AutoTokenizer

from depressor.training.loop import TrainConfig
from depressor.training.hparam_search import sample_configs
from depressor.training.cv import cross_validate
from depressor.utils.io import ensure_dir, save_json
from depressor.utils.logging import get_logger
from depressor.data.datasets import (
    EmotionDataset,
    SeverityDataset,
    compute_class_weights_multilabel,
    compute_class_weights_multiclass,
)
from depressor.models.backbones import build_backbone_for_task  # factory(model_name, num_classes, dropout)

log = get_logger(__name__)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["emotion", "severity"], required=True)
    ap.add_argument("--model_name", required=True, help="HF model id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--budget", type=int, default=12, help="random search trials per model (paper: 12)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_len", type=int, default=None, help="override default if desired")
    ap.add_argument("--batch_size", type=int, default=None, help="override default if desired")
    return ap.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.out)

    # Base config reflecting paper defaults
    cfg_base = TrainConfig(
        task=args.task,
        model_name=args.model_name,
        output_dir=args.out,
        seed=args.seed,
        device=args.device,
    )
    if args.max_len:
        cfg_base.max_len = args.max_len
    if args.batch_size:
        cfg_base.batch_size = args.batch_size

    # Tokenizer (used by dataset + for model id on model_card)
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    log.info("Loaded tokenizer: %s", args.model_name)

    # Load dataset (expects your Phase 1 data layer to expose these)
    if args.task == "emotion":
        ds = EmotionDataset(tokenizer=tok, max_len=cfg_base.max_len)
        num_classes = ds.num_labels
        class_w = compute_class_weights_multilabel(ds.labels)  # torch tensor pos_weight
    else:
        ds = SeverityDataset(tokenizer=tok, max_len=cfg_base.max_len)
        num_classes = ds.num_labels
        class_w = compute_class_weights_multiclass(ds.labels)  # torch tensor weight

    # Model factory for CV (dropout injected from sampled config)
    def model_factory(dropout: float):
        return build_backbone_for_task(
            model_name=args.model_name,
            task=args.task,
            num_classes=num_classes,
            dropout=dropout,
        )

    # Random search over the paper's grid
    trials = sample_configs(cfg_base, budget=args.budget)
    results = []
    for i, cfg in enumerate(trials, start=1):
        trial_dir = os.path.join(args.out, f"trial_{i:02d}")
        cfg.output_dir = trial_dir
        log.info("=== Trial %d/%d ===", i, len(trials))
        log.info("Config: %s", cfg)

        summary = cross_validate(
            task=args.task,
            model_factory=model_factory,
            dataset=ds,
            tokenizer_name=args.model_name,
            class_weights=class_w,
            num_classes=num_classes,
            cfg=cfg,
            n_splits=args.n_splits,
            batch_size=cfg.batch_size,
        )
        summary["trial"] = i
        summary["config"] = cfg.__dict__
        results.append(summary)

    # Pick best trial by CV macro-F1
    best = max(results, key=lambda r: r["macro_f1_mean"])
    leaderboard = {
        "task": args.task,
        "model_name": args.model_name,
        "trials": results,
        "best": best,
    }
    save_json(os.path.join(args.out, "leaderboard.json"), leaderboard)
    log.info("BEST macro-F1=%.4f (trial=%s)", best["macro_f1_mean"], best["trial"])


if __name__ == "__main__":
    main()
