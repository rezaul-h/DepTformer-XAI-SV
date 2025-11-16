# scripts/ensemble_blend.py
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import torch
from typing import List

from depressor.models.tokenization import TokenizerSpec, load_tokenizer
from depressor.models.wrappers import ModelSpec, TransformerClassifier
from depressor.training.dataloaders import make_loader
from depressor.utils.io import load_csv
from depressor.utils.checkpointing import load_checkpoint, save_checkpoint
from depressor.ensemble.blend_search import (
    search_blend_weights_multilabel,
    search_blend_weights_multiclass,
    blend_probabilities,
)
from depressor.search.thresholds import apply_thresholds

def _load_model(ckpt_dir: str):
    state, cfg, tok_name, thresholds, _ = load_checkpoint(ckpt_dir)
    spec = ModelSpec(name_or_path=cfg["backbone"], num_labels=len(cfg["class_names"]), dropout=0.3, task=cfg["task"])
    model = TransformerClassifier(spec)
    model.load_state_dict(state, strict=True)
    return model, cfg, tok_name, thresholds

def collect_probs(models: List[TransformerClassifier], loader, task: str) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models: m.eval().to(device)
    probs_all = [ [] for _ in models ]
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")  # not used here
            for k in list(batch.keys()):
                batch[k] = batch[k].to(device)
            for i, m in enumerate(models):
                logits = m(**batch)
                if task == "emotion_multilabel":
                    probs = torch.sigmoid(logits).detach().cpu().numpy()
                else:
                    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                probs_all[i].append(probs)
    return [ np.concatenate(p, axis=0) for p in probs_all ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--label_cols", nargs="*", default=None, help="For multilabel; if not set, auto-detect")
    ap.add_argument("--label_col", default=None, help="For multiclass; if not set, auto-detect")
    ap.add_argument("--task", choices=["emotion_multilabel", "severity_multiclass"], required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True, help="List of checkpoint directories to blend")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load one model to extract tokenizer / class names / task
    base_model, cfg0, tok_name, _ = _load_model(args.checkpoints[0])
    class_names = cfg0["class_names"]
    task = cfg0["task"]
    assert task == args.task, f"Checkpoint task {task} != provided --task {args.task}"

    # Prepare data
    df = load_csv(args.val_csv)
    if task == "emotion_multilabel":
        from depressor.utils.data import infer_label_columns_multilabel
        label_cols = args.label_cols or infer_label_columns_multilabel(df, exclude=[args.text_col])
        y_true = df[label_cols].astype(int).values
    else:
        from depressor.utils.data import infer_label_columns_multiclass
        if args.label_col is None:
            label_col, class_names = infer_label_columns_multiclass(df, exclude=[args.text_col])
        else:
            label_col = args.label_col
        lookup = {c: i for i, c in enumerate(class_names)}
        idx = df[label_col].map(lookup).astype(int).values
        y_true = np.zeros((len(df), len(class_names)), dtype=int)
        y_true[np.arange(len(df)), idx] = 1

    tok = load_tokenizer(TokenizerSpec(name_or_path=tok_name, max_length=args.max_len))
    texts = df[args.text_col].astype(str).tolist()
    labels = y_true.tolist()
    loader = make_loader(texts, labels, tok, batch_size=32, shuffle=False, max_length=args.max_len)

    # Load all models
    models = []
    for ck in args.checkpoints:
        m, cfg, tokn, _ = _load_model(ck)
        assert cfg["class_names"] == class_names, "Class names mismatch across checkpoints"
        models.append(m)

    # Collect probabilities and search weights
    probs_list = collect_probs(models, loader, task)
    if task == "emotion_multilabel":
        w, tau, f1 = search_blend_weights_multilabel(y_true, probs_list)
        blended = blend_probabilities(probs_list, w)
        y_hat = apply_thresholds(blended, tau)
        results = {"blend_weights": w.tolist(), "val_f1_macro": float(f1)}
        np.save(os.path.join(args.out_dir, "blend_weights.npy"), w)
        np.save(os.path.join(args.out_dir, "thresholds.npy"), tau)
    else:
        w, f1 = search_blend_weights_multiclass(y_true, probs_list)
        blended = blend_probabilities(probs_list, w)
        y_hat = np.zeros_like(y_true)
        y_hat[np.arange(len(blended)), blended.argmax(axis=1)] = 1
        results = {"blend_weights": w.tolist(), "val_f1_macro": float(f1)}
        np.save(os.path.join(args.out_dir, "blend_weights.npy"), w)

    with open(os.path.join(args.out_dir, "blend_results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
