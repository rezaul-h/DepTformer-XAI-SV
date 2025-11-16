# scripts/train_emotion.py
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import torch

from depressor.models.tokenization import TokenizerSpec, load_tokenizer, DEFAULT_BACKBONES
from depressor.models.wrappers import ModelSpec, TransformerClassifier
from depressor.training.dataloaders import make_loader
from depressor.training.loop import TrainConfig, Trainer
from depressor.utils.io import load_csv
from depressor.utils.data import infer_label_columns_multilabel
from depressor.search.thresholds import tune_thresholds_per_class
from depressor.utils.checkpointing import save_checkpoint

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", required=True)
    p.add_argument("--text_col", default="text")
    p.add_argument("--backbone", default=DEFAULT_BACKBONES["deberta"])
    p.add_argument("--out_dir", required=True)
    # Hyperparams (match Table)
    p.add_argument("--optimizer", choices=["Adam", "AdamW"], default="AdamW")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    p.add_argument("--warmup_pct", type=int, choices=[0,10,20], default=10)
    p.add_argument("--batch_size", type=int, choices=[8,16,32], default=16)
    p.add_argument("--max_epochs", type=int, choices=[10,20,50], default=10)
    p.add_argument("--early_stop", type=int, choices=[2,3,5], default=3)
    p.add_argument("--dropout", type=float, choices=[0.1,0.3,0.5], default=0.3)
    p.add_argument("--weight_decay", type=float, choices=[0,0.01,0.05], default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_len", type=int, choices=[128,256,384], default=256)
    p.add_argument("--threshold_min", type=float, default=0.30)
    p.add_argument("--threshold_max", type=float, default=0.70)
    p.add_argument("--threshold_step", type=float, default=0.05)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    train_df = load_csv(args.train_csv)
    val_df = load_csv(args.val_csv)

    label_cols = infer_label_columns_multilabel(train_df, exclude=[args.text_col])
    class_names = label_cols
    C = len(label_cols)

    train_texts = train_df[args.text_col].astype(str).tolist()
    train_labels = train_df[label_cols].astype(int).values.tolist()
    val_texts = val_df[args.text_col].astype(str).tolist()
    val_labels = val_df[label_cols].astype(int).values.tolist()

    # Tokenizer & loaders
    tok = load_tokenizer(TokenizerSpec(name_or_path=args.backbone, max_length=args.max_len))
    tr_loader = make_loader(train_texts, train_labels, tok, args.batch_size, shuffle=True, max_length=args.max_len)
    va_loader = make_loader(val_texts, val_labels, tok, args.batch_size, shuffle=False, max_length=args.max_len)

    # Class weights for BCE pos_weight (inverse positive frequency)
    y = np.array(train_labels, dtype=int)
    pos = y.sum(axis=0).astype(float)
    neg = (len(y) - pos).astype(float)
    # pos_weight ~ neg/pos
    pos_weight = (neg / np.maximum(pos, 1.0)).astype(float)

    spec = ModelSpec(name_or_path=args.backbone, num_labels=C, dropout=args.dropout, task="emotion_multilabel")
    model = TransformerClassifier(spec)

    cfg = TrainConfig(
        task="emotion_multilabel",
        optimizer=args.optimizer,
        lr=args.lr,
        schedule=args.schedule,
        warmup_pct=args.warmup_pct,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        early_stop_patience=args.early_stop,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_seq_len=args.max_len,
        class_weights=pos_weight,
        thresholds=None,
    )

    trainer = Trainer(model, cfg)
    _ = trainer.fit(tr_loader, va_loader)

    # Collect probs on val for threshold search
    model.eval()
    all_probs, all_true = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        for batch in va_loader:
            labels = batch.pop("labels").to(device)
            for k in list(batch.keys()):
                batch[k] = batch[k].to(device)
            logits = model(**batch)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_true.append(labels.detach().cpu().numpy())
    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_true, axis=0)

    grid = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)
    tau, best_f1 = tune_thresholds_per_class(y_true, y_prob, grid=grid)

    # Save checkpoint
    save_checkpoint(
        args.out_dir,
        model_state=model.state_dict(),
        config={
            "task": "emotion_multilabel",
            "class_names": class_names,
            "backbone": args.backbone,
            "max_len": args.max_len,
        },
        tokenizer_name=args.backbone,
        thresholds=tau,
    )
    with open(os.path.join(args.out_dir, "val_results.json"), "w") as f:
        json.dump({"f1_macro_val": float(best_f1)}, f, indent=2)

if __name__ == "__main__":
    main()
