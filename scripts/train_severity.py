# scripts/train_severity.py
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
from depressor.utils.data import infer_label_columns_multiclass
from depressor.utils.checkpointing import save_checkpoint

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", required=True)
    p.add_argument("--text_col", default="text")
    p.add_argument("--label_col", default=None, help="If provided, overrides auto-detection")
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
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    train_df = load_csv(args.train_csv)
    val_df = load_csv(args.val_csv)

    if args.label_col is None:
        label_col, class_names = infer_label_columns_multiclass(train_df, exclude=[args.text_col])
    else:
        label_col = args.label_col
        class_names = sorted(train_df[label_col].unique().tolist())

    # Build one-hot labels
    lookup = {c: i for i, c in enumerate(class_names)}
    def one_hot(series):
        idx = series.map(lookup).astype(int).values
        y = np.zeros((len(series), len(class_names)), dtype=int)
        y[np.arange(len(series)), idx] = 1
        return y.tolist()

    train_texts = train_df[args.text_col].astype(str).tolist()
    train_labels = one_hot(train_df[label_col])
    val_texts = val_df[args.text_col].astype(str).tolist()
    val_labels = one_hot(val_df[label_col])

    # Class weights for CE (inverse frequency)
    y = np.array(train_labels, dtype=int)
    freq = y.sum(axis=0).astype(float)
    w = y.shape[0] / np.maximum(freq, 1.0)
    w = w / w.mean()

    # Tokenizer & loaders
    tok = load_tokenizer(TokenizerSpec(name_or_path=args.backbone, max_length=args.max_len))
    tr_loader = make_loader(train_texts, train_labels, tok, args.batch_size, shuffle=True, max_length=args.max_len)
    va_loader = make_loader(val_texts, val_labels, tok, args.batch_size, shuffle=False, max_length=args.max_len)

    spec = ModelSpec(name_or_path=args.backbone, num_labels=len(class_names), dropout=args.dropout, task="severity_multiclass")
    model = TransformerClassifier(spec)

    cfg = TrainConfig(
        task="severity_multiclass",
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
        class_weights=w,
        thresholds=None,
    )

    trainer = Trainer(model, cfg)
    best = trainer.fit(tr_loader, va_loader)

    # Save checkpoint
    from depressor.eval.metrics_torch import evaluate_multiclass
    # quick val metrics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    probs_all, true_all = [], []
    with torch.no_grad():
        for batch in va_loader:
            labels = batch.pop("labels").to(device)
            for k in list(batch.keys()):
                batch[k] = batch[k].to(device)
            logits = model(**batch)
            probs = torch.softmax(logits, dim=-1).detach().cpu()
            probs_all.append(probs.numpy())
            true_all.append(labels.detach().cpu().numpy())
    import numpy as np
    y_prob = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(true_all, axis=0)
    from depressor.eval.metrics_torch import evaluate_multiclass as eval_mc
    val_scores = eval_mc(torch.tensor(y_true), torch.tensor(y_prob))

    with open(os.path.join(args.out_dir, "val_results.json"), "w") as f:
        json.dump({"best_val_f1_macro": best["best_val_f1_macro"], **{k: float(v) for k, v in val_scores.items()}}, f, indent=2)

    from depressor.utils.checkpointing import save_checkpoint
    save_checkpoint(
        args.out_dir,
        model_state=model.state_dict(),
        config={
            "task": "severity_multiclass",
            "class_names": class_names,
            "label_col": label_col,
            "backbone": args.backbone,
            "max_len": args.max_len,
        },
        tokenizer_name=args.backbone,
    )

if __name__ == "__main__":
    main()
