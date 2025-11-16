# scripts/explain_sample.py
from __future__ import annotations
import argparse
import numpy as np
import torch

from depressor.utils.checkpointing import load_checkpoint
from depressor.models.wrappers import ModelSpec, TransformerClassifier
from depressor.models.tokenization import TokenizerSpec, load_tokenizer
from depressor.xai.lime_explainer import explain_multilabel_text, explain_multiclass_text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--target_class", default=None, help="Only for multilabel (class name)")
    ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()

    state, cfg, tok_name, thresholds, weights = load_checkpoint(args.ckpt)
    spec = ModelSpec(name_or_path=cfg["backbone"], num_labels=len(cfg["class_names"]), dropout=0.3, task=cfg["task"])
    model = TransformerClassifier(spec)
    model.load_state_dict(state, strict=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    tok = load_tokenizer(TokenizerSpec(name_or_path=tok_name, max_length=args.max_len))

    def predict_proba_texts(texts):
        import numpy as np
        all_probs = []
        with torch.no_grad():
            for t in texts:
                enc = tok([t], padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
                for k in enc: enc[k] = enc[k].to(device)
                logits = model(**enc)
                if cfg["task"] == "emotion_multilabel":
                    probs = torch.sigmoid(logits)
                else:
                    probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.detach().cpu().numpy()[0])
        return np.stack(all_probs, axis=0)

    if cfg["task"] == "emotion_multilabel":
        if args.target_class is None:
            raise SystemExit("--target_class required for multilabel")
        try:
            idx = cfg["class_names"].index(args.target_class)
        except ValueError:
            raise SystemExit(f"target class must be one of: {cfg['class_names']}")
        exp = explain_multilabel_text(args.text, cfg["class_names"], predict_proba_texts, target_class_index=idx)
    else:
        exp = explain_multiclass_text(args.text, cfg["class_names"], predict_proba_texts)

    # Pretty print
    print(f"Predicted class: {exp['class']} (score={exp['score']:.3f})")
    for tok, w in exp["weights"]:
        print(f"{tok:>20s}  {w:+.4f}")

if __name__ == "__main__":
    main()
