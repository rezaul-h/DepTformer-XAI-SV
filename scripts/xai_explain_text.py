# scripts/xai_explain_text.py
from __future__ import annotations
import argparse, json, os
import numpy as np

from depressor.xai.runtime import XAIRuntime, XAIConfig
from depressor.xai.faithfulness import deletion_curve, deletion_auc
from depressor.xai.report import ExplanationRecord, ReportBuilder

# We expect your Phase-4 Predictor here:
from depressor.inference.predictor import Predictor  # must expose tokenize, predict_proba

def main():
    ap = argparse.ArgumentParser(description="Explain a single text with LIME/SHAP and produce JSON/HTML.")
    ap.add_argument("--text", required=True)
    ap.add_argument("--task", choices=["emotion_multilabel", "severity_multiclass"], required=True)
    ap.add_argument("--provider", choices=["lime","shap"], default="lime")
    ap.add_argument("--class_index", type=int, default=None, help="For multiclass explanation target.")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--json_out", default="runs/xai/explain.json")
    ap.add_argument("--html_out", default="runs/xai/explain.html")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.html_out), exist_ok=True)

    predictor = Predictor.load_default()  # implement in Phase-4; loads ensemble if available
    cfg = XAIConfig(provider=args.provider, top_k=args.top_k, class_index=args.class_index)
    xai = XAIRuntime(predictor, cfg)

    ex = xai.explain(args.text, task=args.task)

    # Faithfulness via deletion
    curve = deletion_curve(
        text=args.text,
        tokens=ex["tokens"],
        attributions=np.array(ex["attr"]),
        predictor=predictor,
        task=args.task,
        class_index=args.class_index,
        steps=10,
    )
    auc = deletion_auc(curve)

    rec = ExplanationRecord(
        text=args.text,
        task=args.task,
        tokens=ex["tokens"],
        attr=ex["attr"],
        proba=ex.get("proba", []),
        pred_idx=ex.get("pred_idx", None),
        provider=cfg.provider,
        meta=ex.get("meta", {}),
        faithfulness={"curve": curve, "auc": auc},
    )

    rb = ReportBuilder()
    rb.add(rec)
    rb.save(json_path=args.json_out, html_path=args.html_out, title="Single Explanation")

    print(json.dumps({"status":"ok", "auc": auc, "json": args.json_out, "html": args.html_out}, indent=2))

if __name__ == "__main__":
    main()
