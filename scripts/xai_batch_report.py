# scripts/xai_batch_report.py
from __future__ import annotations
import argparse, json, os
import numpy as np

from depressor.xai.runtime import XAIRuntime, XAIConfig
from depressor.xai.faithfulness import deletion_curve, deletion_auc
from depressor.xai.consistency import attribution_rank_corr, attribution_cosine
from depressor.xai.report import ExplanationRecord, ReportBuilder
from depressor.data.loader import load_jsonl  # from Phase-1 utilities
from depressor.inference.predictor import Predictor

def main():
    ap = argparse.ArgumentParser(description="Batch XAI report for a JSONL file with {'text':..., 'task':...}.")
    ap.add_argument("--jsonl", required=True, help="Each line: {'text': str, 'task': 'emotion_multilabel'|'severity_multiclass'}")
    ap.add_argument("--provider", choices=["lime","shap"], default="lime")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--json_out", default="runs/xai/batch.json")
    ap.add_argument("--html_out", default="runs/xai/batch.html")
    args = ap.parse_args()

    data = load_jsonl(args.jsonl)[: args.limit]
    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.html_out), exist_ok=True)

    predictor = Predictor.load_default()
    cfg = XAIConfig(provider=args.provider, top_k=args.top_k)
    xai = XAIRuntime(predictor, cfg)

    rb = ReportBuilder()
    for row in data:
        text = row["text"]
        task = row["task"]
        ex = xai.explain(text=text, task=task)

        # Faithfulness
        curve = deletion_curve(
            text=text,
            tokens=ex["tokens"],
            attributions=np.array(ex["attr"]),
            predictor=predictor,
            task=task,
            class_index=None,
            steps=10,
        )
        auc = deletion_auc(curve)

        # Consistency (quick self-check using a tiny char-perturb)
        text2 = text + " "  # harmless whitespace tweak
        ex2 = xai.explain(text=text2, task=task)  # re-run
        # align lengths by truncating to common token length
        L = min(len(ex["attr"]), len(ex2["attr"]))
        cons = {
            "rank_spearman": float(attribution_rank_corr(np.array(ex["attr"][:L]), np.array(ex2["attr"][:L]))),
            "cosine": float(attribution_cosine(np.array(ex["attr"][:L]), np.array(ex2["attr"][:L]))),
        }

        rec = ExplanationRecord(
            text=text,
            task=task,
            tokens=ex["tokens"],
            attr=ex["attr"],
            proba=ex.get("proba", []),
            pred_idx=ex.get("pred_idx", None),
            provider=cfg.provider,
            meta=ex.get("meta", {}),
            faithfulness={"curve": curve, "auc": auc},
            consistency=cons,
        )
        rb.add(rec)

    rb.save(json_path=args.json_out, html_path=args.html_out, title="Batch XAI Report")
    print(json.dumps({"status":"ok", "count": len(rb.to_list()), "json": args.json_out, "html": args.html_out}, indent=2))

if __name__ == "__main__":
    main()
