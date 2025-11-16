# scripts/profile_infer_hf.py
from __future__ import annotations
import argparse, json
from typing import List
from depressor.efficiency.throughput import bench_hf_model_inference
from depressor.efficiency.report import EfficiencyReport, save_report_json, summarize_cli_dict
from depressor.efficiency.gpu import nvml_snapshot, nvml_is_available

def main():
    ap = argparse.ArgumentParser(description="Inference micro-benchmark for HF models.")
    ap.add_argument("--models", nargs="+", required=True,
                    help="List of HF model ids, e.g. albert-base-v2 distilbert-base-uncased")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    ap.add_argument("--device", default=None, help="cpu or cuda; defaults to cuda if available")
    ap.add_argument("--num_labels", type=int, default=2)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    results = []
    for m in args.models:
        res = bench_hf_model_inference(
            model_name=m,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            steps=args.steps,
            warmup=args.warmup,
            dtype=args.dtype,
            device=(args.device or ("cuda" if nvml_is_available() else "cpu")),
            num_labels=args.num_labels,
        )
        print(summarize_cli_dict(res))
        results.append(res)

    meta = {
        "gpu_snapshot": nvml_snapshot() if nvml_is_available() else {},
        "args": vars(args),
    }
    report = EfficiencyReport(meta=meta, metrics={"runs": results})
    if args.out_json:
        save_report_json(args.out_json, report)

if __name__ == "__main__":
    main()
