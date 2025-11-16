# src/depressor/efficiency/gpu.py
from __future__ import annotations
from typing import Any, Dict, List

try:
    import pynvml  # optional
    _NVML_OK = True
except Exception:
    pynvml = None
    _NVML_OK = False

def nvml_is_available() -> bool:
    return _NVML_OK

def _safe_nvml_init():
    if not _NVML_OK:
        return False
    try:
        pynvml.nvmlInit()
        return True
    except Exception:
        return False

def nvml_device_count() -> int:
    if not _safe_nvml_init():
        return 0
    try:
        n = pynvml.nvmlDeviceGetCount()
    except Exception:
        n = 0
    try:
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return int(n)

def nvml_snapshot() -> Dict[str, Any]:
    """
    Returns instantaneous GPU telemetry for all devices:
    {
      "gpus": [
        {"index": 0, "name": "...", "mem_used": int, "mem_total": int,
         "util": int, "power_w": float, "temp_c": int}
      ]
    }
    """
    out: Dict[str, Any] = {"gpus": []}
    if not _safe_nvml_init():
        return out
    try:
        n = pynvml.nvmlDeviceGetCount()
        for i in range(n):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h).decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            except Exception:
                util = None
            try:
                pwr = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            except Exception:
                pwr = None
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = None
            out["gpus"].append({
                "index": i, "name": name,
                "mem_used": int(mem.used), "mem_total": int(mem.total),
                "util": util, "power_w": pwr, "temp_c": temp,
            })
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return out

# src/depressor/efficiency/flops.py
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple

try:
    from thop import profile as thop_profile  # optional
    _THOP_OK = True
except Exception:
    thop_profile = None
    _THOP_OK = False

def flops_with_thop(model, inputs) -> Optional[Tuple[int, int]]:
    """
    Returns (macs, params) from THOP if available, else None.
    Note: THOP reports MACs; FLOPs ≈ 2 * MACs for many layers.
    """
    if not _THOP_OK:
        return None
    try:
        macs, params = thop_profile(model, inputs=inputs, verbose=False)
        return int(macs), int(params)
    except Exception:
        return None

def approx_transformer_flops(
    seq_len: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    vocab_size: int = 30522,
    ff_mult: float = 4.0,
) -> int:
    """
    Very rough closed-form FLOPs estimator for encoder-only Transformers.
    Reference shape: O(Layers * [Attn + FFN]) with Attn ~ 4*L*H^2 + 2*L^2*H and
    FFN ~ 8*L*H^2 (assuming GeLU + two matmuls with width 4H).
    Multiplied by 2 for forward+backward if you want training cost (do that outside).
    """
    L = seq_len
    H = hidden_size
    # Self-attention (per layer) ~ projections + scores + weighted sum
    attn = 4 * L * (H * H) + 2 * (L * L * H)
    # FFN (per layer) ~ two matmuls H->4H and 4H->H
    ffn = 2 * L * (H * (ff_mult * H))
    per_layer = attn + ffn
    total = int(num_layers * per_layer)
    return total

# src/depressor/efficiency/throughput.py
from __future__ import annotations
import time, math
from typing import Dict, Any, Optional
try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception:  # pragma: no cover
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None

from .profiler import (
    get_cuda_mem_bytes, get_cuda_peak_bytes, reset_cuda_peak,
    count_parameters, count_trainable_parameters,
)
from .flops import flops_with_thop

def _make_synthetic(batch_size: int, seq_len: int, vocab_id: int = 101, device="cuda"):
    if torch is None:
        raise RuntimeError("PyTorch not available")
    input_ids = torch.full((batch_size, seq_len), vocab_id, dtype=torch.long, device=device)
    attn = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": attn, "labels": torch.zeros(batch_size, dtype=torch.long, device=device)}

def bench_hf_model_inference(
    model_name: str,
    batch_size: int = 16,
    seq_len: int = 256,
    steps: int = 100,
    warmup: int = 10,
    dtype: str = "float32",
    device: str = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu",
    num_labels: int = 2,
) -> Dict[str, Any]:
    """
    Micro-benchmark for pure forward inference throughput/latency on a HF encoder classifier.
    Returns a dict with timing, mem, throughput, model size, optional MACs.
    """
    if torch is None:
        raise RuntimeError("PyTorch not available")
    if AutoModelForSequenceClassification is None:
        raise RuntimeError("transformers not available")

    torch.set_grad_enabled(False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    tok = AutoTokenizer.from_pretrained(model_name)
    model.to(device)

    if dtype == "float16" and device.startswith("cuda"):
        model = model.half()
    elif dtype == "bfloat16" and device.startswith("cuda"):
        model = model.to(dtype=torch.bfloat16)

    # report params
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)

    # synthetic batch
    batch = _make_synthetic(batch_size, seq_len, device=device)

    # Optional THOP MACs estimation on a single batch
    macs_params = flops_with_thop(model, inputs=(batch["input_ids"], batch["attention_mask"]))
    macs = macs_params[0] if macs_params else None

    # Warmup
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    for _ in range(max(1, warmup)):
        _ = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    # Measure
    reset_cuda_peak()
    t0 = time.perf_counter()
    tok_count = 0
    for _ in range(max(1, steps)):
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        tok_count += batch_size * seq_len
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Memory
    cuda_mem = get_cuda_mem_bytes()
    cuda_peak = get_cuda_peak_bytes()

    # Throughput
    examples_sec = (batch_size * steps) / elapsed
    tokens_sec = tok_count / elapsed
    latency_ms = 1000.0 * (elapsed / steps)

    return {
        "model_name": model_name,
        "device": device,
        "dtype": dtype,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "elapsed_sec": elapsed,
        "latency_ms": latency_ms,
        "examples_per_sec": examples_sec,
        "tokens_per_sec": tokens_sec,
        "cuda_mem_bytes": int(cuda_mem),
        "cuda_peak_bytes": int(cuda_peak),
        "params_total": int(total_params),
        "params_trainable": int(trainable_params),
        "macs_per_batch": int(macs) if macs is not None else None,
    }

# src/depressor/efficiency/report.py
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict

@dataclass
class EfficiencyReport:
    meta: Dict[str, Any]
    metrics: Dict[str, Any]

def save_report_json(path: str, report: EfficiencyReport):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": report.meta, "metrics": report.metrics}, f, indent=2)

def load_report_json(path: str) -> EfficiencyReport:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return EfficiencyReport(meta=obj.get("meta", {}), metrics=obj.get("metrics", {}))

def _fmt_bytes(n: int) -> str:
    if n is None: return "n/a"
    step = 1024.0
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < step:
            return f"{n:.1f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= step
    return f"{n:.2f} PB"

def summarize_cli_dict(d: Dict[str, Any]) -> str:
    # Pretty 1-line-ish summary for console logs
    parts = []
    for k in ["model_name", "device", "dtype", "batch_size", "seq_len"]:
        if k in d: parts.append(f"{k}={d[k]}")
    for k in ["examples_per_sec", "tokens_per_sec", "latency_ms"]:
        if k in d and d[k] is not None:
            parts.append(f"{k}={d[k]:.2f}")
    if "cuda_peak_bytes" in d and d["cuda_peak_bytes"] is not None:
        parts.append(f"cuda_peak={_fmt_bytes(d['cuda_peak_bytes'])}")
    if "params_total" in d:
        parts.append(f"params={d['params_total']:,}")
    return " | ".join(parts)


