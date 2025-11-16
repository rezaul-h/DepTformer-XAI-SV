# src/depressor/utils/checkpointing.py
from __future__ import annotations
import os
import json
import numpy as np
import torch
from typing import Dict, Any, Optional

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_checkpoint(
    out_dir: str,
    model_state: Dict[str, Any],
    config: Dict[str, Any],
    tokenizer_name: str,
    thresholds: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
):
    _ensure_dir(out_dir)
    torch.save(model_state, os.path.join(out_dir, "pytorch_model.bin"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
        json.dump({"name_or_path": tokenizer_name}, f)
    if thresholds is not None:
        np.save(os.path.join(out_dir, "thresholds.npy"), thresholds)
    if weights is not None:
        np.save(os.path.join(out_dir, "blend_weights.npy"), weights)

def load_checkpoint(
    ckpt_dir: str,
    map_location: str = "cpu",
):
    state = torch.load(os.path.join(ckpt_dir, "pytorch_model.bin"), map_location=map_location)
    with open(os.path.join(ckpt_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    with open(os.path.join(ckpt_dir, "tokenizer.json"), "r") as f:
        tok = json.load(f)["name_or_path"]
    thr_path = os.path.join(ckpt_dir, "thresholds.npy")
    w_path = os.path.join(ckpt_dir, "blend_weights.npy")
    thresholds = np.load(thr_path) if os.path.exists(thr_path) else None
    weights = np.load(w_path) if os.path.exists(w_path) else None
    return state, cfg, tok, thresholds, weights
