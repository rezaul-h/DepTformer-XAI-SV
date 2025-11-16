# src/depressor/inference/predictor.py
from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import os
import numpy as np
import torch

from ..models.wrappers import ModelSpec, TransformerClassifier
from ..models.tokenization import TokenizerSpec, load_tokenizer
from ..utils.checkpointing import load_checkpoint
from ..ensemble.blend_search import blend_probabilities
from ..search.thresholds import apply_thresholds
from ..xai.lime_explainer import explain_multiclass_text, explain_multilabel_text


class InferenceError(Exception):
    pass


class Predictor:
    """
    Supports:
      - Single checkpoint (multi-label or multi-class)
      - Ensemble blending with provided weights (or uniform if absent)
      - Per-class thresholds for multi-label when available
      - LIME explanations (optional; requires lime)
    """

    def __init__(
        self,
        ckpt_dirs: List[str],
        device: Optional[str] = None,
        max_length: int = 256,
    ):
        if not ckpt_dirs:
            raise InferenceError("At least one checkpoint directory is required.")
        self.ckpt_dirs = ckpt_dirs
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length

        # Load all checkpoints
        self.models: List[TransformerClassifier] = []
        self.class_names: List[str] = []
        self.task: str = ""
        self.backbone: str = ""
        self.tokenizer_name: str = ""
        self.thresholds: Optional[np.ndarray] = None
        self.blend_weights: Optional[np.ndarray] = None

        self._load_all()

    # ---------- private ----------

    def _load_single(self, ckpt_dir: str):
        state, cfg, tok_name, thresholds, weights = load_checkpoint(ckpt_dir, map_location=str(self.device))
        spec = ModelSpec(
            name_or_path=cfg["backbone"],
            num_labels=len(cfg["class_names"]),
            dropout=0.3,
            task=cfg["task"],
        )
        model = TransformerClassifier(spec)
        model.load_state_dict(state, strict=True)
        model.eval().to(self.device)
        return {
            "model": model,
            "cfg": cfg,
            "tokenizer_name": tok_name,
            "thresholds": thresholds,
            "weights": weights,
        }

    def _load_all(self):
        loaded = [self._load_single(d) for d in self.ckpt_dirs]

        # Validate homogeneity across checkpoints
        cfg0 = loaded[0]["cfg"]
        self.class_names = cfg0["class_names"]
        self.task = cfg0["task"]
        self.backbone = cfg0["backbone"]
        self.tokenizer_name = loaded[0]["tokenizer_name"]
        for i, it in enumerate(loaded):
            if it["cfg"]["class_names"] != self.class_names:
                raise InferenceError(f"Class names mismatch between checkpoints (index {i}).")
            if it["cfg"]["task"] != self.task:
                raise InferenceError(f"Task mismatch between checkpoints (index {i}).")
            if it["tokenizer_name"] != self.tokenizer_name:
                # Tokenizers should match; if not, prefer the first but warn.
                pass

        self.models = [it["model"] for it in loaded]

        # thresholds: keep if single model or present in first (for multi-label)
        # If an explicit thresholds.npy exists in the *ensemble* directory, pass it via `set_thresholds`.
        if self.task == "emotion_multilabel":
            self.thresholds = loaded[0]["thresholds"]

        # blend weights: try to find weights.npy in a parent or same directories
        # By default, if multiple models and no weights, we'll use uniform blending.
        # Users may call `set_blend_weights(np.load(path))`.
        w_first = loaded[0]["weights"]
        if w_first is not None and len(self.models) > 1:
            self.blend_weights = w_first

        # Tokenizer
        self.tokenizer = load_tokenizer(TokenizerSpec(name_or_path=self.tokenizer_name, max_length=self.max_length))

    # ---------- configuration setters ----------

    def set_thresholds(self, thresholds: np.ndarray):
        """Set per-class thresholds for multi-label."""
        if self.task != "emotion_multilabel":
            raise InferenceError("Thresholds apply only to multi-label (emotion) task.")
        if thresholds.shape[0] != len(self.class_names):
            raise InferenceError("Thresholds dimension mismatch.")
        self.thresholds = thresholds.astype(float)

    def set_blend_weights(self, weights: np.ndarray):
        """Set blend weights for ensembles. Will be normalized internally."""
        if len(self.models) < 2:
            raise InferenceError("Blend weights require an ensemble of 2+ models.")
        self.blend_weights = weights.astype(float)

    # ---------- core inference ----------

    def _predict_proba_batch(self, texts: List[str]) -> np.ndarray:
        """
        Returns probs: [N, C]
        Multi-label: sigmoid outputs; Multi-class: softmax outputs
        """
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        for k in enc:
            enc[k] = enc[k].to(self.device)

        with torch.no_grad():
            probs_list = []
            for m in self.models:
                logits = m(**enc)
                if self.task == "emotion_multilabel":
                    probs = torch.sigmoid(logits)
                else:
                    probs = torch.softmax(logits, dim=-1)
                probs_list.append(probs.detach().cpu().numpy())

        if len(probs_list) == 1:
            return probs_list[0]
        # ensemble
        if self.blend_weights is None:
            w = np.ones(len(probs_list), dtype=float) / float(len(probs_list))
        else:
            w = self.blend_weights
        return blend_probabilities(probs_list, w)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        return self._predict_proba_batch(texts)

    def predict(self, texts: List[str]) -> Dict[str, Any]:
        """
        Returns:
          {
            "task": "...",
            "class_names": [...],
            "predictions": [
              { "proba": [...], "labels": [0/1...] or "label": "..." },
              ...
            ]
          }
        """
        probs = self._predict_proba_batch(texts)
        out: List[Dict[str, Any]] = []

        if self.task == "emotion_multilabel":
            tau = self.thresholds if self.thresholds is not None else np.full(len(self.class_names), 0.5)
            labels_bin = apply_thresholds(probs, tau)
            for i in range(len(texts)):
                on_idxs = np.where(labels_bin[i] == 1)[0].tolist()
                on_names = [self.class_names[j] for j in on_idxs]
                out.append({
                    "proba": probs[i].tolist(),
                    "labels_binary": labels_bin[i].astype(int).tolist(),
                    "labels": on_names,
                })
        else:
            idx = probs.argmax(axis=1)
            for i in range(len(texts)):
                out.append({
                    "proba": probs[i].tolist(),
                    "label_idx": int(idx[i]),
                    "label": self.class_names[int(idx[i])],
                })

        return {
            "task": self.task,
            "class_names": self.class_names,
            "predictions": out,
        }

    # ---------- XAI ----------

    def explain(self, text: str, target_class: Optional[str] = None, num_features: int = 10, num_samples: int = 500):
        """
        LIME-based local explanation.
        For multi-label, `target_class` is required and must be a valid class name.
        """

        def predict_fn(batch: List[str]) -> np.ndarray:
            return self._predict_proba_batch(batch)

        if self.task == "emotion_multilabel":
            if target_class is None:
                raise InferenceError("target_class is required for multi-label explanations.")
            try:
                cidx = self.class_names.index(target_class)
            except ValueError:
                raise InferenceError(f"target_class must be one of {self.class_names}")
            return explain_multilabel_text(
                text=text,
                class_names=self.class_names,
                predict_proba_fn=predict_fn,
                target_class_index=cidx,
                num_features=num_features,
                num_samples=num_samples,
            )
        else:
            return explain_multiclass_text(
                text=text,
                class_names=self.class_names,
                predict_proba_fn=predict_fn,
                num_features=num_features,
                num_samples=num_samples,
            )
