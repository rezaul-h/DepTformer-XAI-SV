# src/depressor/models/wrappers.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional, Dict, Any
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel
from .heads import DropoutProjectionHead

TaskKind = Literal["emotion_multilabel", "severity_multiclass"]

@dataclass
class ModelSpec:
    name_or_path: str
    num_labels: int
    dropout: float = 0.3
    task: TaskKind = "emotion_multilabel"

class TransformerClassifier(nn.Module):
    """
    Generic encoder + pooled CLS → projection head.
    """
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        cfg = AutoConfig.from_pretrained(spec.name_or_path, num_labels=spec.num_labels)
        self.encoder = AutoModel.from_pretrained(spec.name_or_path, config=cfg)
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "d_model", None)
        if hidden is None:
            raise ValueError("Cannot infer hidden size from config")
        self.head = DropoutProjectionHead(hidden, spec.num_labels, spec.dropout)
        self.task = spec.task

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids if "token_type_ids" in self.encoder.forward.__code__.co_varnames else None,
        )
        # Use CLS pooling if available; otherwise mean-pool last hidden state
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            last_hidden = outputs.last_hidden_state  # [B, T, H]
            mask = (attention_mask.unsqueeze(-1).float() if attention_mask is not None else None)
            if mask is None:
                pooled = last_hidden[:, 0]  # fallback
            else:
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.head(pooled)
        return logits

    @torch.no_grad()
    def predict_proba(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.eval()
        logits = self(**batch)
        if self.spec.task == "emotion_multilabel":
            return torch.sigmoid(logits)
        else:
            return torch.softmax(logits, dim=-1)
