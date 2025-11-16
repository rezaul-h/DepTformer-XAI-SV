# src/depressor/models/heads.py
from __future__ import annotations
import torch
import torch.nn as nn


class DropoutProjectionHead(nn.Module):
    """
    Simple dropout + linear head.
    Works for both multi-label and multi-class; loss defined in the training loop.
    """
    def __init__(self, hidden_size: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.dropout(x))
