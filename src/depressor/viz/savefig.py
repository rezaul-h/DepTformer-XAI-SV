# src/depressor/visuals/savefig.py
from __future__ import annotations
import os
import matplotlib.pyplot as plt

def savefig(path: str, tight: bool = True, bbox_inches: str | None = "tight"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        plt.tight_layout()
    plt.savefig(path, bbox_inches=bbox_inches)
    print(f"[saved] {path}")
