# src/depressor/config.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Dict, Any


# ---- Project paths ---------------------------------------------------------
@dataclass
class Paths:
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    proc_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)

    def __post_init__(self):
        self.data_dir = self.repo_root / "data"
        self.raw_dir = self.data_dir / "raw"
        self.proc_dir = self.data_dir / "processed"
        self.artifacts_dir = self.repo_root / "artifacts"
        self.logs_dir = self.repo_root / "logs"
        for p in [self.data_dir, self.raw_dir, self.proc_dir, self.artifacts_dir, self.logs_dir]:
            p.mkdir(parents=True, exist_ok=True)


# ---- Global training/search configuration (Phase 1 exposes ranges only) ----
WarmupPolicy = Literal["linear", "cosine"]

@dataclass
class SearchSpace:
    optimizer: List[Literal["Adam", "AdamW"]] = field(default_factory=lambda: ["Adam", "AdamW"])
    lr: List[float] = field(default_factory=lambda: [1e-5, 2e-5, 3e-5, 5e-5])
    schedule: List[WarmupPolicy] = field(default_factory=lambda: ["linear", "cosine"])
    warmup_pct: List[int] = field(default_factory=lambda: [0, 10, 20])
    batch_size: List[int] = field(default_factory=lambda: [8, 16, 32])
    max_epochs: List[int] = field(default_factory=lambda: [10, 20, 50])
    early_stop_patience: List[int] = field(default_factory=lambda: [2, 3, 5])
    dropout: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    weight_decay: List[float] = field(default_factory=lambda: [0.0, 0.01, 0.05])
    grad_clip: List[float] = field(default_factory=lambda: [float("inf"), 1.0])
    max_seq_len: List[int] = field(default_factory=lambda: [128, 256, 384])

    # Task-specific
    threshold_grid: List[float] = field(default_factory=lambda: [round(x, 2) for x in frange(0.30, 0.70, 0.05)])
    search_budget_trials: int = 12


def frange(start: float, stop: float, step: float):
    v = start
    while v <= stop + 1e-12:
        yield v
        v += step


# A tiny registry for label spaces
@dataclass
class LabelSpace:
    # Emotion multi-label (8 labels)
    emotions: List[str] = field(default_factory=lambda: [
        "anger", "cognitive_dysfunction", "emptiness", "hopelessness",
        "loneliness", "sadness", "suicidal_intent", "worthlessness"
    ])
    # Severity multi-class (4 labels)
    severities: List[str] = field(default_factory=lambda: [
        "minimal", "mild", "moderate", "severe"
    ])


@dataclass
class ProjectConfig:
    paths: Paths = field(default_factory=Paths)
    search: SearchSpace = field(default_factory=SearchSpace)
    labels: LabelSpace = field(default_factory=LabelSpace)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paths": {
                "repo_root": str(self.paths.repo_root),
                "data_dir": str(self.paths.data_dir),
                "raw_dir": str(self.paths.raw_dir),
                "proc_dir": str(self.paths.proc_dir),
                "artifacts_dir": str(self.paths.artifacts_dir),
                "logs_dir": str(self.paths.logs_dir),
            },
            "search": self.search.__dict__,
            "labels": {
                "emotions": self.labels.emotions,
                "severities": self.labels.severities,
            },
            "seed": self.seed,
        }
