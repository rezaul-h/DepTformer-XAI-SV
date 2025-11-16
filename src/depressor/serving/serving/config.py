# src/depressor/serving/config.py
from __future__ import annotations
import json, os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

@dataclass
class EnsembleSpec:
    model_paths: List[str] = field(default_factory=list)   # directories usable by HF .from_pretrained
    weights: List[float] = field(default_factory=list)     # same length as model_paths

@dataclass
class TaskSpec:
    # Either a single model_path or an ensemble spec
    model_path: Optional[str] = None
    ensemble: Optional[EnsembleSpec] = None
    labels_path: Optional[str] = None           # JSON list of label names
    thresholds_path: Optional[str] = None       # JSON dict name->float (emotion)
    max_length: int = 256

@dataclass
class ServingConfig:
    device: str = "cuda"
    dtype: str = "float32"          # float32 | float16 | bfloat16
    emotion: TaskSpec = field(default_factory=TaskSpec)
    severity: TaskSpec = field(default_factory=TaskSpec)

def _read_json_if(path: Optional[str]):
    if not path: return None
    if not os.path.exists(path): return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _ensemble_from_env(prefix: str) -> Optional[EnsembleSpec]:
    paths = os.getenv(f"{prefix}_MODEL_PATHS")
    weights = os.getenv(f"{prefix}_WEIGHTS")
    if not paths:
        return None
    mp = [p.strip() for p in paths.split(",") if p.strip()]
    if weights:
        ws = [float(x) for x in weights.split(",")]
    else:
        ws = [1.0] * len(mp)
    if len(ws) != len(mp):
        raise ValueError(f"{prefix}_WEIGHTS must match number of model paths")
    return EnsembleSpec(model_paths=mp, weights=ws)

def load_serving_config() -> ServingConfig:
    device = os.getenv("SERVE_DEVICE", "cuda" if os.getenv("CUDA_VISIBLE_DEVICES", "") != "" else "cpu")
    dtype = os.getenv("SERVE_DTYPE", "float32")

    # Emotion task
    emo_model_path = os.getenv("SERVE_MODEL_EMOTION")
    emo_labels_path = os.getenv("SERVE_LABELS_EMOTION")
    emo_thresholds_path = os.getenv("SERVE_THRESHOLDS_EMOTION")
    emo_ensemble = _ensemble_from_env("SERVE_ENSEMBLE_EMOTION")
    emo_max_len = int(os.getenv("SERVE_MAXLEN_EMOTION", "256"))

    # Severity task
    sev_model_path = os.getenv("SERVE_MODEL_SEVERITY")
    sev_labels_path = os.getenv("SERVE_LABELS_SEVERITY")
    sev_ensemble = _ensemble_from_env("SERVE_ENSEMBLE_SEVERITY")
    sev_max_len = int(os.getenv("SERVE_MAXLEN_SEVERITY", "256"))

    return ServingConfig(
        device=device, dtype=dtype,
        emotion=TaskSpec(
            model_path=emo_model_path, ensemble=emo_ensemble,
            labels_path=emo_labels_path, thresholds_path=emo_thresholds_path,
            max_length=emo_max_len,
        ),
        severity=TaskSpec(
            model_path=sev_model_path, ensemble=sev_ensemble,
            labels_path=sev_labels_path, thresholds_path=None,
            max_length=sev_max_len,
        ),
    )


# src/depressor/serving/common.py
from __future__ import annotations
import json, os
from typing import List, Dict, Any, Optional

try:
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except Exception:  # pragma: no cover
    torch = None
    F = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None

from .config import ServingConfig, load_serving_config, EnsembleSpec, TaskSpec

def _to_dtype_module(dtype: str):
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    return torch.float32

def _load_labels(path: Optional[str]) -> Optional[List[str]]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return list(json.load(f))

def _load_thresholds(path: Optional[str]) -> Optional[Dict[str, float]]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
        return {str(k): float(v) for k, v in obj.items()}

class _HFClassifier:
    """Wrap a single HF sequence classifier dir for easy batch predict."""
    def __init__(self, model_dir: str, device: str, dtype: str, max_length: int):
        if torch is None:
            raise RuntimeError("PyTorch not available")
        self.device = device
        self.dtype = dtype
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(device)
        if dtype == "float16" and device.startswith("cuda"):
            self.model = self.model.half()
        elif dtype == "bfloat16" and device.startswith("cuda"):
            self.model = self.model.to(dtype=torch.bfloat16)
        self.model.eval()

    @torch.inference_mode()
    def logits(self, texts: List[str]) -> torch.Tensor:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        return out.logits

class _WeightedEnsemble:
    """Weighted sum of child model logits."""
    def __init__(self, spec: EnsembleSpec, device: str, dtype: str, max_length: int):
        self.models = [_HFClassifier(md, device, dtype, max_length) for md in spec.model_paths]
        self.weights = torch.tensor(spec.weights, dtype=torch.float32, device=device)
        self.device = device

    @torch.inference_mode()
    def logits(self, texts: List[str]) -> torch.Tensor:
        child_logits = [m.logits(texts).to(self.device) for m in self.models]
        # All same shape; weighted sum
        stacked = torch.stack(child_logits, dim=0)                  # [M, B, C]
        w = self.weights.view(-1, 1, 1)                             # [M,1,1]
        return torch.sum(stacked * w, dim=0) / torch.sum(w)

def _build_task(task: TaskSpec, device: str, dtype: str):
    if task.ensemble and task.ensemble.model_paths:
        return _WeightedEnsemble(task.ensemble, device, dtype, task.max_length)
    if not task.model_path:
        raise ValueError("Neither model_path nor ensemble specified for task.")
    return _HFClassifier(task.model_path, device, dtype, task.max_length)

class PredictorHub:
    """
    Loads emotion (multi-label) and severity (multi-class) heads,
    with labels & thresholds if provided.
    """
    def __init__(self, cfg: Optional[ServingConfig] = None):
        if cfg is None:
            cfg = load_serving_config()
        if torch is None:
            raise RuntimeError("PyTorch not available")

        self.cfg = cfg
        self.device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.dtype = cfg.dtype

        # Build tasks
        self.emotion_head = _build_task(cfg.emotion, self.device, self.dtype)
        self.severity_head = _build_task(cfg.severity, self.device, self.dtype)

        # Labels
        self.emotion_labels = _load_labels(cfg.emotion.labels_path) or []
        self.severity_labels = _load_labels(cfg.severity.labels_path) or []

        # Thresholds for multi-label
        self.thresholds = _load_thresholds(cfg.emotion.thresholds_path) or {}
        # If per-class not provided, default to 0.5 everywhere
        self.default_threshold = float(os.getenv("SERVE_DEFAULT_THRESHOLD", "0.5"))

    @torch.inference_mode()
    def predict(self, texts: List[str]) -> Dict[str, Any]:
        # Emotion
        emo_logits = self.emotion_head.logits(texts)
        emo_probs = torch.sigmoid(emo_logits)  # [B, C_e]
        emo_probs_list = emo_probs.detach().cpu().tolist()

        # Severity
        sev_logits = self.severity_head.logits(texts)
        sev_probs = F.softmax(sev_logits, dim=-1)  # [B, C_s]
        sev_probs_list = sev_probs.detach().cpu().tolist()

        # Format outputs
        out = []
        for i in range(len(texts)):
            emo_dict = self._format_multilabel(emo_probs_list[i], self.emotion_labels)
            sev_dict = self._format_multiclass(sev_probs_list[i], self.severity_labels)
            out.append({"emotion": emo_dict, "severity": sev_dict})
        return {"predictions": out}

    def _format_multilabel(self, probs: List[float], labels: List[str]) -> Dict[str, Any]:
        emo = []
        for idx, p in enumerate(probs):
            name = labels[idx] if idx < len(labels) else f"label_{idx}"
            tau = self.thresholds.get(name, self.default_threshold)
            emo.append({"label": name, "prob": float(p), "active": bool(p >= tau), "threshold": tau})
        return {"labels": emo}

    def _format_multiclass(self, probs: List[float], labels: List[str]) -> Dict[str, Any]:
        if not probs:
            return {"labels": [], "top": None}
        top_idx = int(max(range(len(probs)), key=lambda k: probs[k]))
        top_label = labels[top_idx] if top_idx < len(labels) else f"label_{top_idx}"
        lab = []
        for i, p in enumerate(probs):
            name = labels[i] if i < len(labels) else f"label_{i}"
            lab.append({"label": name, "prob": float(p)})
        return {"labels": lab, "top": {"label": top_label, "prob": float(probs[top_idx])}}

    def explain(self, text: str, task: str = "emotion", top_k: int = 10) -> Dict[str, Any]:
        """
        Optional XAI: tries to import LIME explainer from Phase 7.
        Falls back to tokenizer n-gram highlight if not available.
        """
        try:
            from depressor.xai.lime_explain import explain_text_lime  # Phase 7
            labels = self.emotion_labels if task == "emotion" else self.severity_labels
            res = explain_text_lime(
                text=text,
                model_logits_fn=(self.emotion_head.logits if task == "emotion" else self.severity_head.logits),
                tokenizer=(self.emotion_head.tokenizer if task == "emotion" else self.severity_head.tokenizer),
                max_length=(self.cfg.emotion.max_length if task == "emotion" else self.cfg.severity.max_length),
                labels=labels,
                is_multilabel=(task == "emotion"),
                top_k=top_k,
                device=self.device,
            )
            return {"method": "lime", **res}
        except Exception:
            # Lightweight fallback: return tokens so client can still render something
            tok = (self.emotion_head.tokenizer if task == "emotion" else self.severity_head.tokenizer)
            pieces = tok.tokenize(text)[:top_k]
            return {"method": "fallback_tokens", "tokens": pieces, "weights": [1.0] * len(pieces)}

# src/depressor/serving/schemas.py
from __future__ import annotations
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class PredictItem(BaseModel):
    text: str = Field(..., description="Input text")

class PredictRequest(BaseModel):
    items: List[PredictItem]

class EmotionLabelOut(BaseModel):
    label: str
    prob: float
    active: bool
    threshold: float

class EmotionOut(BaseModel):
    labels: List[EmotionLabelOut]

class SeverityLabelOut(BaseModel):
    label: str
    prob: float

class SeverityTopOut(BaseModel):
    label: str
    prob: float

class SeverityOut(BaseModel):
    labels: List[SeverityLabelOut]
    top: Optional[SeverityTopOut]

class PredictionOut(BaseModel):
    emotion: EmotionOut
    severity: SeverityOut

class PredictResponse(BaseModel):
    predictions: List[PredictionOut]

class ExplainRequest(BaseModel):
    text: str
    task: str = Field("emotion", regex="^(emotion|severity)$")
    top_k: int = 10

class ExplainResponse(BaseModel):
    method: str
    # Free-form payload depending on explainer
    tokens: Optional[List[str]] = None
    weights: Optional[List[float]] = None
    details: Optional[Dict[str, Any]] = None

class HealthResponse(BaseModel):
    status: str
    device: str
    dtype: str
    emotion_labels: List[str]
    severity_labels: List[str]
