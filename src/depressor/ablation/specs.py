# src/depressor/ablation/specs.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

@dataclass
class AblationSpec:
    """
    A single ablation configuration.
    Fields map to toggles or overrides consumed by your train config.
    """
    name: str
    # Model toggles
    use_albert: Optional[bool] = None
    use_distilbert: Optional[bool] = None
    use_deberta: Optional[bool] = None
    use_xlm_roberta: Optional[bool] = None
    use_ensemble: Optional[bool] = None

    # Preprocessing toggles
    normalize_text: Optional[bool] = None
    remove_urls: Optional[bool] = None
    lower_case: Optional[bool] = None
    max_seq_len: Optional[int] = None

    # Optimization / regularization
    class_weights: Optional[bool] = None
    dropout: Optional[float] = None
    weight_decay: Optional[float] = None

    # Thresholding for multilabel
    per_class_thresholds: Optional[bool] = None
    global_threshold: Optional[float] = None

    # Explainability toggles (to check perf impact)
    enable_xai_hooks: Optional[bool] = None

    # Arbitrary overrides
    extra_overrides: Dict[str, Any] = field(default_factory=dict)

    def apply_overrides(self, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
        cfg = {**base_cfg}
        for k, v in asdict(self).items():
            if k in ("name", "extra_overrides") or v is None:
                continue
            # nest into config paths if present
            if k in cfg:
                cfg[k] = v
            else:
                # allow dotted paths in extra_overrides only
                pass
        # apply dotted overrides
        for k, v in self.extra_overrides.items():
            node = cfg
            parts = k.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        # label for bookkeeping
        cfg.setdefault("exp", {})["ablation_name"] = self.name
        return cfg

@dataclass
class AblationGrid:
    """
    A small curated set of common ablations you can run out-of-the-box.
    """
    def default_suite(self) -> List[AblationSpec]:
        return [
            AblationSpec(name="full_model"),  # baseline = no change
            AblationSpec(name="no_ensemble", use_ensemble=False),
            AblationSpec(name="single_albert", use_ensemble=False, use_albert=True,
                         use_distilbert=False, use_deberta=False, use_xlm_roberta=False),
            AblationSpec(name="single_distilbert", use_ensemble=False, use_albert=False,
                         use_distilbert=True, use_deberta=False, use_xlm_roberta=False),
            AblationSpec(name="no_class_weights", class_weights=False),
            AblationSpec(name="no_text_normalization", normalize_text=False),
            AblationSpec(name="shorter_context", max_seq_len=128),
            AblationSpec(name="longer_context", max_seq_len=384),
            AblationSpec(name="global_thresh_0.5", per_class_thresholds=False, global_threshold=0.5),
            AblationSpec(name="no_xai_hooks", enable_xai_hooks=False),
            AblationSpec(name="no_weight_decay", weight_decay=0.0),
            AblationSpec(name="low_dropout", dropout=0.1),
        ]
