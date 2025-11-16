# src/depressor/xai/lime_explainer.py
from __future__ import annotations
from typing import Callable, Dict, Any, List, Tuple, Optional
import importlib
import numpy as np
import re

LIME_IMPORT_ERR = (
    "The 'lime' package is required. Install with:\n"
    "  pip install lime"
)

def _require_lime():
    if importlib.util.find_spec("lime") is None:
        raise ImportError(LIME_IMPORT_ERR)
    # dynamic import to avoid hard dependency if users don't use XAI
    from lime.lime_text import LimeTextExplainer  # type: ignore
    return LimeTextExplainer

def _simple_tokenizer(txt: str) -> List[str]:
    # A whitespace-ish tokenizer that keeps basic punctuation as separate tokens
    return [t for t in re.findall(r"\w+|[^\w\s]", txt, re.UNICODE) if t.strip()]

def _as_contribs(exp, label: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Convert a LIME explanation to a list of token-weight pairs.
    label:
      - For multiclass: the selected label index
      - For multilabel: the single class index used
    """
    pairs = exp.as_list(label=label) if label is not None else exp.as_list()
    # LIME returns feature string and weight; feature strings are like 'word=token'
    contribs: List[Dict[str, Any]] = []
    for feat, w in pairs:
        # try to recover the token part
        # common formats: 'word=token' OR just 'token'
        token = feat.split("=", 1)[-1].strip()
        contribs.append({"token": token, "weight": float(w)})
    return contribs

def explain_multiclass_text(
    text: str,
    class_names: List[str],
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    num_features: int = 10,
    num_samples: int = 500,
    random_state: int = 42,
    tokenizer: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, Any]:
    """
    LIME explanation for multiclass classification (softmax).
    Returns dict with predicted label, probas, and token-level contributions.
    """
    LimeTextExplainer = _require_lime()
    tok = tokenizer or _simple_tokenizer

    explainer = LimeTextExplainer(
        class_names=class_names,
        split_expression=None,    # use custom tokenizer with bow=False below
        bow=False,                # keep positions to better align with transformer attribution
        random_state=random_state,
    )

    # Run model once to get the predicted label
    probs = predict_proba_fn([text])[0]  # [C]
    pred_idx = int(np.argmax(probs))
    pred_name = class_names[pred_idx]

    exp = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba_fn,
        num_features=num_features,
        num_samples=num_samples,
    )

    contributions = _as_contribs(exp, label=pred_idx)
    return {
        "task": "severity_multiclass",
        "text": text,
        "predicted": {"index": pred_idx, "label": pred_name, "proba": float(probs[pred_idx])},
        "proba": probs.tolist(),
        "class_names": class_names,
        "contributions": contributions,
        "meta": {
            "num_features": num_features,
            "num_samples": num_samples,
            "random_state": random_state,
        },
    }

def explain_multilabel_text(
    text: str,
    class_names: List[str],
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    target_class_index: int,
    num_features: int = 10,
    num_samples: int = 500,
    random_state: int = 42,
    tokenizer: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, Any]:
    """
    LIME explanation for a single class in multi-label (sigmoid) setting.
    You must provide the target class index.
    """
    LimeTextExplainer = _require_lime()
    tok = tokenizer or _simple_tokenizer

    explainer = LimeTextExplainer(
        class_names=class_names,
        split_expression=None,
        bow=False,
        random_state=random_state,
    )

    probs = predict_proba_fn([text])[0]  # [C]
    cls_idx = int(target_class_index)
    cls_name = class_names[cls_idx]
    cls_prob = float(probs[cls_idx])

    # Important: We still pass classifier that returns all classes; we just read the target label
    exp = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=[cls_idx],
    )

    contributions = _as_contribs(exp, label=cls_idx)
    return {
        "task": "emotion_multilabel",
        "text": text,
        "target_class": {"index": cls_idx, "label": cls_name, "proba": cls_prob},
        "proba": probs.tolist(),
        "class_names": class_names,
        "contributions": contributions,
        "meta": {
            "num_features": num_features,
            "num_samples": num_samples,
            "random_state": random_state,
        },
    }
