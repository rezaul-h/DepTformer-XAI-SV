# src/depressor/xai/shap_explainer.py
from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np

SKIP_MSG = (
    "SHAP provider requires the 'shap' package.\n"
    "Install with:\n"
    "    pip install shap\n"
    "Note: KernelExplainer can be slow on long texts; keep inputs short."
)

class ShapTextAttributor:
    """
    SHAP KernelExplainer wrapper using a bag-of-words tokenization provided by the predictor.
    This is intentionally simple to avoid heavy dependencies; it approximates token effects.

    predictor must expose:
      - tokenize(text) -> List[str]
      - detokenize(List[str]) -> str
      - predict_proba([str], task=...) -> np.ndarray [B, C] or [B, C_multi]
    """
    def __init__(self, predictor, nsamples="auto", link="identity"):
        try:
            import shap  # noqa: F401
            self._shap = __import__("shap")
        except Exception as e:
            raise ImportError(SKIP_MSG) from e

        self.predictor = predictor
        self.nsamples = nsamples
        self.link = link

    def _model_f(self, texts: List[str], task: str):
        P = self.predictor.predict_proba(texts, task=task)  # [B, C]
        return P

    def explain(self, text: str, task: str, class_index: Optional[int] = None) -> Dict[str, Any]:
        tokens = self.predictor.tokenize(text)
        if len(tokens) == 0:
            return {"tokens": [], "attr": [], "proba": [], "pred_idx": None, "meta": {"empty": True}}

        # Build a masker: present/absent tokens with placeholders
        class FakeMasker:
            def __init__(self, tokens, pad=""):
                self.tokens = tokens
                self.pad = pad
            def __call__(self, mask: np.ndarray):
                # mask shape [B, T], 1=keep token, 0=mask
                outs = []
                for row in mask:
                    kept = [t if m == 1 else self.pad for t, m in zip(self.tokens, row)]
                    outs.append(" ".join(kept))
                return np.array(outs, dtype=object)

        masker = FakeMasker(tokens, pad="[MASK]")

        # Predictor wrapper for SHAP: returns probs for chosen class or full matrix
        def f(masked_texts_arr: np.ndarray):
            texts = masked_texts_arr.tolist()
            proba = self._model_f(texts, task=task)  # [B, C]
            if class_index is None:
                idx = int(np.argmax(proba[0]))
            else:
                idx = int(class_index)
            return proba[:, idx:idx+1]

        explainer = self._shap.KernelExplainer(f, masker)
        values = explainer.shap_values(np.ones((1, len(tokens))), nsamples=self.nsamples, l1_reg="num_features(10)", silent=True)
        # values shape: [1, T]
        shap_vals = np.asarray(values).reshape(-1)

        # Get full probs and prediction
        proba = self.predictor.predict_proba([text], task=task)[0]
        pred_idx = int(np.argmax(proba))

        return {
            "tokens": tokens,
            "attr": shap_vals.tolist(),
            "proba": proba.tolist(),
            "pred_idx": pred_idx,
            "meta": {"provider_impl": "shap.KernelExplainer", "class_index": class_index},
        }
