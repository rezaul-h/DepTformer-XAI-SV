# src/depressor/xai/stability.py
from __future__ import annotations
from typing import List, Dict, Any, Callable, Optional, Tuple
import itertools
import numpy as np
from .lime_explainer import explain_multiclass_text, explain_multilabel_text

def _topk_tokens(contribs: List[Dict[str, Any]], k: int) -> List[str]:
    # sort by |weight| desc
    ordered = sorted(contribs, key=lambda c: abs(float(c["weight"])), reverse=True)
    return [c["token"] for c in ordered[:k]]

def _rank_vector(tokens: List[str], universe: List[str]) -> np.ndarray:
    # produce rank indices; lower rank = more important
    ranks = np.full(len(universe), fill_value=len(universe), dtype=float)
    token_to_rank = {t: i for i, t in enumerate(tokens)}  # 0..k-1
    for j, u in enumerate(universe):
        if u in token_to_rank:
            ranks[j] = token_to_rank[u]
    return ranks

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    # simple Spearman via Pearson on ranked vectors (already ranks)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = np.linalg.norm(xm) * np.linalg.norm(ym)
    if denom == 0:
        return 0.0
    return float(np.dot(xm, ym) / denom)

def run_lime_many(
    *,
    task: str,
    text: str,
    class_names: List[str],
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    seeds: List[int],
    num_features: int = 10,
    num_samples: int = 500,
    target_class_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Compute multiple LIME explanations over different random seeds.
    task: "severity_multiclass" | "emotion_multilabel"
    """
    exps: List[Dict[str, Any]] = []
    for rs in seeds:
        if task == "emotion_multilabel":
            if target_class_index is None:
                raise ValueError("target_class_index required for multi-label stability runs.")
            e = explain_multilabel_text(
                text=text,
                class_names=class_names,
                predict_proba_fn=predict_proba_fn,
                target_class_index=target_class_index,
                num_features=num_features,
                num_samples=num_samples,
                random_state=rs,
            )
        else:
            e = explain_multiclass_text(
                text=text,
                class_names=class_names,
                predict_proba_fn=predict_proba_fn,
                num_features=num_features,
                num_samples=num_samples,
                random_state=rs,
            )
        exps.append(e)
    return exps

def stability_report(
    explanations: List[Dict[str, Any]],
    topk_list: List[int] = [5, 10],
) -> Dict[str, Any]:
    """
    Pairwise stability across multiple explanations.
    Metrics:
      - Jaccard@k for token sets
      - Spearman@k on implicit ranks (based on |weight|)
    """
    if len(explanations) < 2:
        raise ValueError("Need >=2 explanations to compute stability.")

    # Build universe of tokens across all runs (for ranking vectors)
    contrib_sets = [exp["contributions"] for exp in explanations]
    token_universe = sorted(set(t["token"] for contrib in contrib_sets for t in contrib))

    out: Dict[str, Any] = {"pairwise": [], "summary": {}}

    # prepare per-run ordered token lists by abs weight
    ordered_tokens = [
        [c["token"] for c in sorted(exp["contributions"], key=lambda c: abs(float(c["weight"])), reverse=True)]
        for exp in explanations
    ]

    for (i, j) in itertools.combinations(range(len(explanations)), 2):
        pair_res = {"i": i, "j": j, "jaccard": {}, "spearman": {}}
        for k in topk_list:
            top_i = set(ordered_tokens[i][:k])
            top_j = set(ordered_tokens[j][:k])
            inter = len(top_i & top_j)
            union = len(top_i | top_j) or 1
            jacc = inter / union

            # Spearman on rank vectors limited to union of top-k tokens
            uni_k = sorted(top_i | top_j)
            r_i = _rank_vector(ordered_tokens[i], uni_k)
            r_j = _rank_vector(ordered_tokens[j], uni_k)
            rho = _spearman(r_i, r_j)

            pair_res["jaccard"][k] = jacc
            pair_res["spearman"][k] = rho
        out["pairwise"].append(pair_res)

    # Aggregate summary
    for k in topk_list:
        jaccs = [p["jaccard"][k] for p in out["pairwise"]]
        rhos = [p["spearman"][k] for p in out["pairwise"]]
        out["summary"][f"mean_jaccard@{k}"] = float(np.mean(jaccs))
        out["summary"][f"mean_spearman@{k}"] = float(np.mean(rhos))
    out["summary"]["runs"] = len(explanations)
    return out
