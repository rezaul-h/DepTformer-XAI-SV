# src/depressor/xai/deletion_curve.py
from __future__ import annotations
from typing import List, Dict, Any, Callable, Optional
import numpy as np
import re

def _tokenize(txt: str) -> List[str]:
    return [t for t in re.findall(r"\w+|[^\w\s]", txt, re.UNICODE) if t.strip()]

def _reconstruct(tokens: List[str]) -> str:
    # Rebuild string with spaces between word tokens; keep punctuation attached in a light way
    out = []
    for i, t in enumerate(tokens):
        if i > 0 and re.match(r"\w", t) and re.match(r"\w", tokens[i-1]):
            out.append(" ")
        out.append(t)
    return "".join(out)

def _rank_tokens_by_importance(tokens: List[str], contributions: List[Dict[str, Any]]) -> List[int]:
    """
    Map contribution tokens to positions in the token list.
    We rank token positions by |weight|, prioritizing earliest unmatched occurrence for repeated tokens.
    """
    # Build list of (token, weight)
    pairs = [(c["token"], float(c["weight"])) for c in contributions]
    # Convert to rank order by absolute weight desc
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    # Track used positions to avoid removing the same token index more than once
    used = set()
    ranked_positions: List[int] = []

    for tok, _w in pairs:
        # Find next occurrence position not yet used
        for i, t in enumerate(tokens):
            if i in used:
                continue
            if t == tok:
                used.add(i)
                ranked_positions.append(i)
                break
        # If not found, skip silently (LIME feature names sometimes don't align exactly)

    return ranked_positions

def deletion_curve(
    text: str,
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    class_index: int,
    contributions: List[Dict[str, Any]],
    steps: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Faithfulness by deletion: iteratively remove most 'important' tokens and measure class prob drop.
    Args:
      text: original input
      predict_proba_fn: model probability function -> [[C]]
      class_index: class to track probability for (target in multilabel, or predicted in multiclass)
      contributions: [{"token": str, "weight": float}, ...] importance list (e.g., from LIME)
      steps: number of deletion steps; if None, we delete one token per step until we exhaust ranked tokens
    Returns:
      {
        "class_index": int,
        "original_proba": float,
        "curve": [p0, p1, ..., pK],  # probabilities after each deletion (p0 == original)
        "positions_removed": [[pos...], ...],  # cumulative positions removed per step
        "aopc": float,  # area over the perturbation curve (avg drop)
        "final_drop": float,
      }
    """
    tokens = _tokenize(text)
    if len(tokens) == 0:
        raise ValueError("Text tokenization produced zero tokens for deletion curve.")

    ranked_positions = _rank_tokens_by_importance(tokens, contributions)
    if len(ranked_positions) == 0:
        # fall back: delete from left to right
        ranked_positions = list(range(len(tokens)))

    # Initial probability
    p0 = float(predict_proba_fn([text])[0][class_index])
    curve = [p0]
    removed_so_far: List[int] = []
    removed_cum: List[List[int]] = [[]]

    limit = steps if steps is not None else len(ranked_positions)
    limit = min(limit, len(ranked_positions))

    curr_tokens = tokens[:]
    for s in range(limit):
        # remove next important token position (relative to original indexing)
        pos_global = ranked_positions[s]
        # map global index to current remaining tokens: we remove by token *value* at first matching index that corresponds
        # since token sets shift, remove based on original value occurrences.
        target_token = tokens[pos_global]

        # remove exactly one occurrence from curr_tokens
        for i, t in enumerate(curr_tokens):
            if t == target_token:
                del curr_tokens[i]
                break

        removed_so_far.append(pos_global)
        removed_cum.append(removed_so_far[:])

        new_text = _reconstruct(curr_tokens)
        p = float(predict_proba_fn([new_text])[0][class_index])
        curve.append(p)

    # AOPC (Avg drop vs original)
    drops = [curve[0] - c for c in curve[1:]]
    aopc = float(np.mean(drops) if drops else 0.0)
    final_drop = float(curve[0] - curve[-1])

    return {
        "class_index": int(class_index),
        "original_proba": p0,
        "curve": curve,
        "positions_removed": removed_cum,
        "aopc": aopc,
        "final_drop": final_drop,
    }
