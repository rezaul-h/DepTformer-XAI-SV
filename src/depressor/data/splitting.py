# src/depressor/data/splits.py
from __future__ import annotations
import numpy as np
from typing import Iterator, Tuple, Optional
from collections import defaultdict


def kfold_stratified(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Stratified K-Fold for multi-class one-hot labels y [N, C].
    """
    rng = np.random.RandomState(seed)
    y_idx = y.argmax(axis=1)  # [N]
    classes = np.unique(y_idx)
    per_class_indices = {c: np.where(y_idx == c)[0] for c in classes}
    for c in classes:
        rng.shuffle(per_class_indices[c])

    folds = [[] for _ in range(n_splits)]
    # Greedy round-robin fill per class
    for c in classes:
        idxs = per_class_indices[c]
        for i, idx in enumerate(idxs):
            folds[i % n_splits].append(idx)

    for k in range(n_splits):
        val = np.array(sorted(folds[k]), dtype=int)
        train = np.array(sorted(np.concatenate([folds[i] for i in range(n_splits) if i != k])) , dtype=int)
        yield train, val


def iterative_stratification(
    Y: np.ndarray,  # multi-label binary matrix [N, C]
    n_splits: int = 5,
    seed: Optional[int] = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Lightweight implementation of Iterative Stratification (Sechidis et al., 2011).
    Ensures label co-occurrence balance across folds.
    """
    rng = np.random.RandomState(seed)
    N, C = Y.shape

    # Desired fold sizes ~ equal
    fold_sizes = np.array([N // n_splits] * n_splits)
    fold_sizes[: N % n_splits] += 1

    # Initialize empty folds
    folds = [list() for _ in range(n_splits)]
    # Remaining per-label desired counts per fold
    label_counts = Y.sum(axis=0).astype(int)  # [C]
    per_fold_label_targets = np.array([
        np.floor(label_counts * (fs / N)).astype(int) for fs in fold_sizes
    ])  # [K, C]

    # Track unassigned instances
    remaining = set(range(N))

    # Iterate labels in descending rarity to place rare first
    label_order = np.argsort(label_counts + 1e-9)  # rare -> common

    for lbl in label_order:
        # Instances that contain this label and are unassigned
        candidates = [i for i in remaining if Y[i, lbl] == 1]
        rng.shuffle(candidates)

        for i in candidates:
            # Score each fold by remaining target need for this label and overall size need
            fold_scores = []
            for k in range(n_splits):
                need_lbl = per_fold_label_targets[k, lbl]
                remaining_capacity = fold_sizes[k] - len(folds[k])
                fold_scores.append((need_lbl, remaining_capacity, -len(folds[k]), rng.rand(), k))
            # Prefer higher need_lbl, then capacity
            fold_scores.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
            chosen = fold_scores[0][-1]
            folds[chosen].append(i)
            per_fold_label_targets[chosen, :] -= Y[i, :]
            remaining.discard(i)

    # Assign any leftover instances (with no labels or already covered)
    leftovers = list(remaining)
    rng.shuffle(leftovers)
    for i in leftovers:
        # fill to smallest fold
        sizes = [len(f) for f in folds]
        chosen = int(np.argmin(sizes))
        folds[chosen].append(i)

    # Yield classic k-fold splits
    for k in range(n_splits):
        val = np.array(sorted(folds[k]), dtype=int)
        train = np.array(sorted(np.concatenate([folds[i] for i in range(n_splits) if i != k])), dtype=int)
        yield train, val
