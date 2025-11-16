# src/depressor/data/preprocess.py
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


# ---------------------------
# Data model
# ---------------------------

@dataclass
class Record:
    id: str
    text: str
    # Exactly one of these should be set per task
    # Multilabel emotions (list of label strings)
    emotions: Optional[List[str]] = None
    # Multiclass severity label (string)
    severity: Optional[str] = None
    # Optional domain/source for LOSO/LOBO later
    source: Optional[str] = None


# ---------------------------
# Normalization utilities
# ---------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.\-+]+@[\w.\-]+\.\w+\b")
_HANDLE_RE = re.compile(r"(?<!\w)@[\w_]{1,30}")
_WS_RE = re.compile(r"\s+")
_CONTRACTIONS = {
    "’": "'",
    "´": "'",
    "“": '"',
    "”": '"',
}

def normalize_text(s: str) -> str:
    """Lightweight normalization to reduce spurious cues."""
    if not isinstance(s, str):
        return ""
    # Unicode normalization
    s = unicodedata.normalize("NFKC", s)
    # Normalize curly quotes etc.
    for k, v in _CONTRACTIONS.items():
        s = s.replace(k, v)
    # Lowercase
    s = s.lower()
    # Scrub URLs, emails, @handles
    s = _URL_RE.sub(" <url> ", s)
    s = _EMAIL_RE.sub(" <email> ", s)
    s = _HANDLE_RE.sub(" <user> ", s)
    # Collapse whitespace
    s = _WS_RE.sub(" ", s).strip()
    return s


# ---------------------------
# Label maps (you can adjust to your schema)
# ---------------------------

def build_label_index(labels: Iterable[str]) -> Dict[str, int]:
    uniq = sorted(set(labels))
    return {lbl: i for i, lbl in enumerate(uniq)}


def binarize_multilabel(labels_per_example: List[List[str]], label_index: Dict[str, int]) -> np.ndarray:
    Y = np.zeros((len(labels_per_example), len(label_index)), dtype=np.int64)
    for i, labels in enumerate(labels_per_example):
        for lbl in labels:
            if lbl in label_index:
                Y[i, label_index[lbl]] = 1
    return Y


# ---------------------------
# Multilabel iterative stratification (minimal, dependency-free)
# Based on Sechidis et al. (2011) idea; simple greedy heuristic
# ---------------------------

def iterative_train_val_test_split(
    X: List[Record],
    Y: np.ndarray,
    val_size: float,
    test_size: float,
    random_state: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Returns index lists for train/val/test preserving multilabel distribution.
    A lightweight approximation suitable for moderate dataset sizes.
    """
    rng = np.random.RandomState(random_state)
    n = len(X)
    all_idx = np.arange(n)

    # First split train/(val+test)
    vt_size = val_size + test_size
    train_idx, vt_idx = _iterative_split_indices(Y, test_size=vt_size, rng=rng)
    # Now split vt into val/test with proportions re-normalized
    vt_Y = Y[vt_idx]
    val_frac = val_size / (val_size + test_size + 1e-12)
    val_idx_rel, test_idx_rel = _iterative_split_indices(vt_Y, test_size=1 - val_frac, rng=rng)
    val_idx = vt_idx[val_idx_rel]
    test_idx = vt_idx[test_idx_rel]
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def _iterative_split_indices(Y: np.ndarray, test_size: float, rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray]:
    n = Y.shape[0]
    test_target = math.ceil(n * test_size)
    test_idx = []
    train_idx = list(range(n))

    # Label prevalence
    label_freq = Y.sum(axis=0).astype(int)
    # Sort labels by ascending prevalence to place rarer labels first
    label_order = np.argsort(label_freq)

    chosen = np.zeros(n, dtype=bool)

    for lbl in label_order:
        if len(test_idx) >= test_target:
            break
        # candidates with this label not yet chosen
        candidates = np.where((Y[:, lbl] == 1) & (~chosen))[0]
        if len(candidates) == 0:
            continue
        # shuffle candidates to avoid bias
        rng.shuffle(candidates)
        for c in candidates:
            if len(test_idx) >= test_target:
                break
            test_idx.append(c)
            chosen[c] = True

    # If still not enough, fill randomly from remaining
    remaining = np.where(~chosen)[0].tolist()
    rng.shuffle(remaining)
    need = test_target - len(test_idx)
    test_idx.extend(remaining[:max(0, need)])

    test_idx = np.array(sorted(set(test_idx)))
    train_idx = np.array(sorted(set(range(n)) - set(test_idx)))
    return train_idx, test_idx


# ---------------------------
# Multiclass stratified split (sklearn)
# ---------------------------

def stratified_split_multiclass(
    y: List[str], val_size: float, test_size: float, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    # train vs val+test
    y_arr = np.array(y)
    idx_train, idx_vt, y_train, y_vt = train_test_split(
        idx, y_arr, test_size=val_size + test_size, random_state=random_state, stratify=y_arr
    )
    # val vs test
    val_prop = val_size / (val_size + test_size + 1e-12)
    idx_val, idx_test, _, _ = train_test_split(
        idx_vt, y_vt, test_size=1 - val_prop, random_state=random_state, stratify=y_vt
    )
    return idx_train, idx_val, idx_test


# ---------------------------
# Class weights
# ---------------------------

def compute_class_weights_multilabel(Y: np.ndarray) -> np.ndarray:
    # inverse frequency with smoothing
    counts = Y.sum(axis=0) + 1e-6
    weights = 1.0 / counts
    weights = weights / weights.max()
    return weights


def compute_class_weights_multiclass(y: List[str]) -> Dict[str, float]:
    from collections import Counter

    c = Counter(y)
    max_c = max(c.values())
    return {k: max_c / v for k, v in c.items()}


# ---------------------------
# IO helpers
# ---------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_jsonl(path: str, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


# ---------------------------
# Public API
# ---------------------------

def preprocess_emotion_multilabel(
    raw_path: str,
    text_field: str,
    labels_field: str,
    out_dir: str,
    split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    random_state: int = 42,
    known_label_set: Optional[List[str]] = None,
) -> Dict:
    """
    Expects raw JSONL with fields:
      - text_field: str
      - labels_field: list[str] (emotion labels)
      - (optional) id, source
    Writes processed splits and label artifacts.
    """
    _ensure_dir(out_dir)
    rows = load_jsonl(raw_path)

    # Normalize & collect labels
    recs: List[Record] = []
    all_labels: List[str] = []
    for i, r in enumerate(rows):
        rid = str(r.get("id", i))
        text = normalize_text(r.get(text_field, ""))
        labels = r.get(labels_field, []) or []
        source = r.get("source")
        recs.append(Record(id=rid, text=text, emotions=labels, source=source))
        all_labels.extend(labels)

    if known_label_set is None:
        label_index = build_label_index(all_labels)
    else:
        label_index = build_label_index(known_label_set)

    # Binarize & split (iterative multilabel)
    Y = binarize_multilabel([r.emotions or [] for r in recs], label_index)
    tr, va, te = iterative_train_val_test_split(recs, Y, val_size=split[1], test_size=split[2], random_state=random_state)

    # Save splits
    def to_dict(r: Record) -> dict:
        return {"id": r.id, "text": r.text, "labels": r.emotions, "source": r.source}

    splits = {
        "train": [to_dict(recs[i]) for i in tr],
        "val": [to_dict(recs[i]) for i in va],
        "test": [to_dict(recs[i]) for i in te],
    }
    for name, data in splits.items():
        dump_jsonl(os.path.join(out_dir, f"{name}.jsonl"), data)

    # Class weights
    weights = compute_class_weights_multilabel(Y[tr])

    # Metadata
    meta = {
        "task": "emotion_multilabel",
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "labels": sorted(label_index.keys(), key=lambda k: label_index[k]),
        "label_index": label_index,
        "class_weights": weights.tolist(),
        "split": {"train": len(tr), "val": len(va), "test": len(te)},
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Save class weights separately for training convenience
    with open(os.path.join(out_dir, "class_weights.json"), "w", encoding="utf-8") as f:
        json.dump({k: float(weights[i]) for k, i in label_index.items()}, f, indent=2)

    return meta


def preprocess_severity_multiclass(
    raw_path: str,
    text_field: str,
    label_field: str,
    out_dir: str,
    split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    random_state: int = 42,
    label_order: Optional[List[str]] = None,
) -> Dict:
    """
    Expects raw JSONL with fields:
      - text_field: str
      - label_field: str (single severity)
      - (optional) id, source
    """
    _ensure_dir(out_dir)
    rows = load_jsonl(raw_path)

    recs: List[Record] = []
    severities: List[str] = []
    for i, r in enumerate(rows):
        rid = str(r.get("id", i))
        text = normalize_text(r.get(text_field, ""))
        sev = str(r.get(label_field, "")).strip()
        source = r.get("source")
        recs.append(Record(id=rid, text=text, severity=sev, source=source))
        severities.append(sev)

    # Respect label order if provided (ensures consistent index across runs)
    if label_order is None:
        classes = sorted(set(severities))
    else:
        classes = list(label_order)

    idx_train, idx_val, idx_test = stratified_split_multiclass(
        severities, val_size=split[1], test_size=split[2], random_state=random_state
    )

    def to_dict(r: Record) -> dict:
        return {"id": r.id, "text": r.text, "label": r.severity, "source": r.source}

    splits = {
        "train": [to_dict(recs[i]) for i in idx_train],
        "val": [to_dict(recs[i]) for i in idx_val],
        "test": [to_dict(recs[i]) for i in idx_test],
    }
    for name, data in splits.items():
        dump_jsonl(os.path.join(out_dir, f"{name}.jsonl"), data)

    weights = compute_class_weights_multiclass([recs[i].severity for i in idx_train])

    meta = {
        "task": "severity_multiclass",
        "n_train": len(idx_train),
        "n_val": len(idx_val),
        "n_test": len(idx_test),
        "classes": classes,
        "class_weights": weights,
        "split": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "class_weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)
    return meta
