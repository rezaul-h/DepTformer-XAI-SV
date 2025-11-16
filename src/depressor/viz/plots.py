# src/depressor/figures/curves.py
from __future__ import annotations
from typing import Dict, List, Optional
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_training_curves(
    train_log_json: str,
    out_path: str,
    metrics: Optional[List[str]] = None,
    title: str = "Training curves",
) -> str:
    """
    Args
      train_log_json: path to JSON created in Phase 3/4 (metrics per epoch), e.g.
        {
          "epochs": [1,2,...],
          "train": {"loss": [...], "macro_f1": [...]},
          "val": {"loss": [...], "macro_f1": [...]}
        }
      metrics: which metrics to draw besides loss (e.g., ["macro_f1"])
      out_path: where to save (png)
    """
    use_paper_style()
    with open(train_log_json, "r") as f:
        log = json.load(f)

    epochs = log.get("epochs", list(range(1, len(log["train"]["loss"]) + 1)))
    train = log["train"]
    val = log["val"]

    if metrics is None:
        metrics = [m for m in train.keys() if m != "loss"]

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(7, 4.5))
    ax1 = plt.gca()
    ax1.plot(epochs, train["loss"], label="Train loss")
    ax1.plot(epochs, val["loss"], label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(title)

    # Secondary axis for metrics (normalized to share the same view)
    if metrics:
        ax2 = ax1.twinx()
        for m in metrics:
            if m in train and m in val:
                ax2.plot(epochs, val[m], linestyle="-", marker="", label=f"Val {m}")
        ax2.set_ylabel("Score")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best")
    else:
        ax1.legend(frameon=False, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def plot_pr_curves(
    pr_json: str,
    out_path: str,
    title: str = "Precision–Recall curves (per class)"
) -> str:
    """
    pr_json format (from Phase 3 evaluators):
    {
      "class_names": [...],
      "per_class": {
        "<class>": {
          "precision": [...],
          "recall": [...],
          "ap": float
        },
        ...
      },
      "micro": {"precision": [...], "recall": [...], "ap": float}
    }
    """
    use_paper_style()
    with open(pr_json, "r") as f:
        data = json.load(f)

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(7, 5))
    ax = plt.gca()
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    per_class = data["per_class"]
    for cname, d in per_class.items():
        ax.plot(d["recall"], d["precision"], label=f"{cname} (AP={d.get('ap', np.nan):.2f})")

    if "micro" in data:
        d = data["micro"]
        ax.plot(d["recall"], d["precision"], linestyle="--", label=f"micro (AP={d.get('ap', np.nan):.2f})")

    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def plot_deletion_curve(
    deletion_json: str,
    out_path: str,
    title: str = "Faithfulness by deletion"
) -> str:
    """
    deletion_json produced by scripts/xai_faithfulness.py
    {
      "class_names": [...],
      "target_index": int,
      "target_label": str,
      "deletion_curve": {
        "curve": [p0, p1, ...],
        "aopc": float,
        "final_drop": float
      }
    }
    """
    use_paper_style()
    with open(deletion_json, "r") as f:
        data = json.load(f)

    curve = data["deletion_curve"]["curve"]
    aopc = data["deletion_curve"]["aopc"]
    drop = data["deletion_curve"]["final_drop"]
    label = data["target_label"]

    steps = list(range(len(curve)))
    _ensure_dir(out_path)
    fig = plt.figure(figsize=(6.6, 4.2))
    ax = plt.gca()
    ax.plot(steps, curve, marker="o")
    ax.set_xlabel("Tokens removed")
    ax.set_ylabel(f"P({label})")
    ax.set_title(f"{title}\nAOPC={aopc:.3f}, Final drop={drop:.3f}")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# src/depressor/figures/confusion.py
from __future__ import annotations
from typing import List, Optional
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    out_path: str,
    normalize: bool = True,
    title: Optional[str] = None,
    cmap: str = "Blues",
) -> str:
    """
    y_true / y_pred are integer labels; for multilabel, call this per thresholded class.
    """
    use_paper_style()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_disp = cm.astype(float)
    if normalize:
        row_sums = cm_disp.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_disp = cm_disp / row_sums

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(6.5, 5.2))
    ax = plt.gca()
    im = ax.imshow(cm_disp, interpolation="nearest", cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title or ("Normalized confusion" if normalize else "Confusion"))

    # annotate
    fmt = ".2f" if normalize else "d"
    thresh = cm_disp.max() / 2.0 if cm_disp.size else 0.5
    for i in range(cm_disp.shape[0]):
        for j in range(cm_disp.shape[1]):
            val = cm_disp[i, j] if normalize else cm[i, j]
            ax.text(j, i, format(val, fmt),
                    ha="center", va="center",
                    color="white" if cm_disp[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

# src/depressor/figures/thresholds.py
from __future__ import annotations
from typing import Dict, List
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_threshold_grid(
    threshold_json: str,
    out_path: str,
    title: str = "Threshold sweep — F1 per class"
) -> str:
    """
    threshold_json example (produced in Phase 3 search / Phase 4 predictor threshold finder):
    {
      "class_names": [...],
      "thresholds": [0.30, 0.35, ..., 0.70],
      "macro_f1_per_thresh": [...],
      "per_class_f1": {
        "<class>": [f1 at each threshold], ...
      },
      "selected": {
        "global_tau": 0.45,
        "per_class_tau": {"hopelessness": 0.50, ...},
        "macro_f1": 0.62
      }
    }
    """
    use_paper_style()
    with open(threshold_json, "r") as f:
        data = json.load(f)

    taus = data["thresholds"]
    macro = data.get("macro_f1_per_thresh", None)
    per_class = data["per_class_f1"]
    selected = data.get("selected", {})
    sel_tau = selected.get("global_tau", None)

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = plt.gca()
    for cname, arr in per_class.items():
        ax.plot(taus, arr, label=cname)

    if macro is not None:
        ax.plot(taus, macro, linestyle="--", linewidth=2.0, label="macro-F1")
    if sel_tau is not None:
        ax.axvline(sel_tau, linestyle=":", linewidth=1.5)

    ax.set_xlabel("Threshold τ")
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

# src/depressor/figures/stability.py
from __future__ import annotations
from typing import Dict, Any, List
import os
import json
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_stability_summary(
    stability_json: str,
    out_path: str,
    title: str = "Explanation stability across seeds"
) -> str:
    """
    stability_json from scripts/xai_stability.py:
    {
      "stability": {
        "summary": {
          "mean_jaccard@5": 0.61,
          "mean_jaccard@10": 0.52,
          "mean_spearman@5": 0.43,
          "mean_spearman@10": 0.40,
          "runs": 5
        }
      }
    }
    """
    use_paper_style()
    with open(stability_json, "r") as f:
        data = json.load(f)

    summ = data["stability"]["summary"]
    ks = sorted({int(k.split("@")[1]) for k in summ.keys() if "@" in k})
    jacc = [summ[f"mean_jaccard@{k}"] for k in ks]
    spear = [summ[f"mean_spearman@{k}"] for k in ks]

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(6.6, 4.2))
    ax = plt.gca()
    ax.plot(ks, jacc, marker="o", label="Jaccard@k")
    ax.plot(ks, spear, marker="s", label="Spearman@k")
    ax.set_xlabel("k (top tokens)")
    ax.set_ylabel("Score")
    ax.set_title(title + f"\n(runs={summ.get('runs', '?')})")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

# src/depressor/figures/thresholds.py
from __future__ import annotations
from typing import Dict, List
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_threshold_grid(
    threshold_json: str,
    out_path: str,
    title: str = "Threshold sweep — F1 per class"
) -> str:
    """
    threshold_json example (produced in Phase 3 search / Phase 4 predictor threshold finder):
    {
      "class_names": [...],
      "thresholds": [0.30, 0.35, ..., 0.70],
      "macro_f1_per_thresh": [...],
      "per_class_f1": {
        "<class>": [f1 at each threshold], ...
      },
      "selected": {
        "global_tau": 0.45,
        "per_class_tau": {"hopelessness": 0.50, ...},
        "macro_f1": 0.62
      }
    }
    """
    use_paper_style()
    with open(threshold_json, "r") as f:
        data = json.load(f)

    taus = data["thresholds"]
    macro = data.get("macro_f1_per_thresh", None)
    per_class = data["per_class_f1"]
    selected = data.get("selected", {})
    sel_tau = selected.get("global_tau", None)

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = plt.gca()
    for cname, arr in per_class.items():
        ax.plot(taus, arr, label=cname)

    if macro is not None:
        ax.plot(taus, macro, linestyle="--", linewidth=2.0, label="macro-F1")
    if sel_tau is not None:
        ax.axvline(sel_tau, linestyle=":", linewidth=1.5)

    ax.set_xlabel("Threshold τ")
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# src/depressor/figures/stability.py
from __future__ import annotations
from typing import Dict, Any, List
import os
import json
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_stability_summary(
    stability_json: str,
    out_path: str,
    title: str = "Explanation stability across seeds"
) -> str:
    """
    stability_json from scripts/xai_stability.py:
    {
      "stability": {
        "summary": {
          "mean_jaccard@5": 0.61,
          "mean_jaccard@10": 0.52,
          "mean_spearman@5": 0.43,
          "mean_spearman@10": 0.40,
          "runs": 5
        }
      }
    }
    """
    use_paper_style()
    with open(stability_json, "r") as f:
        data = json.load(f)

    summ = data["stability"]["summary"]
    ks = sorted({int(k.split("@")[1]) for k in summ.keys() if "@" in k})
    jacc = [summ[f"mean_jaccard@{k}"] for k in ks]
    spear = [summ[f"mean_spearman@{k}"] for k in ks]

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(6.6, 4.2))
    ax = plt.gca()
    ax.plot(ks, jacc, marker="o", label="Jaccard@k")
    ax.plot(ks, spear, marker="s", label="Spearman@k")
    ax.set_xlabel("k (top tokens)")
    ax.set_ylabel("Score")
    ax.set_title(title + f"\n(runs={summ.get('runs', '?')})")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# src/depressor/figures/lime_viz.py
from __future__ import annotations
from typing import Dict, Any, List, Optional
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from .style import use_paper_style

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_lime_bars(
    lime_json: str,
    out_path: str,
    title: Optional[str] = None,
    top_k: int = 10,
) -> str:
    """
    Draw horizontal bars of LIME token contributions (top_k by |weight|).
    lime_json from scripts/xai_lime_single.py or Predictor.explain()
    """
    use_paper_style()
    with open(lime_json, "r") as f:
        exp = json.load(f)

    contribs = exp["contributions"]
    ordered = sorted(contribs, key=lambda c: abs(float(c["weight"])), reverse=True)[:top_k]
    tokens = [c["token"] for c in ordered][::-1]
    weights = [float(c["weight"]) for c in ordered][::-1]

    _ensure_dir(out_path)
    fig = plt.figure(figsize=(7.0, 4.8))
    ax = plt.gca()
    colors = ["#68a", "#aaa", "#a66"]  # light palette; sign will set alpha
    bars = ax.barh(range(len(tokens)), weights)
    for i, b in enumerate(bars):
        w = weights[i]
        b.set_alpha(0.85)
        b.set_color("#4c72b0" if w >= 0 else "#c44e52")

    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens)
    ax.set_xlabel("Contribution weight")
    if not title:
        # Build default title from prediction context if available
        if exp.get("task") == "severity_multiclass":
            label = exp["predicted"]["label"]
            proba = exp["predicted"]["proba"]
            title = f"LIME tokens for predicted class: {label} (p={proba:.2f})"
        elif exp.get("task") == "emotion_multilabel":
            label = exp["target_class"]["label"]
            proba = exp["target_class"]["proba"]
            title = f"LIME tokens for target class: {label} (p={proba:.2f})"
        else:
            title = "LIME token contributions"
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

# src/depressor/visuals/plots.py
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt

def _normalize(cm: np.ndarray, axis: int = 1) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        s = cm.sum(axis=axis, keepdims=True)
        s[s == 0] = 1.0
        return cm / s

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    normalize: bool = True,
    title: str = "Confusion matrix",
):
    """
    cm: [C, C]
    """
    if normalize:
        cm = _normalize(cm, axis=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, aspect="auto")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    # text values
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            txt = f"{val:.2f}" if normalize else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax)

def plot_pr_curves(
    curves: Dict[str, Dict[str, List[float]]],
    title: str = "Precision–Recall Curves",
    show_ap: bool = True,
):
    """
    curves: { class_name: {"precision":[...], "recall":[...], "ap": float?} }
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for cls, d in curves.items():
        p = np.array(d["precision"], dtype=float)
        r = np.array(d["recall"], dtype=float)
        lbl = cls
        if show_ap and "ap" in d:
            lbl += f" (AP={d['ap']:.3f})"
        ax.plot(r, p, label=lbl)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

def plot_roc_curves(
    curves: Dict[str, Dict[str, List[float]]],
    title: str = "ROC Curves",
    show_auc: bool = True,
):
    """
    curves: { class_name: {"fpr":[...], "tpr":[...], "auc": float?} }
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for cls, d in curves.items():
        fpr = np.array(d["fpr"], dtype=float)
        tpr = np.array(d["tpr"], dtype=float)
        lbl = cls
        if show_auc and "auc" in d:
            lbl += f" (AUC={d['auc']:.3f})"
        ax.plot(fpr, tpr, label=lbl)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

def plot_metric_bars(
    metric_by_model: Dict[str, float],
    title: str = "Macro-F1 by model",
    ylabel: str = "Macro-F1",
):
    """
    metric_by_model: {"Model A": 0.82, "Model B": 0.85, ...}
    """
    names = list(metric_by_model.keys())
    vals = np.array([metric_by_model[k] for k in names], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(range(len(names)), vals)
    ax.set_xticks(range(len(names)), labels=names, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

def plot_threshold_heatmap(
    thresholds: List[float],
    classes: List[str],
    metric_matrix: np.ndarray,
    metric_name: str = "F1",
    title: str = "Threshold sweep (multi-label)",
):
    """
    metric_matrix: [len(classes), len(thresholds)] values (e.g., per-class F1)
    """
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(metric_matrix, aspect="auto")
    ax.set_xticks(range(len(thresholds)), labels=[f"{t:.2f}" for t in thresholds], rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Class")
    ax.set_title(f"{title} — {metric_name}")
    plt.colorbar(im, ax=ax)
    # annotate
    for i in range(metric_matrix.shape[0]):
        for j in range(metric_matrix.shape[1]):
            ax.text(j, i, f"{metric_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)

def plot_calibration_curve(
    prob_true: np.ndarray,
    prob_pred: np.ndarray,
    title: str = "Calibration curve",
):
    """
    prob_true: average empirical positives per bin
    prob_pred: mean predicted probability per bin
    """
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(prob_pred, prob_true, marker="o", linestyle="-", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical fraction positives")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

def plot_deletion_curve(
    k_frac: List[float],
    probs: List[float],
    title: str = "Deletion curve (faithfulness)",
):
    """
    k_frac: fraction of tokens removed (0..1)
    probs: predicted probability vs fraction removed
    """
    fig, ax = plt.subplots(figsize=(5.8, 4))
    ax.plot(k_frac, probs, marker="o")
    ax.set_xlabel("Fraction of tokens removed (|attr| desc.)")
    ax.set_ylabel("Predicted probability")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

