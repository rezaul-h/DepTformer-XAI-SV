# Experiments

This document specifies the datasets, preprocessing, experimental protocol, models, hyperparameter search space, metrics, threshold tuning, ablations, domain transfer (LOSO/LOBO), explainability evaluations, ensemble fusion, and efficiency profiling used in this project.

---

## 1. Tasks & Definitions

- **Task A — Emotion (multi-label):** Predict presence of multiple depression-related emotions per post.  
  Output space: *K* emotion labels (e.g., sadness, hopelessness, withdrawal).  
  Decision rule: per-class thresholds (tuned on validation).
- **Task B — Severity (multi-class):** Classify overall depression severity.  
  Output space: {none, mild, moderate, severe}.  
  Decision rule: argmax over calibrated softmax.

---

## 2. Datasets

We use two public social-media datasets aligned to the paper’s setup:

- **DepressionEmo** — Reddit posts labeled across **8** emotion categories, **6,037** instances.  
  Notable class imbalance: minority emotions are substantially underrepresented.
- **Depression Severity Levels** — Social posts labeled into **4** severity levels, **13,804** instances.

> Text is inherently noisy (typos, slang, sarcasm), with domain drift across communities. These characteristics motivated class-imbalance mitigation, robust preprocessing, and ensemble design.

---

## 3. Preprocessing

- **Normalization:** lowercasing, Unicode punctuation normalization, whitespace collapse, URL/email/user-handle scrubbing, light contraction handling.
- **Tokenization:** model-specific WordPiece/BPE with **max sequence length = 256**.  
- **De-duplication:** optional heuristic near-duplicate removal by MinHash (disabled by default).
- **Stratified splits:** **80/10/10** (train/val/test) preserving label distribution; multi-label stratification uses iterative stratification.

Artifacts are written to `data/processed/` and include JSONL plus cached tokenized datasets where applicable.

---

## 4. Models

We evaluate single models and ensembles:

- **Classical baselines:** TF-IDF + Logistic Regression / Linear SVM (per label for multi-label).
- **Transformer backbones:** DistilBERT, ALBERT, RoBERTa, DeBERTa, XLM-RoBERTa (base-sized).  
  Heads: sigmoid (multi-label), softmax (multi-class).
- **Ensemble (DepTformer-XAI-SV):** Weighted combination of heterogeneous transformers; weights selected on validation to optimize task-appropriate F1. Explainability is provided via LIME plus deletion/stability diagnostics.

---

## 5. Training Protocol

**Task-specific**

- **Multi-label thresholds:** grid search **[0.30, 0.70]** step **0.05**, per-class \(\tau_c\).  
- **Loss (multi-label):** **weighted BCE** (class weights from training label priors).  
- **Loss (multi-class):** **weighted cross-entropy**.  
- **Search budget:** **12 random trials per model**; best by validation macro-F1.

We checkpoint the best validation model per run and log hparams/metrics for reproducibility.

---

## 6. Metrics

- **Emotion (multi-label):**  
  *Primary:* **macro-F1** (per-label F1 averaged) and **micro-F1**.  
  *Secondary:* macro-precision/recall, micro-AUPRC, label-wise F1, subset accuracy.
- **Severity (multi-class):**  
  *Primary:* **macro-F1**.  
  *Secondary:* weighted-F1, accuracy, confusion matrix, per-class F1.

All model selection is based on **validation macro and micro-F1** for the respective task.

---

## 7. Threshold Tuning (Emotion)

We convert probabilities to decisions with **per-class thresholds** \(\tau_c\) chosen on validation to maximize **macro-F1**. The grid is uniform over **0.30–0.70** at **0.05** steps. We also report performance under a global threshold for comparison.

---

## 8. Ensemble Fusion

We combine *M* calibrated base models via **weighted majority voting** in probability space:

- **Multi-label:** Average probabilities under non-negative weights \(w_m\), then apply \(\tau_c\).  
- **Multi-class:** Weighted sum of softmax vectors; prediction by argmax.

**Weight selection.** Weights are tuned on validation by:  
(i) constrained grid (simplex with coarse steps) maximizing macro-F1, or  
(ii) 1-step coordinate ascent initialized from uniform weights.  
The final weights are stored alongside ensemble artifacts.

---

## 9. Explainability Protocol

**Local explanations (token-level):**

- **LIME (text):** interpretable linear surrogate over perturbed samples; top-k token importances.  
- **Faithfulness (deletion test):** iteratively remove top-attributed tokens and trace probability drop; area-under-deletion-curve (smaller is better).  
- **Stability:** agreement of attribution rankings under small input perturbations (synonym swaps, punctuation jitters). We report rank-correlations (e.g., Kendall’s τ) and overlap@k.

**Model debugging use-cases:** attribution hotspots on negations, idioms, and figurative language; cross-checking that severity signals are sentence-level rather than spurious usernames/URLs (scrubbed in preprocessing).

---

## 10. Ablations

To isolate design contributions, we run targeted ablations:

1. **No class reweighting:** remove loss weights → observe minority-class F1 drop.  
2. **No threshold tuning:** global 0.50 threshold for all labels.  
3. **Backbone swaps:** single-model runs per transformer to quantify diversity benefit.  
4. **No normalization:** raw text (URLs/emails intact).  
5. **Reduced max length:** 128 tokens vs 256.  
6. **Ensemble pruning:** remove one base model at a time to measure marginal contribution.

Ablations are evaluated on the same splits and metrics.

---

## 11. Domain Generalization (LOSO/LOBO)

We assess robustness via **Leave-One-Source-Out** validation (e.g., hold out a community/domain “bucket” such as subreddit or forum):

- Train on \(S \setminus s\), evaluate on **s** (rotating across sources).  
- Report macro-F1 deltas vs in-domain validation, highlighting transfer gaps.  
- Compare single models vs ensemble to quantify variance-reduction and stability.

When explicit source labels are absent, we approximate buckets via metadata (if available) or heuristic clustering (optional).

---

## 12. Efficiency Profiling

We characterize utility vs cost for single models and the ensemble:

- **Latency:** p50/p90 per example on CPU and GPU; batch sizes {1, 8, 16}.  
- **Memory:** peak resident set size during inference; model footprint on disk.  
- **Throughput:** samples/sec at steady state.  
- **Scalability levers:** sequence length (128/256/384), mixed precision (fp16/bf16 where supported), quantization (int8 dynamic), gradient-free inference.

We plot **quality vs compute** (macro-F1 vs latency/memory) to illustrate Pareto-efficient choices. Where practical, we include lightweight distilled backbones as efficiency baselines.

---

## 13. Reproducibility

- **Randomness control:** fixed seeds for Python/NumPy/Torch; deterministic dataloader workers where feasible.  
- **Artifact logging:** each run writes `meta.json` (commit hash, hparams, metrics), model checkpoints, validation predictions, tuned thresholds, and figures to `outputs/` and `reports/`.  
- **Environment:** Python ≥ 3.11; CUDA/cuDNN when available; HuggingFace Transformers + PyTorch.

---

## 14. File & Script Map (by stage)

- **Preprocess:** `scripts/run_preprocess.py` → `data/processed/`  
- **Train & Search:** `scripts/train.py` (per task/backbone) → `outputs/<task>/<model>/`  
- **Thresholds (emotion):** `scripts/tune_thresholds.py` → `configs/emotion_thresholds.json`  
- **Ensemble:** `scripts/ensemble_fuse.py` → `outputs/<task>/ensemble/`  
- **Explainability:** `scripts/explain_batch.py` → `reports/xai/`  
- **Ablations:** `scripts/ablations.py` → `reports/ablations/`  
- **LOSO/LOBO:** `scripts/lobo.py` → `reports/lobo/`  
- **Efficiency:** `scripts/profile_efficiency.py` → `reports/efficiency/`  
- **Figures:** `scripts/plot_figures.py` → `reports/figures/`

---

## 15. Reporting Conventions

- Confusion matrices and label-wise tables are provided for test splits.  
- Explainability diagnostics include representative examples and aggregate curves (deletion/stability).
