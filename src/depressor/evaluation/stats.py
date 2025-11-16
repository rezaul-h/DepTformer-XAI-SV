# src/depressor/stats/bootstrap.py
from __future__ import annotations
from typing import Tuple, Sequence
import numpy as np

def bootstrap_ci_mean(
    values: Sequence[float],
    n_boot: int = 2000,
    conf: float = 0.95,
    seed: int = 123,
) -> Tuple[float, float, float]:
    """
    Basic bootstrap CI for the mean.
    Returns (mean, lo, hi).
    """
    x = np.asarray(values, dtype=float)
    m = float(x.mean())
    rng = np.random.default_rng(seed)
    bs = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bs.append(x[idx].mean())
    lo = float(np.quantile(bs, (1 - conf) / 2))
    hi = float(np.quantile(bs, 1 - (1 - conf) / 2))
    return m, lo, hi

from __future__ import annotations
from typing import Sequence
import numpy as np

def paired_randomization_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perm: int = 20000,
    alternative: str = "two-sided",
    seed: int = 123,
) -> float:
    """
    Approximate randomization test on paired measurements (e.g., per-example F1, log-loss).
    Returns p-value.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff_obs = float(np.mean(a - b))
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        mask = rng.integers(0, 2, size=a.shape[0]).astype(bool)
        a_perm = a.copy()
        b_perm = b.copy()
        a_perm[mask], b_perm[mask] = b_perm[mask], a_perm[mask]
        d = float(np.mean(a_perm - b_perm))
        if alternative == "two-sided":
            if abs(d) >= abs(diff_obs): cnt += 1
        elif alternative == "greater":
            if d >= diff_obs: cnt += 1
        else:  # "less"
            if d <= diff_obs: cnt += 1
    return (cnt + 1) / (n_perm + 1)

from __future__ import annotations
from typing import Sequence, Tuple
import numpy as np
from math import sqrt
from scipy.stats import chi2

def mcnemar_test(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
    exact: bool = False,
) -> Tuple[float, float, int, int]:
    """
    McNemar's test for paired nominal data (e.g., two classifiers on same items).
    Returns (statistic, pvalue, b, c) where:
      - b: A wrong, B right
      - c: A right, B wrong
    If exact=False, uses chi-squared with continuity correction.
    """
    y_true = np.asarray(y_true)
    a_ok = np.asarray(y_pred_a) == y_true
    b_ok = np.asarray(y_pred_b) == y_true
    b_ct = int(np.sum((~a_ok) & (b_ok)))
    c_ct = int(np.sum((a_ok) & (~b_ok)))
    if exact:
        # binomial test on min(b,c) with p=0.5
        from math import comb
        n = b_ct + c_ct
        k = min(b_ct, c_ct)
        p = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        stat = None
        return stat, p, b_ct, c_ct
    else:
        # chi-squared with continuity correction
        num = (abs(b_ct - c_ct) - 1) ** 2
        den = b_ct + c_ct if (b_ct + c_ct) > 0 else 1.0
        stat = num / den
        p = 1 - chi2.cdf(stat, df=1)
        return float(stat), float(p), b_ct, c_ct

from __future__ import annotations
from typing import Sequence, Tuple
import numpy as np
from scipy.stats import ttest_rel

def paired_ttest(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """
    Standard paired t-test over per-item or per-fold scores.
    Returns (t_stat, pvalue).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    stat, p = ttest_rel(a, b, nan_policy="omit")
    return float(stat), float(p)
