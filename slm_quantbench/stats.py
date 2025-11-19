
from __future__ import annotations
from typing import Sequence, Dict, Any, Tuple, List, Optional
import random
import math

# Try to import scipy/numpy for more accurate tests; fall back gracefully.
try:
    import numpy as np  # type: ignore
    import scipy.stats as stats  # type: ignore
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float('nan')

def _std(xs: Sequence[float], ddof: int = 0) -> float:
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - ddof) if len(xs) - ddof > 0 else 0.0
    return math.sqrt(var)

def cohen_d(baseline: Sequence[float], treatment: Sequence[float]) -> float:
    \"\"\"Calculate Cohen's d for paired samples using the mean difference divided by pooled std.\n    Uses pooled standard deviation (not corrected for small samples).\n    \"\"\"
    if not baseline or not treatment or len(baseline) != len(treatment):
        return float('nan')
    diffs = [t - b for b, t in zip(baseline, treatment)]
    md = _mean(diffs)
    sd = _std(diffs, ddof=1)
    if sd == 0:
        return float('inf') if md > 0 else float('-inf') if md < 0 else 0.0
    return md / sd

def cliff_delta(baseline: Sequence[float], treatment: Sequence[float]) -> float:
    \"\"\"Compute Cliff's delta (nonparametric effect size)\"\"\"
    n1 = len(baseline)
    n2 = len(treatment)
    if n1 == 0 or n2 == 0:
        return float('nan')
    more = 0
    less = 0
    for a in baseline:
        for b in treatment:
            if a > b:
                more += 1
            elif a < b:
                less += 1
    return (more - less) / (n1 * n2)

def paired_t_test(baseline: Sequence[float], treatment: Sequence[float]) -> Tuple[float, float]:
    \"\"\"Return (t_stat, p_value) for paired t-test. Uses scipy if available, else implements basic t-statistic and Student t p-value via survival function approximation.\"\"\"
    if SCIPY_AVAILABLE:
        import numpy as np  # type: ignore
        import scipy.stats as stats  # type: ignore
        diffs = np.array(treatment) - np.array(baseline)
        tstat, pval = stats.ttest_rel(treatment, baseline, nan_policy='omit')
        return float(tstat), float(pval)
    # fallback
    n = len(baseline)
    if n == 0 or n != len(treatment):
        return float('nan'), float('nan')
    diffs = [t - b for b, t in zip(baseline, treatment)]
    mean_diff = _mean(diffs)
    sd = _std(diffs, ddof=1)
    se = sd / math.sqrt(n) if sd != 0 else 0.0
    tstat = mean_diff / se if se != 0 else float('inf') if mean_diff>0 else float('-inf') if mean_diff<0 else 0.0
    # approximate p-value using survival function from Student t via scipy if not available we approximate with normal
    if n > 30:
        # normal approx
        pval = 2 * (1 - 0.5*(1 + math.erf(abs(tstat)/math.sqrt(2))))
    else:
        # fallback conservative p-value
        pval = 1.0
    return float(tstat), float(pval)

def wilcoxon_signed_rank(baseline: Sequence[float], treatment: Sequence[float]) -> Tuple[float, float]:
    \"\"\"Wilcoxon signed-rank test. Uses scipy if available.\"\"\"
    if SCIPY_AVAILABLE:
        import numpy as np  # type: ignore
        import scipy.stats as stats  # type: ignore
        stat, p = stats.wilcoxon(treatment, baseline)
        return float(stat), float(p)
    # fallback: cannot compute reliably -> return nan
    return float('nan'), float('nan')

def bootstrap_ci_pairwise(baseline: Sequence[float], treatment: Sequence[float], statfunc = None, n_bootstrap: int = 10000, alpha: float = 0.05, seed: Optional[int] = None) -> Tuple[float, float]:
    \"\"\"Bootstrap confidence interval for paired differences using percentile method.\n    statfunc takes diffs list and returns scalar (default mean).\n    Returns (lower, upper).\n    \"\"\"
    if seed is not None:
        random.seed(seed)
    if statfunc is None:
        statfunc = _mean
    n = len(baseline)
    if n == 0 or n != len(treatment):
        return float('nan'), float('nan')
    diffs = [t - b for b, t in zip(baseline, treatment)]
    boot_stats = []
    for i in range(n_bootstrap):
        sample = [random.choice(diffs) for _ in range(n)]
        boot_stats.append(statfunc(sample))
    boot_stats.sort()
    lo_idx = int((alpha/2.0) * len(boot_stats))
    hi_idx = int((1 - alpha/2.0) * len(boot_stats)) - 1
    return float(boot_stats[lo_idx]), float(boot_stats[hi_idx])

def bh_correction(pvals: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    \"\"\"Benjamini-Hochberg FDR correction. Returns dict with keys: rejected (list of bools), adjusted (list of adjusted pvals).\n    Implemented per standard algorithm.\n    \"\"\"
    m = len(pvals)
    if m == 0:
        return {'rejected': [], 'adjusted': []}
    idx = list(range(m))
    sorted_idx = sorted(idx, key=lambda i: pvals[i])
    sorted_p = [pvals[i] for i in sorted_idx]
    adjusted = [0.0]*m
    rejected = [False]*m
    prev_adj = 0.0
    for rank, p in enumerate(sorted_p, start=1):
        adj = p * m / rank
        if adj > 1.0:
            adj = 1.0
        if adj < prev_adj:
            adj = prev_adj
        prev_adj = adj
        adjusted[rank-1] = adj
    # map back to original order
    adjusted_orig = [0.0]*m
    for i, ai in enumerate(adjusted):
        adjusted_orig[sorted_idx[i]] = ai
    # decide rejections
    for i, p in enumerate(pvals):
        if adjusted_orig[i] <= alpha:
            rejected[i] = True
    return {'rejected': rejected, 'adjusted': adjusted_orig}

def compare_conditions(metric_name: str, baseline_vals: Sequence[float], treatment_vals: Sequence[float], n_bootstrap: int = 10000, alpha: float = 0.05, seed: Optional[int] = None) -> Dict[str, Any]:
    \"\"\"Compare two paired conditions and return key statistics and tests.\n    Returns a dictionary with keys: metric, n, mean_baseline, mean_treatment, mean_diff, cohen_d, cliff_delta, t_stat, t_pvalue, wilcoxon_stat, wilcoxon_p, bootstrap_ci, method_notes\n    \"\"\"
    if seed is not None:
        random.seed(seed)
    n = len(baseline_vals)
    if n == 0 or n != len(treatment_vals):
        raise ValueError('Input arrays must have same non-zero length')
    mean_b = _mean(baseline_vals)
    mean_t = _mean(treatment_vals)
    mean_diff = _mean([t - b for b, t in zip(baseline_vals, treatment_vals)])
    cohen = cohen_d(baseline_vals, treatment_vals)
    cliff = cliff_delta(baseline_vals, treatment_vals)
    t_stat, t_p = paired_t_test(baseline_vals, treatment_vals)
    wilc_stat, wilc_p = wilcoxon_signed_rank(baseline_vals, treatment_vals)
    ci_low, ci_high = bootstrap_ci_pairwise(baseline_vals, treatment_vals, statfunc=_mean, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed)
    return {
        'metric': metric_name,
        'n': n,
        'mean_baseline': mean_b,
        'mean_treatment': mean_t,
        'mean_diff': mean_diff,
        'cohen_d': cohen,
        'cliff_delta': cliff,
        't_stat': t_stat,
        't_pvalue': t_p,
        'wilcoxon_stat': wilc_stat,
        'wilcoxon_pvalue': wilc_p,
        'bootstrap_ci': [ci_low, ci_high],
        'alpha': alpha,
        'method_notes': 'Used scipy if available for exact tests; bootstrap CI via percentile method.'
    }
