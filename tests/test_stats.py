
from slm_quantbench.stats import compare_conditions, bh_correction
import random

def test_compare_conditions_small():
    random.seed(0)
    baseline = [1.0, 2.0, 3.0, 4.0, 5.0]
    treatment = [1.1, 1.9, 3.2, 4.1, 4.8]
    res = compare_conditions("test_metric", baseline, treatment, n_bootstrap=2000, alpha=0.05, seed=0)
    assert 'mean_diff' in res
    assert isinstance(res['bootstrap_ci'], list)
    assert len(res['bootstrap_ci']) == 2

def test_bh_correction():
    pvals = [0.001, 0.02, 0.03, 0.5]
    out = bh_correction(pvals, alpha=0.05)
    assert len(out['rejected']) == len(pvals)
