"""The test of Zhu and Duchi (2026) based on their p-value T_bin+, for independent observations >= 0.

The null hypothesis is that the mean of the observations is equal to `mean`, against larger means. The test does
not use any randomization, and it does not need an upper bound on the observations.

Y. Zhu and J. C. Duchi. Finite-sample nonparametric mean tests: leave-one-out duality and asymptotic
optimality. arXiv:2609.05360, 2026.
"""
import numpy as np
from scipy.special import expit
from integrals import check_positive, check_sample, loo_integrals


def zd_pvalue(x, mean):
    """The p-value T_bin+ of Zhu and Duchi: reject at level alpha if it is at most alpha."""
    x = check_sample(x)
    check_positive("mean", mean)
    return float(expit(zd_log_odds(x, mean))) if x.max() > mean else 1.0


def zd_log_odds(x, m):
    """log(T / (1 - T)) for the p-value T of Zhu and Duchi, with 0 < m < max(x)."""
    c = x - m
    j = int(np.argmax(c))
    (up, s1), (down, s2) = loo_integrals(c / m), loo_integrals(-c / c[j])
    return s2 + np.log(down[j]) - np.log(c[j]) - (s1 + np.log(up[j]) - np.log(m))
