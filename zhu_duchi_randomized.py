"""ZD-rand: the randomized version of the test of Zhu and Duchi (2026), for independent observations >= 0.

The null hypothesis is that the mean of the observations is equal to `mean`, against larger means. The rejection
probability is the one of LOOT-Bets with the largest observation in place of the upper bound. It is 1 exactly
when the test of Zhu and Duchi rejects, so this test is at least as powerful.
"""
import numpy as np
from integrals import check_positive, check_probability, check_sample
from loot_bets import loot_probability


def zd_rand_rejection_probability(x, mean, alpha):
    """Rejection probability of ZD-rand at level alpha: reject if U is smaller than this number."""
    x = check_sample(x)
    check_positive("mean", mean)
    check_probability("alpha", alpha)
    top = x.max()
    if top <= mean:
        return float(alpha * np.prod(x / mean))
    return loot_probability(x / top, mean / top, alpha)
