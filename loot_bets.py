"""LOOT-Bets: randomized test with exact size, for independent observations in [0, 1].

The null hypothesis is that the mean of the observations is equal to `mean`, against larger means. The final
wealth of leave-one-out bets is 1 + sum_i c_i bet_i, where c_i = x_i - mean and bet_i depends only on the other
observations. With P_i(t) = prod_{j != i} (1 + t c_j), the bet of LOOT-Bets is the minimum of

  int_0^{1/mean} P_i(t) dt    and    (1/alpha - 1) int_{-1/(1-mean)}^0 P_i(t) dt.

The test rejects when U < alpha * wealth, for one draw U uniform on (0, 1) and independent of the data.
"""
import numpy as np
from integrals import check_probability, check_sample, loo_integrals


def loot_rejection_probability(x, mean, alpha):
    """Rejection probability of LOOT-Bets at level alpha: reject if U is smaller than this number."""
    x = check_sample(x, upper=1.0)
    check_probability("mean", mean)
    check_probability("alpha", alpha)
    return loot_probability(x, mean, alpha)


def loot_probability(x, m, alpha):
    """The same number, without checking the inputs."""
    c = x - m
    (all_in, s1), (just, s2) = loo_integrals(c / m), loo_integrals(-c / (1 - m))
    log_all_in = s1 + np.log(all_in) - np.log(m)
    log_just = s2 + np.log(just) + np.log(1 / alpha - 1) - np.log(1 - m)
    wealth = 1 + np.dot(c, np.exp(np.minimum(log_all_in, log_just)))
    return min(max(alpha * float(wealth), 0.0), 1.0)
