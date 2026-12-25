"""Confidence intervals and lower confidence bounds for the mean, by inverting any of the three tests.

The argument `method` is "loot" (LOOT-Bets), "zd" (Zhu and Duchi), or "zd-rand" (its randomized version). The
randomized methods, "loot" and "zd-rand", need one draw U, uniform on (0, 1) and independent of the data.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from integrals import check_probability, check_sample
from loot_bets import loot_probability
from zhu_duchi import zd_log_odds

METHODS = ("loot", "zd", "zd-rand")


def confidence_interval(x, delta, method="loot", U=None):
    """Two-sided interval (low, high) for the mean of observations in [0, 1].

    The coverage is at least 1 - delta, and with "loot" it is exactly 1 - delta if the mean is in (0, 1).
    With "zd-rand" the interval can be empty, that is, low > high.
    """
    _check_method(method, U)
    check_probability("delta", delta)
    x = check_sample(x, upper=1.0)
    low = lower_bound(x, delta / 2, method, U)
    high = 1 - lower_bound(1 - x, delta / 2, method, None if U is None else 1 - U)
    return low, high


def lower_bound(x, alpha, method="loot", U=None):
    """Lower confidence bound for the mean: the smallest value that the test at level alpha does not reject.

    The coverage is at least 1 - alpha. The observations must be in [0, 1] with "loot", and nonnegative with
    "zd" and "zd-rand".
    """
    _check_method(method, U)
    check_probability("alpha", alpha)
    x = check_sample(x, upper=1.0 if method == "loot" else np.inf)

    # "zd" and "zd-rand" use the largest observation in place of the upper bound 1.
    top = 1.0 if method == "loot" else float(x.max())
    if top == 0:
        return 0.0
    x = x / top

    if method == "zd":
        goal = float(np.log(alpha / (1 - alpha)))
        return top * _last_positive(lambda m: goal - zd_log_odds(x, m), x, alpha)
    if method == "zd-rand":
        # For a mean m >= top the rejection probability is alpha * prod(x / m), so the bound can be above top.
        with np.errstate(divide="ignore"):
            log_top = np.log(alpha) + np.log(x).sum()
        if np.log(U) < log_top:
            return float(top * np.exp((log_top - np.log(U)) / x.size))
    return top * _last_positive(lambda m: loot_probability(x, m, alpha) - U, x, alpha)


def _check_method(method, U):
    if method not in METHODS:
        raise ValueError("method must be one of " + ", ".join(METHODS))
    if method != "zd":
        if U is None:
            raise ValueError("this method is randomized: draw U uniform on (0, 1), once and independently of the data")
        check_probability("U", U)


def _last_positive(f, x, alpha):
    """The point of [0, 1] where the nonincreasing function f stops to be positive.

    Brent's method started from the normal approximation. The error is about 1e-5 standard errors of the mean.
    """
    eps = 1e-12
    se = max(np.std(x) / np.sqrt(x.size), 1e-9)
    a = b = min(max(np.mean(x) + se * ndtri(alpha), 1e-3), 1 - 1e-3)
    fa = fb = f(a)
    step = max(0.05 * se, 1e-7)
    while fa <= 0 and a > eps:
        b = a
        a = max(eps, a - step)
        fa = f(a)
        step *= 3
    if fa <= 0:
        return 0.0
    while fb > 0 and b < 1 - eps:
        a = b
        b = min(1 - eps, b + step)
        fb = f(b)
        step *= 3
    if fb > 0:
        return 1.0
    return float(brentq(f, a, b, xtol=1e-5 * se + 1e-12, rtol=1e-13))
