"""The leave-one-out integrals used by all the methods, and the checks of the inputs.

The integrands are log-concave, so we use Gauss-Legendre quadrature with 32 nodes on each side of the maximum,
only where the integrand is not negligible. All the n integrals share the same nodes.
"""
import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_LOG_DROP = 60.0                                     # the integrand is negligible exp(-60) below its peak


def _log_products(d, u):
    """sum_j log(1 + u d_j) for every node u, with one logarithm per block of factors."""
    rows = max(1, min(32, int(280 / np.log10(10.0 + max(d.max(), 0.0)))))     # the products cannot overflow
    size = rows * max(1, 4096 // rows)
    out = np.zeros(u.size)
    with np.errstate(divide="ignore", under="ignore"):
        for s in range(0, d.size, size):
            f = 1.0 + np.multiply.outer(d[s:s + size], u)
            out += np.log(np.multiply.reduceat(f, np.arange(0, len(f), rows), axis=0)).sum(axis=0)
    return out


def _log_product(d, u):
    return _log_products(d, np.array([u]))[0]


def _slope(d, u):
    """First derivative of the log product at u, and minus the second one."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = d / (1.0 + u * d)
        return r.sum(), np.dot(r, r)


def _mode(d):
    total = d.sum()
    if total <= 0:
        return 0.0
    if d.min() > -1 and _slope(d, 1.0)[0] >= 0:
        return 1.0
    lo, hi, u = 0.0, 1.0, min(0.5, total / np.dot(d, d))
    for _ in range(80):
        g, h = _slope(d, u)
        if g > 0:
            lo = u
        else:
            hi = u
        if abs(g) <= 1e-3 * np.sqrt(h):              # much closer than the width of the peak
            break
        v = u + g / h
        u = v if lo < v < hi else 0.5 * (lo + hi)
    return u


def _edge(d, mode, target, end, h):
    """A point between the mode and `end` where the log product is in [target - 5, target]."""
    if _log_product(d, end) >= target:
        return end
    a, b = mode, end                                 # the log product is above the target at a, below at b
    u = mode + np.sign(end - mode) * np.sqrt(2 * _LOG_DROP / h) if h > 0 else 0.5 * (a + b)
    for _ in range(80):
        if not min(a, b) < u < max(a, b):
            u = 0.5 * (a + b)
        s = _log_product(d, u)
        if target - 5 <= s <= target:
            return u
        if s > target:
            a = u
        else:
            b = u
        g = _slope(d, u)[0]
        u = u - (s - target + 1.0) / g if np.isfinite(s) and np.isfinite(g) and g != 0 else 0.5 * (a + b)
    return b


def loo_integrals(d):
    """int_0^1 prod_{j != i} (1 + u d_j) du for every i, divided by exp(shift); returns also shift."""
    mode = _mode(d)
    top, h = _log_product(d, mode), _slope(d, mode)[1]
    lo = _edge(d, mode, top - _LOG_DROP, 0.0, h) if mode > 0 else 0.0
    hi = _edge(d, mode, top - _LOG_DROP, 1.0, h) if mode < 1 else 1.0
    parts = [(a, b) for a, b in ((lo, mode), (mode, hi)) if b > a]
    u = np.concatenate([0.5 * (b - a) * _NODES + 0.5 * (a + b) for a, b in parts])
    w = np.concatenate([0.5 * (b - a) * _WEIGHTS for a, b in parts])
    logs = _log_products(d, u)
    shift = logs.max()
    w = w * np.exp(logs - shift)
    out = np.empty(d.size)
    for s in range(0, d.size, 4096):
        out[s:s + 4096] = (1.0 / (1.0 + np.multiply.outer(d[s:s + 4096], u))) @ w
    return out, shift


def check_sample(x, upper=np.inf):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x must be a nonempty one-dimensional array")
    if not (np.isfinite(x).all() and x.min() >= 0 and x.max() <= upper):
        raise ValueError("the observations must be " + ("in [0, 1]" if upper == 1 else "finite and nonnegative"))
    return x


def check_probability(name, v):
    if not 0 < v < 1:
        raise ValueError(name + " must be in (0, 1)")


def check_positive(name, v):
    if not 0 < v < np.inf:
        raise ValueError(name + " must be positive")
