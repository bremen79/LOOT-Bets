# LOOT-Bets: Leave-One-Out Testing Bets

Code for the paper [*Leave-One-Out Testing by Betting*](https://arxiv.org/abs/2612.40567) by Francesco Orabona.

Tests and confidence intervals for the mean of independent observations, for any sample size:

| Method | Observations | Guarantee |
|---|---|---|
| **LOOT-Bets** | in [0, 1] | exact size and exact coverage, randomized |
| **ZD** | nonnegative | the test of [Zhu and Duchi (2026)](https://arxiv.org/abs/2609.05360) based on their p-value `T_bin+` |
| **ZD-rand** | nonnegative | the randomized version of ZD: at least as powerful, with the same guarantee |

| File | Content |
|---|---|
| `loot_bets.py` | test of LOOT-Bets |
| `zhu_duchi.py` | test of Zhu and Duchi |
| `zhu_duchi_randomized.py` | test of ZD-rand |
| `confidence_intervals.py` | confidence bounds and intervals of the three methods |
| `integrals.py` | integrals shared by all the methods |
| `demo.py` | example of the confidence intervals, with a figure |

The code needs numpy and scipy, and the demo also matplotlib:

    pip install -r requirements.txt

## Demo

    python demo.py

It calculates the 95% intervals of the three methods on the first `k` of 10000 uniform samples, for some values of `k`:

![demo](figures/demo.png)

Each interval is valid for a sample size fixed in advance, so this is not a confidence sequence.

## Example

```python
import numpy as np
from loot_bets import loot_rejection_probability
from zhu_duchi import zd_pvalue
from zhu_duchi_randomized import zd_rand_rejection_probability
from confidence_intervals import confidence_interval, lower_bound

rng = np.random.default_rng(42)
x = rng.beta(2, 8, 100)
U = rng.uniform()      # draw it once, independently of the data

# Tests of "the mean is 0.15" against larger means, at level 5%
reject_loot = U < loot_rejection_probability(x, 0.15, 0.05)
reject_zd = zd_pvalue(x, 0.15) <= 0.05
reject_zd_rand = U < zd_rand_rejection_probability(x, 0.15, 0.05)

# 95% confidence intervals for the mean, for observations in [0, 1]
low, high = confidence_interval(x, 0.05, "loot", U)
low, high = confidence_interval(x, 0.05, "zd")
low, high = confidence_interval(x, 0.05, "zd-rand", U)

# 95% lower confidence bound; "zd" and "zd-rand" do not need an upper bound on the observations
low = lower_bound(x, 0.05, "zd-rand", U)
```

Do not draw `U` again if you do not like the result: the guarantees hold only for a single draw.

If the observations are in another known interval, rescale them to [0, 1] first, and rescale the interval back.

## Citation

```bibtex
@article{orabona2026loot,
  author = {Orabona, Francesco},
  title = {Leave-One-Out Testing by Betting},
  journal = {arXiv preprint arXiv:2612.40567},
  year = {2026}
}
```

## License

MIT, see `LICENSE`.
