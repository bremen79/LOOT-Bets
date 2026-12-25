import matplotlib.pyplot as plt
import numpy as np

from confidence_intervals import confidence_interval

n = 10000
delta = 0.05

rng = np.random.default_rng(42)

# i.i.d. uniform samples in [0,1]
x = rng.uniform(size=n)

# One uniform draw for the randomized methods, independent of the samples
U = rng.uniform()

# Intervals calculated on the first k samples, for some values of k.
# Each interval is valid for a sample size fixed in advance: this is not a confidence sequence.
sizes = np.unique(np.geomspace(1, n, 60).round().astype(int))

for method, label, color, style in (
    ("zd", "Zhu and Duchi", "#1baf7a", "-"),
    ("zd-rand", "Zhu and Duchi, randomized", "#eb6834", "-"),
    ("loot", "LOOT-Bets", "#2a78d6", "--"),
):
    u = None if method == "zd" else U
    low, high = np.transpose([confidence_interval(x[:k], delta, method, u) for k in sizes])
    print(f"{label}, n={n}: [{low[-1]:.4f}, {high[-1]:.4f}]")
    plt.plot(sizes, low, style, color=color, linewidth=2, label=label)
    plt.plot(sizes, high, style, color=color, linewidth=2)

plt.axhline(0.5, color="black", linewidth=0.8, linestyle=":", label="True mean")
plt.ylim(0, 1)
plt.xlim(1, n)
plt.xscale("log")
plt.xlabel("Number of samples (log scale)")
plt.ylabel("Confidence intervals")
plt.title(r"Confidence intervals for a uniform r.v. in [0,1], $\delta=0.05$")
plt.legend()
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.show()
