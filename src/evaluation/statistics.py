"""Uncertainty on the reported numbers."""
import numpy as np
import pandas as pd
from scipy import stats


def mean_interval(values, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and Student-t confidence interval across independent runs."""
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        raise ValueError("need at least two values")
    half = stats.t.ppf(0.5 + level / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def block_bootstrap(values, days, block: int, n_boot: int = 2000,
                    level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile interval, resampling runs of `block` consecutive days.

    Valuations on the same or neighbouring days are correlated, so resampling
    single rows would make the interval far too narrow.
    """
    frame = pd.DataFrame({"day": np.asarray(days), "value": np.asarray(values, dtype=float)})
    daily = frame.groupby("day").value.agg(["sum", "count"]).to_numpy()
    n = len(daily)
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and the number of days")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    totals = daily[index].sum(axis=1)
    means = totals[:, 0] / totals[:, 1]
    tail = 50 * (1 - level)
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(frame.value.mean()), float(low), float(high)
