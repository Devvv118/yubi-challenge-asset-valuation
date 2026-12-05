"""Latency, throughput and scaling measurements."""
import os
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.market.synth import BASE_CURVE, Market, MarketConfig, generate, to_bond
from src.pricing.pricer import clean_price, implied_spread
from src.valuation.baseline import ComparableBaseline
from src.valuation.conformal import interval, staleness_group
from src.valuation.features import FeatureBuilder
from src.valuation.pipeline import Result

WARMUP_CALLS = 20


def environment() -> dict[str, str]:
    packages = {p: version(p) for p in ("numpy", "pandas", "lightgbm", "scipy")}
    return {"python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpus": str(os.cpu_count()),
            **packages}


def latency(name: str, call, inputs) -> dict:
    """Time `call` once per input, after a short warm-up."""
    for item in inputs[:WARMUP_CALLS]:
        call(item)
    nanos = np.empty(len(inputs))
    for i, item in enumerate(inputs):
        start = time.perf_counter_ns()
        call(item)
        nanos[i] = time.perf_counter_ns() - start
    p50, p95, p99 = np.percentile(nanos, [50, 95, 99]) / 1e6
    return {"operation": name, "calls": len(inputs), "p50_ms": p50, "p95_ms": p95,
            "p99_ms": p99, "per_second": 1e9 / nanos.mean()}


class Quoter:
    """Values bonds on the last day of the market with a fitted pipeline."""

    def __init__(self, market: Market, result: Result):
        self.model = result.model
        self.calibrator = result.calibrator
        self.builder = FeatureBuilder(market.bonds.drop(columns="liquidity"), market.trades)
        self.day = market.curve.date.iloc[-1]
        self.day_index = len(market.curve) - 1
        self.curve = BASE_CURVE.shifted(float(market.curve.level_shift.iloc[-1]))
        self.bonds = {r.bond_id: to_bond(r) for r in market.bonds.itertuples()}
        self.bond_ids = [b for b in self.bonds if self.builder.row(b, self.day) is not None]

    def features(self, bond_ids) -> pd.DataFrame:
        return pd.DataFrame([self.builder.row(b, self.day) for b in bond_ids])

    def bounds(self, frame: pd.DataFrame, quantiles: np.ndarray):
        offsets = self.calibrator.offsets(self.day_index, staleness_group(frame.days_since_own))
        return interval(quantiles, offsets)

    def prices(self, bond_ids, quantiles: np.ndarray, lo, hi) -> list[tuple[float, ...]]:
        spreads = np.clip(np.column_stack([quantiles[:, 1], hi, lo]), -0.5, 5.0)
        return [tuple(clean_price(self.bonds[b], self.day, self.curve, float(s)) for s in row)
                for b, row in zip(bond_ids, spreads)]

    def quote(self, bond_ids):
        """Price and price range for a batch of bonds."""
        frame = self.features(bond_ids)
        quantiles = self.model.predict(frame)
        return self.prices(bond_ids, quantiles, *self.bounds(frame, quantiles))


def latency_table(quoter: Quoter, samples: int, seed: int = 0) -> pd.DataFrame:
    """Per-stage and end-to-end latency for single-bond requests."""
    rng = np.random.default_rng(seed)
    ids = [str(b) for b in rng.choice(quoter.bond_ids, samples)]
    frames = [quoter.features([b]) for b in ids]
    quantiles = [quoter.model.predict(f) for f in frames]
    spreads = [float(np.clip(q[0, 1], -0.5, 5.0)) for q in quantiles]
    prices = [clean_price(quoter.bonds[b], quoter.day, quoter.curve, s)
              for b, s in zip(ids, spreads)]
    n = range(samples)
    return pd.DataFrame([
        latency("price from spread", lambda i: clean_price(
            quoter.bonds[ids[i]], quoter.day, quoter.curve, spreads[i]), n),
        latency("spread from price", lambda i: implied_spread(
            quoter.bonds[ids[i]], quoter.day, quoter.curve, prices[i]), n),
        latency("stage 1: baseline and features", lambda i: quoter.features([ids[i]]), n),
        latency("stage 2: quantile model", lambda i: quoter.model.predict(frames[i]), n),
        latency("stage 3: conformal bounds", lambda i: quoter.bounds(frames[i], quantiles[i]), n),
        latency("end-to-end quote", lambda i: quoter.quote([ids[i]]), n),
    ])


def batch_table(quoter: Quoter, repeats: int = 3) -> pd.DataFrame:
    """Throughput of one-at-a-time requests against a single batch (best of `repeats`)."""
    ids = quoter.bond_ids

    def best(work) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            work()
            times.append(time.perf_counter() - start)
        return min(times)

    single = best(lambda: [quoter.quote([b]) for b in ids])
    batch = best(lambda: quoter.quote(ids))
    return pd.DataFrame([
        {"mode": "one bond per call", "bonds": len(ids), "seconds": single,
         "bonds_per_second": len(ids) / single, "speedup": 1.0},
        {"mode": "one batch", "bonds": len(ids), "seconds": batch,
         "bonds_per_second": len(ids) / batch, "speedup": single / batch},
    ])


def scaling_table(sizes, samples: int, seed: int = 42, progress=None) -> pd.DataFrame:
    """Baseline valuation cost as the universe and trade history grow."""
    rows = []
    for n_bonds in sizes:
        if progress:
            progress(f"scaling: {n_bonds} bonds")
        market = generate(MarketConfig(n_issuers=n_bonds // 5, n_bonds=n_bonds, seed=seed))
        start = time.perf_counter()
        model = ComparableBaseline(market.bonds.drop(columns="liquidity"), market.trades)
        build = time.perf_counter() - start
        day = market.curve.date.iloc[-1]
        ids = [str(b) for b in np.random.default_rng(0).choice(market.bonds.bond_id, samples)]
        timing = latency("baseline", lambda b: model.value(b, day), ids)
        rows.append({"bonds": n_bonds, "trades": len(market.trades), "index_build_s": build,
                     "p50_ms": timing["p50_ms"], "p99_ms": timing["p99_ms"],
                     "valuations_per_second": timing["per_second"]})
    return pd.DataFrame(rows)
