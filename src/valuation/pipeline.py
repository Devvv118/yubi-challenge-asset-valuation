"""Time-ordered train / calibrate / test run.

Training and calibration use observed trades only. The interval targets the
spread of the next trade, so it includes trading noise.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.valuation.breaker import BreakerConfig, ShockBreaker
from src.valuation.conformal import RollingConformal, interval, scores, staleness_group
from src.valuation.features import FeatureBuilder
from src.valuation.model import QuantileModel
from src.market.synth import Market


@dataclass(frozen=True)
class Split:
    """Trading-day indices where each stage starts."""
    warmup: int = 60
    calibrate: int = 320
    test: int = 400
    eval_every: int = 5


@dataclass
class Result:
    model: QuantileModel
    trades: pd.DataFrame  # test-period trades with static and adaptive intervals
    grid: pd.DataFrame    # all bonds on sampled test days (for truth scoring)
    thresholds: tuple[float, float]
    calibrator: RollingConformal  # adaptive state after the last day


def _frame(builder, pairs) -> pd.DataFrame:
    rows = [builder.row(bond_id, day) for bond_id, day in pairs]
    return pd.DataFrame([r for r in rows if r is not None])


def flags(frame: pd.DataFrame, thresholds) -> np.ndarray:
    """reliable / wide uncertainty / refer to human, by absolute spread width."""
    width = (frame.hi - frame.lo).to_numpy()
    out = np.where(width > thresholds[0], "wide uncertainty", "reliable").astype(object)
    refer = (~(width <= thresholds[1])) | (frame.effective_n.to_numpy() < 3) \
        | (frame["mid"].to_numpy() <= 0)
    if "breaker" in frame:
        refer |= frame.breaker.to_numpy(dtype=bool)
    out[refer] = "refer to human"
    return out


def _apply(frame, quantiles, offsets, suffix=""):
    lo, hi = interval(quantiles, offsets)
    frame["lo" + suffix], frame["hi" + suffix] = lo, hi


def run(market: Market, split: Split = Split(), model: QuantileModel | None = None,
        min_group: int = 100, breaker: BreakerConfig | None = None) -> Result:
    bonds = market.bonds.drop(columns="liquidity", errors="ignore")
    builder = FeatureBuilder(bonds, market.trades)
    days = list(market.curve.date)
    if not 0 < split.warmup < split.calibrate < split.test < len(days):
        raise ValueError("split must be increasing and inside the data")
    day_index = {d: i for i, d in enumerate(days)}

    observed = market.trades[market.trades.date >= days[split.warmup]]
    frame = _frame(builder, zip(observed.bond_id, observed.date))
    frame = frame.merge(observed[["date", "bond_id", "spread"]], on=["date", "bond_id"])
    frame["day"] = frame.date.map(day_index)
    frame["group"] = staleness_group(frame.days_since_own)

    train = frame[frame.day < split.calibrate]
    calib = frame[(frame.day >= split.calibrate) & (frame.day < split.test)]
    test = frame[frame.day >= split.test]
    model = (model or QuantileModel()).fit(train, train.spread.to_numpy())

    miss = 2 * model.quantiles[0]  # target miss rate matches the model's quantiles
    window = split.test - split.calibrate
    static = RollingConformal(miss, window=window, min_group=min_group)
    adaptive = RollingConformal(miss, window=window, min_group=min_group)
    calib_q = model.predict(calib)
    calib_scores = scores(calib_q, calib.spread)
    for day in sorted(calib.day.unique()):
        mask = (calib.day == day).to_numpy()
        for calibrator in (static, adaptive):
            calibrator.add(int(day), calib.group.to_numpy()[mask], calib_scores[mask])

    reference = calib.copy()
    _apply(reference, calib_q, static.offsets(split.test, calib.group))
    width = reference.hi - reference.lo
    thresholds = (float(width.quantile(0.80)), float(width.quantile(0.95)))

    grid_days = days[split.test::split.eval_every]
    grid = _frame(builder, [(b, d) for d in grid_days for b in bonds.bond_id])
    grid["day"] = grid.date.map(day_index)
    grid["group"] = staleness_group(grid.days_since_own)

    guard = None if breaker is None else ShockBreaker(miss, window, min_group, breaker)

    def quote(frame, day):
        """Adaptive quotes for `day`, shifted and marked while the breaker is on."""
        raw = model.predict(frame)
        q, calibrator = raw, adaptive
        if guard:
            q, calibrator = guard.adjust(raw), guard.calibrator(adaptive)
            frame["breaker"] = guard.tripped
        frame["mid"] = q[:, 1]
        _apply(frame, q, calibrator.offsets(day, frame.group))
        return raw

    done_trades, done_grid = [], []
    for day in range(split.test, len(days)):
        today = test[test.day == day].copy()
        if len(today):
            raw = quote(today, day)
            today["raw_lo"], today["raw_hi"] = raw[:, 0], raw[:, 2]
            _apply(today, raw, static.offsets(split.test, today.group), "_static")
        sampled = grid[grid.day == day].copy()
        if len(sampled):
            quote(sampled, day)
            done_grid.append(sampled)
        # Only now are today's outcomes revealed to the calibrator.
        if len(today):
            quoting_normally = not (guard and guard.tripped)
            if quoting_normally:
                adaptive.add(day, today.group, scores(raw, today.spread))
                adaptive.adapt((today.spread < today.lo) | (today.spread > today.hi))
            if guard:
                adaptive = guard.observe(day, today.group, raw, today.lo, today.hi,
                                         today.spread, adaptive)
            done_trades.append(today)

    trades_out = pd.concat(done_trades, ignore_index=True)
    grid_out = pd.concat(done_grid, ignore_index=True)
    grid_out["flag"] = flags(grid_out, thresholds)
    return Result(model, trades_out, grid_out, thresholds, adaptive)
