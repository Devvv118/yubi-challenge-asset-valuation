"""Monotone quantile LightGBM on the relative correction to the baseline.

LightGBM rejects monotone_constraints with its built-in quantile objective, so
this uses a smoothed pinball loss as a custom objective.

Guarantee: with all other inputs fixed, each predicted quantile is
non-decreasing in rating_id (worse credit), own_gap and level_gap.
It applies to the model output, not to the conformal bounds.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from src.valuation.features import FEATURES

INCREASING = ("rating_id", "own_gap", "level_gap")
SMOOTHING = 0.1  # in units of the target's robust scale
HESSIAN = 0.25   # constant curvature, sets the step size


def pinball_objective(quantile: float):
    def objective(pred: np.ndarray, data: lgb.Dataset):
        grad = expit((pred - data.get_label()) / SMOOTHING) - quantile
        return grad, np.full_like(grad, HESSIAN)
    return objective


class QuantileModel:
    def __init__(self, alpha: float = 0.1, seed: int = 0, max_iter: int = 300,
                 min_samples_leaf: int = 100):
        self.quantiles = (alpha / 2, 0.5, 1 - alpha / 2)
        self.seed = seed
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self._boosters: list[tuple[lgb.Booster, float]] = []
        self._scale = 1.0

    def fit(self, frame: pd.DataFrame, spread: np.ndarray) -> "QuantileModel":
        target = np.asarray(spread) / frame.base.to_numpy() - 1.0
        q25, q75 = np.quantile(target, (0.25, 0.75))
        self._scale = max((q75 - q25) / 1.349, 1e-6)
        scaled = target / self._scale
        features = frame[list(FEATURES)].to_numpy(dtype=float)

        self._boosters = []
        for q in self.quantiles:
            start = float(np.quantile(scaled, q))
            params = {
                "objective": pinball_objective(q),
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_data_in_leaf": self.min_samples_leaf,
                "monotone_constraints": [int(f in INCREASING) for f in FEATURES],
                "seed": self.seed,
                "deterministic": True,
                "force_row_wise": True,
                "num_threads": 1,
                "verbosity": -1,
            }
            data = lgb.Dataset(features, label=scaled - start)
            self._boosters.append(
                (lgb.train(params, data, num_boost_round=self.max_iter), start))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Spread quantiles, shape (rows, 3), guaranteed not to cross."""
        features = frame[list(FEATURES)].to_numpy(dtype=float)
        raw = np.column_stack([
            (booster.predict(features, raw_score=True) + start) * self._scale
            for booster, start in self._boosters])
        # Sorting monotone functions row by row keeps each rank monotone.
        return np.sort((1.0 + raw) * frame.base.to_numpy()[:, None], axis=1)
