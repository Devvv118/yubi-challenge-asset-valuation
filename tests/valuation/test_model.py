import numpy as np
import pandas as pd
import pytest

from src.valuation.features import FEATURES
from src.valuation.model import INCREASING, QuantileModel


def make_frame(n, seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({f: rng.normal(size=n) for f in FEATURES})
    frame["rating_id"] = rng.integers(0, 6, n)
    frame["base"] = rng.uniform(0.005, 0.05, n)
    # Includes an effect against the constraint (negative in own_gap).
    relative = 0.05 * frame.rating_id - 0.1 * frame.own_gap + 0.2 * rng.standard_normal(n)
    return frame, (frame.base * (1 + relative)).to_numpy()


@pytest.fixture(scope="module")
def fitted():
    return QuantileModel().fit(*make_frame(4000, 0))


@pytest.mark.parametrize("feature", INCREASING)
def test_monotone_in_constrained_features(fitted, feature):
    frame, _ = make_frame(500, 1)
    higher = frame.copy()
    higher[feature] = higher[feature] + 1
    assert (fitted.predict(higher) >= fitted.predict(frame) - 1e-12).all()


def test_custom_objective_produces_real_quantiles(fitted):
    frame, spread = make_frame(4000, 2)
    q = fitted.predict(frame)
    assert np.mean(spread < q[:, 0]) == pytest.approx(0.05, abs=0.04)
    assert np.mean(spread < q[:, 1]) == pytest.approx(0.50, abs=0.07)
    assert np.mean(spread > q[:, 2]) == pytest.approx(0.05, abs=0.04)


def test_training_is_deterministic():
    frame, spread = make_frame(1000, 3)
    a = QuantileModel(max_iter=30).fit(frame, spread).predict(frame)
    b = QuantileModel(max_iter=30).fit(frame, spread).predict(frame)
    np.testing.assert_array_equal(a, b)
