"""Risk-free zero curve with continuous compounding."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroCurve:
    tenors: tuple[float, ...]
    zeros: tuple[float, ...]

    def __post_init__(self):
        if len(self.tenors) != len(self.zeros) or not self.tenors:
            raise ValueError("tenors and zeros must be non-empty and equal length")
        if np.any(np.diff(self.tenors) <= 0):
            raise ValueError("tenors must be strictly increasing")

    def zero(self, t):
        """Linear interpolation, flat extrapolation."""
        return np.interp(t, self.tenors, self.zeros)

    def shifted(self, shift: float) -> "ZeroCurve":
        return ZeroCurve(self.tenors, tuple(z + shift for z in self.zeros))
