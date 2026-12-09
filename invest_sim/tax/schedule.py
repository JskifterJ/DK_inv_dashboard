"""Vectorised piecewise-linear tax schedules.

Swiss scales (federal and cantonal) are published as knots: "for X francs of
income the tax is T, and for each further 100 francs, r more". That is exactly a
piecewise-linear function, so one interpolation evaluates it for a whole array of
Monte Carlo paths at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PiecewiseSchedule:
    """Tax(x) = linear interpolation between knots, `top_rate` beyond the last knot.

    Below the first knot the tax is zero up to that knot's income, which matches a
    scale whose first knot is (exempt amount, 0).
    """

    incomes: tuple[float, ...]
    taxes: tuple[float, ...]
    top_rate: float

    @classmethod
    def from_knots(cls, knots: list[list[float]], top_rate: float) -> PiecewiseSchedule:
        xs = tuple(float(k[0]) for k in knots)
        ts = tuple(float(k[1]) for k in knots)
        if list(xs) != sorted(xs):
            raise ValueError("schedule knots must be sorted by income")
        if xs[0] > 0 and ts[0] == 0:
            xs, ts = (0.0, *xs), (0.0, *ts)
        return cls(xs, ts, float(top_rate))

    def __call__(self, x: np.ndarray | float) -> np.ndarray:
        x = np.maximum(np.asarray(x, dtype=float), 0.0)
        inside = np.interp(x, self.incomes, self.taxes)
        above = self.taxes[-1] + (x - self.incomes[-1]) * self.top_rate
        return np.where(x > self.incomes[-1], above, inside)

    def average_rate(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        safe = np.where(x > 0, x, 1.0)
        return np.where(x > 0, self(x) / safe, 0.0)


def progressive_two_bracket(amount: np.ndarray, threshold: float, low: float, high: float) -> np.ndarray:
    """Tax at `low` up to `threshold`, `high` above it; zero for non-positive amounts."""
    a = np.maximum(np.asarray(amount, dtype=float), 0.0)
    return np.minimum(a, threshold) * low + np.maximum(a - threshold, 0.0) * high
