"""Forecast-quality metrics computed from predictions and targets.

Every metric here is a pure function of two aligned arrays of shape
(num_days, num_stocks): the model predictions and the realised-volatility
targets. Nothing in this module knows about tiers, storage, or regimes.

The metric set follows the thesis, Section 3.5:

  Primary   : MAE, Directional Accuracy (DA)
  Supplement: RMSPE
  Diagnostic: per-day MAE series (feeds the Diebold-Mariano test)

GoF: each metric is a Strategy (a ForecastMetric implementation) so the
pipeline can iterate over a list of metrics without knowing their internals,
and new metrics (QLIKE for the PhD, say) drop in without touching callers.

NaN policy: pairs where either prediction or target is NaN are masked out
before any reduction. This is masking, never winsorisation, so the extreme
2020/2022 volatility events are retained in full.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


def _finite_mask(pred: np.ndarray, targ: np.ndarray) -> np.ndarray:
    """Boolean mask of positions where both arrays are finite."""
    return np.isfinite(pred) & np.isfinite(targ)


def daily_mae(pred: np.ndarray, targ: np.ndarray) -> np.ndarray:
    """Mean absolute error per day, averaged across stocks.

    Input arrays are (num_days, num_stocks). Returns a (num_days,) vector,
    one MAE per trading day. This per-day series is the quantity the
    Diebold-Mariano test consumes, because the thesis DM test is defined
    over the daily loss differential with a HAC variance estimator.
    """
    pred = np.asarray(pred, dtype=np.float64)
    targ = np.asarray(targ, dtype=np.float64)
    abs_err = np.abs(pred - targ)
    mask = _finite_mask(pred, targ)
    abs_err = np.where(mask, abs_err, np.nan)
    return np.nanmean(abs_err, axis=1)


class ForecastMetric(ABC):
    """Strategy interface: reduce (pred, targ) to a single scalar."""

    name: str

    @abstractmethod
    def compute(self, pred: np.ndarray, targ: np.ndarray) -> float:
        ...


class MAE(ForecastMetric):
    name = "mae"

    def compute(self, pred: np.ndarray, targ: np.ndarray) -> float:
        pred = np.asarray(pred, dtype=np.float64)
        targ = np.asarray(targ, dtype=np.float64)
        mask = _finite_mask(pred, targ)
        return float(np.mean(np.abs(pred[mask] - targ[mask])))


class RMSPE(ForecastMetric):
    """Root mean square percentage error, reported as a percentage.

    Supplementary metric, included for comparability with Chen and Robert
    (2022). The target is floored at ``eps`` before division so a near-zero
    realised volatility cannot explode the ratio; volatility is a standard
    deviation so genuine zeros do not occur, the floor only guards numerics.
    """
    name = "rmspe_pct"

    def __init__(self, eps: float = 1e-8) -> None:
        self._eps = eps

    def compute(self, pred: np.ndarray, targ: np.ndarray) -> float:
        pred = np.asarray(pred, dtype=np.float64)
        targ = np.asarray(targ, dtype=np.float64)
        mask = _finite_mask(pred, targ)
        p, t = pred[mask], targ[mask]
        denom = np.clip(np.abs(t), self._eps, None)
        return float(np.sqrt(np.mean(((p - t) / denom) ** 2)) * 100.0)


@dataclass(frozen=True)
class DirectionalAccuracy(ForecastMetric):
    """Directional accuracy: did the model call the direction of change right.

    The thesis defines DA as the proportion of predictions that correctly
    call whether realised volatility will rise or fall relative to the
    current period. We operationalise "current period" as the previous
    trading day's realised volatility (the last observed target), which is
    the natural reference available in the saved arrays:

        predicted direction = sign(pred_t     - target_{t-1})
        actual direction    = sign(target_t   - target_{t-1})
        hit                 = predicted direction == actual direction

    The first day of each series has no predecessor and is dropped. This
    reference choice is a documented modelling decision; if your thesis text
    fixes a different baseline for "current period", swap it here and nothing
    else changes (that is why DA is its own Strategy).
    """
    name: str = "da_pct"

    def compute(self, pred: np.ndarray, targ: np.ndarray) -> float:
        pred = np.asarray(pred, dtype=np.float64)
        targ = np.asarray(targ, dtype=np.float64)
        if pred.shape[0] < 2:
            return float("nan")
        prev = targ[:-1]
        pred_dir = np.sign(pred[1:] - prev)
        actual_dir = np.sign(targ[1:] - prev)
        mask = (
            np.isfinite(pred[1:]) & np.isfinite(targ[1:]) & np.isfinite(prev)
        )
        # Treat a flat move (sign 0) on the actual side as its own class so a
        # flat prediction only scores when the truth is also flat.
        hits = (pred_dir == actual_dir) & mask
        return float(np.sum(hits) / np.sum(mask) * 100.0)


DEFAULT_METRICS: list[ForecastMetric] = [MAE(), DirectionalAccuracy(), RMSPE()]
