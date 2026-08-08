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


class SequentialMetric(ForecastMetric):
    """A metric whose value depends on the temporal ORDER of the rows.

    MAE and RMSPE are pointwise: they reduce over (day, stock) pairs and are
    invariant to row order, so they can be computed on any concatenation of
    days. Directional accuracy is not. It compares each day against an
    earlier day, so it is only meaningful on a contiguous, correctly ordered
    trading-day axis belonging to a single seed.

    Interface Segregation (the I in SOLID): pointwise metrics are not forced
    to accept a date axis they do not need, and a caller holding a date axis
    can no longer feed a shuffled matrix to a metric that silently depends on
    ordering. Anything order-dependent declares itself by implementing this
    interface, and the aggregation layer routes it down the date-aware path.
    """

    @abstractmethod
    def hit_counts(
        self,
        pred: np.ndarray,
        targ: np.ndarray,
        dates: np.ndarray | None = None,
        day_mask: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """Return (hits, comparisons) so results can be pooled exactly.

        Counts rather than a ratio, because pooling across seeds or regimes
        must sum numerators and denominators. Averaging per-seed percentages
        would weight unequal day counts equally.
        """

    def compute_sequential(
        self,
        pred: np.ndarray,
        targ: np.ndarray,
        dates: np.ndarray | None = None,
        day_mask: np.ndarray | None = None,
    ) -> float:
        hits, total = self.hit_counts(pred, targ, dates, day_mask)
        return float("nan") if total == 0 else float(hits / total * 100.0)


@dataclass(frozen=True)
class DirectionalAccuracy(SequentialMetric):
    """Directional accuracy: did the model call the direction of change right.

    Thesis Section 3.5.2 defines DA as the proportion of predictions that
    correctly call whether realised volatility will rise or fall "relative to
    the current period". The reference must therefore be the realised
    volatility as at the forecast date: same estimator, same window length as
    the target, and known at forecast time.

    WHY THE REFERENCE IS target_{t-H} AND NOT target_{t-1}
    ------------------------------------------------------
    The target is forward looking by construction (`features.py`):

        target_t = sqrt( sum of squared log returns over days t+1 .. t+H )

    so target_{t-1} spans days t .. t+H-1. Using that as "the current period"
    is wrong twice over. It is not observable at time t, because H-1 of its H
    days lie in the future, which contradicts the temporal-buffer discipline
    the thesis enforces everywhere else (Sections 3.7.2, 3.7.3). And it
    overlaps target_t in H-1 of H days, so the difference collapses to a
    single day swapping in and out, which makes the sign of the "actual" move
    close to noise rather than a move in volatility.

    Shifting by the horizon instead of by one day fixes both. target_{t-H}
    spans days t-H+1 .. t: the trailing H-day realised volatility ending on
    the forecast date. It is fully observed at time t and shares no day with
    target_t. Hence:

        rv_now_t   = target_{t-H}                  (trailing, observed)
        pred_dir   = sign(pred_t   - rv_now_t)
        actual_dir = sign(target_t - rv_now_t)
        hit        = pred_dir == actual_dir

    The first H rows of a series have no reference and are dropped.

    CONTIGUITY GUARD
    ----------------
    The shift is positional, so it is valid only where row t-H really is H
    trading days before row t. When a `dates` axis is supplied, any pair whose
    calendar separation falls outside [H, max_calendar_gap_days] is dropped,
    which removes pairs straddling a hole in the series. Passing no dates
    asserts that the caller knows the rows are consecutive trading days.
    """
    name: str = "da_pct"
    horizon: int = 5
    max_calendar_gap_days: int = 14

    def hit_counts(
        self,
        pred: np.ndarray,
        targ: np.ndarray,
        dates: np.ndarray | None = None,
        day_mask: np.ndarray | None = None,
    ) -> tuple[int, int]:
        pred = np.asarray(pred, dtype=np.float64)
        targ = np.asarray(targ, dtype=np.float64)
        h = self.horizon
        if pred.shape[0] <= h:
            return 0, 0

        rv_now = targ[:-h]                       # target_{t-H}: trailing RV
        p, t = pred[h:], targ[h:]                # aligned on day t
        pred_dir = np.sign(p - rv_now)
        actual_dir = np.sign(t - rv_now)

        valid = np.isfinite(p) & np.isfinite(t) & np.isfinite(rv_now)

        if dates is not None:
            d = np.asarray(dates).astype("datetime64[D]")
            gap = (d[h:] - d[:-h]).astype("timedelta64[D]").astype(int)
            contiguous = (gap >= h) & (gap <= self.max_calendar_gap_days)
            valid &= contiguous[:, None]

        if day_mask is not None:
            valid &= np.asarray(day_mask, dtype=bool)[h:][:, None]

        # A flat move (sign 0) is its own class: a flat call scores only when
        # the truth is also flat. With continuous values this is vanishingly
        # rare, but it keeps the comparison total rather than quietly biased.
        hits = int(np.sum((pred_dir == actual_dir) & valid))
        return hits, int(np.sum(valid))

    def compute(self, pred: np.ndarray, targ: np.ndarray) -> float:
        """Order-dependent. Valid only on one seed's contiguous day axis.

        Prefer `compute_sequential`, which takes the date axis and can drop
        pairs that straddle a gap. This overload exists so DA still satisfies
        the plain ForecastMetric contract.
        """
        return self.compute_sequential(pred, targ, dates=None, day_mask=None)


def default_metrics(horizon: int = 5) -> list[ForecastMetric]:
    """Factory for the thesis metric set (Section 3.5), horizon-aware for DA.

    The horizon must match the target's forward window in the experiment
    code (`features.py`, `forward_horizon_days`). It is the only place the
    two repositories have to agree on a number.
    """
    return [MAE(), DirectionalAccuracy(horizon=horizon), RMSPE()]


DEFAULT_METRICS: list[ForecastMetric] = default_metrics()
