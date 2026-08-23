"""Naive benchmarks: did the models learn anything at all?

WHY THIS EXISTS
---------------
Four architectures scoring 0.01397 to 0.01421 MAE tells you they agree with each
other. It does not tell you whether any of them beat a forecaster with no model
in it. Realised volatility is strongly persistent, so a rule as crude as "next
week will look like last week" is a serious competitor, and an accuracy figure
reported without that comparison is uninterpretable.

Two questions are answered here.

1. MAE. Do the trained models beat persistence, an exponentially weighted
   average, and a trailing mean, on exactly the same evaluation days? Each
   comparison is a Diebold-Mariano test on the daily loss differential, the same
   machinery used for the pre-registered hypotheses.

2. Directional accuracy. A DA of 69 per cent is meaningless without the base
   rate. If realised volatility falls on 65 per cent of days then always
   predicting "down" scores 65 per cent. The majority-class rate is the number
   DA must be read against.

Note on persistence and DA: persistence predicts exactly the reference level, so
`sign(pred - reference)` is always zero and its DA is degenerately 0 per cent.
That is a property of the metric definition, not a finding, which is why the
directional benchmark reported here is the majority-class rate rather than
persistence's DA.

GoF: each benchmark is a `NaiveForecaster` Strategy; `build_benchmarks` is the
Factory. Adding HAR-RV later is one new subclass and one line in the factory.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class NaiveForecaster(ABC):
    """Produces a forecast matrix from the realised-volatility history alone.

    Input and output are both (num_days, num_stocks). Position (t, i) of the
    output is the forecast issued on day t for stock i, and it may use only
    information observable at t. Rows with insufficient history are NaN and are
    masked out by the metric layer.
    """

    name: str

    @abstractmethod
    def predict(self, targets: np.ndarray, horizon: int) -> np.ndarray:
        ...


def trailing_rv(targets: np.ndarray, horizon: int) -> np.ndarray:
    """Realised volatility as at day t, i.e. `target[t - horizon]`.

    The target at day t spans days t+1 .. t+horizon, so the target at day
    t-horizon spans t-horizon+1 .. t: the trailing window ending on the forecast
    date. It is observed at t and shares no day with the target being predicted.
    """
    out = np.full_like(targets, np.nan, dtype=np.float64)
    if targets.shape[0] > horizon:
        out[horizon:] = targets[:-horizon]
    return out


class Persistence(NaiveForecaster):
    """The random-walk benchmark: next window equals the trailing window."""

    name = "Persistence"

    def predict(self, targets: np.ndarray, horizon: int) -> np.ndarray:
        return trailing_rv(targets, horizon)


@dataclass
class Ewma(NaiveForecaster):
    """RiskMetrics-style exponentially weighted average of trailing RV.

    Recursive on the observable trailing series, so no future information
    enters: f(t) = lam * f(t-1) + (1 - lam) * rv_now(t).
    """

    lam: float = 0.94
    name: str = "EWMA"

    def __post_init__(self) -> None:
        self.name = f"EWMA (lambda={self.lam})"

    def predict(self, targets: np.ndarray, horizon: int) -> np.ndarray:
        rv = trailing_rv(targets, horizon)
        out = np.full_like(rv, np.nan)
        state = None
        for t in range(rv.shape[0]):
            row = rv[t]
            if not np.isfinite(row).any():
                continue
            state = row.copy() if state is None else np.where(
                np.isfinite(row), self.lam * state + (1.0 - self.lam) * row, state)
            out[t] = state
        return out


@dataclass
class TrailingMean(NaiveForecaster):
    """Mean of the observable trailing RV over a fixed lookback window."""

    window: int = 60
    name: str = "Trailing mean"

    def __post_init__(self) -> None:
        self.name = f"Trailing mean ({self.window}d)"

    def predict(self, targets: np.ndarray, horizon: int) -> np.ndarray:
        rv = trailing_rv(targets, horizon)
        out = np.full_like(rv, np.nan)
        for t in range(rv.shape[0]):
            lo = max(0, t - self.window + 1)
            block = rv[lo:t + 1]
            if np.isfinite(block).any():
                out[t] = np.nanmean(block, axis=0)
        return out


def build_benchmarks(horizon: int = 5) -> list[NaiveForecaster]:
    """Factory: the benchmark set reported alongside the four tiers.

    Three trailing-mean windows are included deliberately. A single window
    beating the models could be a lucky choice of lookback; if 20, 60 and 120
    days all beat them, the result is a property of smoothing rather than of one
    tuned constant.
    """
    return [Persistence(), Ewma(lam=0.94),
            TrailingMean(window=20), TrailingMean(window=60),
            TrailingMean(window=120)]


def level_dispersion(pred: np.ndarray, targets: np.ndarray,
                     horizon: int) -> dict[str, float]:
    """Diagnostic: does a forecaster reproduce the cross-sectional LEVEL of risk?

    The six model inputs are 60-day rolling per-stock z-scores, so each stock's
    own volatility level is standardised away before the model sees it, while the
    target is raw realised volatility. A model fed only z-scores can learn the
    shape of variation around each stock's recent norm but has no channel through
    which to learn that one stock is structurally twice as volatile as another.

    This function measures whether that shows up. For each stock it takes the
    mean forecast and the mean realised value across the evaluation period, then
    reports the cross-sectional standard deviation of each and their correlation.
    A forecaster that cannot represent level will show much lower dispersion than
    the targets, and a weak correlation with them.
    """
    rv_now = trailing_rv(targets, horizon)
    valid = np.isfinite(pred) & np.isfinite(targets) & np.isfinite(rv_now)
    p = np.where(valid, pred, np.nan)
    t = np.where(valid, targets, np.nan)
    pm = np.nanmean(p, axis=0)
    tm = np.nanmean(t, axis=0)
    ok = np.isfinite(pm) & np.isfinite(tm)
    if ok.sum() < 3:
        return {"pred_level_sd": float("nan"), "target_level_sd": float("nan"),
                "dispersion_ratio": float("nan"), "level_correlation": float("nan")}
    psd, tsd = float(np.std(pm[ok])), float(np.std(tm[ok]))
    return {"pred_level_sd": psd, "target_level_sd": tsd,
            "dispersion_ratio": psd / tsd if tsd else float("nan"),
            "level_correlation": float(np.corrcoef(pm[ok], tm[ok])[0, 1])}


def direction_base_rates(targets: np.ndarray, horizon: int) -> dict[str, float]:
    """Base rates the directional accuracy of any model must be read against.

    Returns the share of (day, stock) comparisons in which realised volatility
    rose, the share in which it fell, and the majority-class rate, which is the
    accuracy of always predicting the more common direction.
    """
    rv_now = trailing_rv(targets, horizon)
    valid = np.isfinite(rv_now) & np.isfinite(targets)
    diff = (targets - rv_now)[valid]
    n = diff.size
    if n == 0:
        return {"n": 0, "up_rate_pct": float("nan"),
                "down_rate_pct": float("nan"), "majority_class_pct": float("nan")}
    up = float(np.mean(diff > 0) * 100.0)
    down = float(np.mean(diff < 0) * 100.0)
    return {"n": int(n), "up_rate_pct": up, "down_rate_pct": down,
            "majority_class_pct": max(up, down)}
