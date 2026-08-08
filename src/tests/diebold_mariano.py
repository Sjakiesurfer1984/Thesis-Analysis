"""Diebold-Mariano test on daily loss-differential series (thesis 3.5.3).

This is the forecast-accuracy test for H1 (Tier 3 vs Tier 1) and H3
(Tier 3 vs Tier 4). It operates on the DAILY loss series, one loss per
trading day per model (here the per-day MAE across stocks), NOT on per-job
scalar summaries. Serial correlation in the daily loss differential is
handled with a Newey-West HAC variance estimator at lag q (default 9), as
the thesis specifies, because per-day errors are autocorrelated and a naive
variance would understate the standard error.

  d_t   = loss_A_t - loss_B_t                (daily loss differential)
  dbar  = mean(d_t)
  var   = HAC_NW(d_t, q) / T                 (long-run variance of the mean)
  DM    = dbar / sqrt(var)   ~  N(0, 1)      under H0: equal accuracy

A negative DM with A = Tier 3 means Tier 3 has the lower loss (it is better).
Two-sided p-value from the standard normal. Harvey-Leybourne-Newbold small
sample correction is applied to the statistic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class DMTestResult:
    tier_a: int
    tier_b: int
    mean_diff: float          # mean(loss_A - loss_B); < 0 means A better
    dm_statistic: float
    p_value: float
    n_observations: int
    lag: int

    @property
    def reject_at_005(self) -> bool:
        return self.p_value < 0.05


def _newey_west_long_run_variance(d: np.ndarray, lag: int) -> float:
    """Newey-West HAC estimate of the long-run variance of the series mean."""
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    d = d - d.mean()
    gamma0 = np.dot(d, d) / n
    var = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)          # Bartlett kernel
        gamma_k = np.dot(d[k:], d[:-k]) / n
        var += 2.0 * weight * gamma_k
    return var


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    tier_a: int,
    tier_b: int,
    lag: int = 9,
) -> DMTestResult:
    """DM test on two aligned daily loss series.

    loss_a, loss_b are (num_days,) vectors of per-day loss for models A and
    B over the SAME trading days, in the same order. Build them with
    metrics.forecast_metrics.daily_mae and align on dates before calling.
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return DMTestResult(tier_a, tier_b, float(np.mean(d)) if n else float("nan"),
                            0.0, 1.0, n, lag)

    dbar = d.mean()
    lr_var = _newey_west_long_run_variance(d, lag)
    if lr_var <= 0:
        return DMTestResult(tier_a, tier_b, float(dbar), 0.0, 1.0, n, lag)

    dm = dbar / np.sqrt(lr_var / n)

    # Harvey, Leybourne & Newbold (1997) small-sample correction.
    hln = np.sqrt((n + 1 - 2 * lag + lag * (lag - 1) / n) / n)
    dm *= hln

    p = 2.0 * (1.0 - norm.cdf(abs(dm)))
    return DMTestResult(tier_a, tier_b, float(dbar), float(dm), float(p), n, lag)
