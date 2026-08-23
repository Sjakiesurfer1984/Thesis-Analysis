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

HARVEY, LEYBOURNE AND NEWBOLD (1997), AND A BUG THAT WAS HERE
-------------------------------------------------------------
HLN show that the DM statistic over-rejects in finite samples and give the
correction

    DM* = DM * sqrt( [ n + 1 - 2h + h(h-1)/n ] / n )

where **h is the forecast horizon**, and prescribe comparing DM* against the
Student t distribution with n-1 degrees of freedom rather than the normal.

This function previously passed the Newey-West HAC lag into the h slot. The
two are different quantities and here they were different numbers: the
configured horizon is 5 days and the configured HAC lag is 9. Every statistic
and p-value produced before this fix used 9 where 5 belonged. The horizon is
now a required argument so the substitution cannot happen silently again.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t


@dataclass(frozen=True)
class DMTestResult:
    tier_a: int
    tier_b: int
    mean_diff: float          # mean(loss_A - loss_B); < 0 means A better
    dm_statistic: float
    p_value: float
    n_observations: int
    lag: int                  # Newey-West HAC truncation lag
    horizon: int              # forecast horizon, used by the HLN correction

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
    *,
    horizon: int,
) -> DMTestResult:
    """DM test on two aligned daily loss series.

    loss_a, loss_b are (num_days,) vectors of per-day loss for models A and
    B over the SAME trading days, in the same order. Build them with
    metrics.forecast_metrics.daily_mae and align on dates before calling.

    ``lag`` is the Newey-West truncation lag for the long-run variance.
    ``horizon`` is the forecast horizon in days and is keyword-only, because
    passing it positionally is exactly how it came to be confused with ``lag``.
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return DMTestResult(tier_a, tier_b, float(np.mean(d)) if n else float("nan"),
                            0.0, 1.0, n, lag, horizon)

    dbar = d.mean()
    lr_var = _newey_west_long_run_variance(d, lag)
    if lr_var <= 0:
        return DMTestResult(tier_a, tier_b, float(dbar), 0.0, 1.0, n, lag, horizon)

    dm = dbar / np.sqrt(lr_var / n)

    # Harvey, Leybourne & Newbold (1997), equation 9. h is the FORECAST
    # HORIZON. A degenerate factor (possible only if h were absurdly large
    # relative to n) is refused rather than square-rooted into a NaN.
    h = int(horizon)
    factor = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if factor > 0:
        dm *= np.sqrt(factor)

    # HLN prescribe the t distribution with n-1 degrees of freedom, not the
    # normal. At n in the hundreds the two agree to several decimals; it is
    # used because it is what the correction specifies.
    p = 2.0 * student_t.sf(abs(dm), df=n - 1)
    return DMTestResult(tier_a, tier_b, float(dbar), float(dm), float(p), n, lag,
                        h)
