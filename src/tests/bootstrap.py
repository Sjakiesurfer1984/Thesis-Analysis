"""Bootstrap difference-of-differences test for H2 (thesis 1.2.2).

H2 asks whether Tier 3 beats Tier 2 by a LARGER margin in stressed regimes
(high-volatility days and regime-transition windows) than in calm ones.
That is a difference of differences:

    gap(regime)   = mean_daily_MAE_Tier3(regime) - mean_daily_MAE_Tier2(regime)
    DoD           = gap(stressed) - gap(calm)

Tier 3 winning by more in stress means its gap is more negative in the
stressed regime, so DoD < 0 supports H2.

Significance is a day-level bootstrap: resample trading days WITH replacement
independently within each regime, recompute the DoD each time (default 10,000
resamples), and read the 95 percent confidence interval off the resample
distribution. H2 is supported when the interval does not cross zero and the
point estimate is in the hypothesised direction.

Resampling whole days (not stock-days) preserves the cross-sectional
dependence within a day, which is the right unit of independence here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    tier_a: int                     # 3
    tier_b: int                     # 2
    diff_of_diffs: float            # observed DoD (gap_stressed - gap_calm)
    gap_stressed: float
    gap_calm: float
    ci_lower: float
    ci_upper: float
    p_value: float                  # 2-sided bootstrap p for DoD != 0
    n_stressed_days: int
    n_calm_days: int
    iterations: int

    @property
    def reject_at_005(self) -> bool:
        # CI excludes zero.
        return not (self.ci_lower <= 0.0 <= self.ci_upper)

    @property
    def supports_h2(self) -> bool:
        # Excludes zero AND Tier 3's advantage is larger in stress (DoD < 0).
        return self.reject_at_005 and self.diff_of_diffs < 0.0


def _gap(a_daily: np.ndarray, b_daily: np.ndarray) -> float:
    return float(np.nanmean(a_daily) - np.nanmean(b_daily))


def bootstrap_diff_of_diffs(
    a_daily: np.ndarray,
    b_daily: np.ndarray,
    stressed_mask: np.ndarray,
    calm_mask: np.ndarray,
    tier_a: int = 3,
    tier_b: int = 2,
    iterations: int = 10000,
    seed: int = 0,
) -> tuple[BootstrapResult, np.ndarray]:
    """Bootstrap the regime-conditional DoD in daily MAE.

    a_daily, b_daily : (num_days,) per-day MAE for Tier 3 and Tier 2, aligned
                       on the same trading days.
    stressed_mask    : boolean (num_days,), True on high-vol/transition days.
    calm_mask        : boolean (num_days,), True on low-vol days.

    Returns the result plus the raw resample distribution (for plotting).
    """
    a_daily = np.asarray(a_daily, dtype=np.float64)
    b_daily = np.asarray(b_daily, dtype=np.float64)
    a_s, b_s = a_daily[stressed_mask], b_daily[stressed_mask]
    a_c, b_c = a_daily[calm_mask], b_daily[calm_mask]

    gap_s = _gap(a_s, b_s)
    gap_c = _gap(a_c, b_c)
    observed = gap_s - gap_c

    rng = np.random.default_rng(seed)
    n_s, n_c = a_s.size, b_c.size
    draws = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        si = rng.integers(0, n_s, n_s)
        ci = rng.integers(0, n_c, n_c)
        g_s = np.nanmean(a_s[si]) - np.nanmean(b_s[si])
        g_c = np.nanmean(a_c[ci]) - np.nanmean(b_c[ci])
        draws[i] = g_s - g_c

    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Two-sided bootstrap p: how often the resampled DoD is on the other side
    # of zero from the observed effect (centred at the observed estimate).
    centred = draws - observed
    p = 2.0 * min(
        np.mean(centred >= -observed),   # mass at/above 0 under H0-shift
        np.mean(centred <= -observed),
    )
    p = float(min(1.0, p))

    result = BootstrapResult(
        tier_a=tier_a, tier_b=tier_b,
        diff_of_diffs=float(observed), gap_stressed=gap_s, gap_calm=gap_c,
        ci_lower=float(lo), ci_upper=float(hi), p_value=p,
        n_stressed_days=int(n_s), n_calm_days=int(n_c), iterations=iterations,
    )
    return result, draws
