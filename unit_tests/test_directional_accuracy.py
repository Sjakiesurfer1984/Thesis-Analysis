"""Directional accuracy: reference choice, contiguity guard, pooling.

These tests encode WHY the reference is target_{t-H} rather than target_{t-1},
so the choice cannot be silently reverted later. Run with:

    python -m pytest unit_tests/test_directional_accuracy.py -q
"""
from __future__ import annotations

import numpy as np

from src.metrics.forecast_metrics import DirectionalAccuracy, MAE


H = 5
N_STOCKS = 3


def _forward_rv(returns: np.ndarray, horizon: int = H) -> np.ndarray:
    """Rebuild the experiment target: RV over days t+1 .. t+H.

    Mirrors `features.py`: shift(-1), square, rolling-sum over `horizon`,
    then shift back so row t holds the FORWARD window. Rows without a full
    forward window are NaN.
    """
    T, N = returns.shape
    out = np.full((T, N), np.nan)
    for t in range(T - horizon):
        window = returns[t + 1: t + 1 + horizon]
        out[t] = np.sqrt(np.sum(window ** 2, axis=0))
    return out


def _business_days(n: int, start: str = "2022-01-03") -> np.ndarray:
    return np.busday_offset(np.datetime64(start, "D"), np.arange(n),
                            roll="forward").astype("datetime64[D]")


def test_reference_is_the_trailing_window_ending_today():
    """target_{t-H} must equal the RV of days t-H+1 .. t, i.e. observed now."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, size=(60, N_STOCKS))
    target = _forward_rv(returns)

    t = 30
    reference = target[t - H]
    trailing = np.sqrt(np.sum(returns[t - H + 1: t + 1] ** 2, axis=0))
    np.testing.assert_allclose(reference, trailing, rtol=1e-12)

    # And it shares no day with the thing being predicted (days t+1 .. t+H).
    forward = np.sqrt(np.sum(returns[t + 1: t + 1 + H] ** 2, axis=0))
    np.testing.assert_allclose(target[t], forward, rtol=1e-12)


def test_perfect_forecast_scores_one_hundred():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, size=(80, N_STOCKS))
    target = _forward_rv(returns)
    ok = np.isfinite(target).all(axis=1)
    target, dates = target[ok], _business_days(int(ok.sum()))

    da = DirectionalAccuracy(horizon=H)
    assert da.compute_sequential(target, target, dates=dates) == 100.0


def test_inverted_forecast_scores_zero():
    """Predicting the mirror image of every move must score 0, not 50."""
    rng = np.random.default_rng(2)
    returns = rng.normal(0, 0.01, size=(80, N_STOCKS))
    target = _forward_rv(returns)
    ok = np.isfinite(target).all(axis=1)
    target, dates = target[ok], _business_days(int(ok.sum()))

    # pred_t = rv_now - (target_t - rv_now): same magnitude, opposite side.
    pred = np.full_like(target, np.nan)
    pred[H:] = 2.0 * target[:-H] - target[H:]

    da = DirectionalAccuracy(horizon=H)
    assert da.compute_sequential(pred, target, dates=dates) == 0.0


def test_gap_pairs_are_dropped():
    """A hole in the date axis must not be compared across."""
    rng = np.random.default_rng(3)
    target = np.abs(rng.normal(0.02, 0.005, size=(40, N_STOCKS)))
    dates = _business_days(40)
    # Punch a six-month hole in the middle of the axis.
    dates[20:] = dates[20:] + np.timedelta64(180, "D")

    da = DirectionalAccuracy(horizon=H)
    _, with_guard = da.hit_counts(target, target, dates=dates)
    _, no_guard = da.hit_counts(target, target, dates=None)
    # Exactly H pairs straddle the hole and must be removed.
    assert no_guard - with_guard == H * N_STOCKS


def test_day_mask_filters_evaluated_day_not_the_reference():
    """Masking selects which day t counts; day t-H may sit outside the mask."""
    rng = np.random.default_rng(4)
    target = np.abs(rng.normal(0.02, 0.005, size=(40, N_STOCKS)))
    dates = _business_days(40)
    mask = np.zeros(40, dtype=bool)
    mask[30:35] = True                      # five evaluated days

    da = DirectionalAccuracy(horizon=H)
    _, total = da.hit_counts(target, target, dates=dates, day_mask=mask)
    assert total == 5 * N_STOCKS


def test_counts_pool_exactly_across_unequal_groups():
    """Summing hits/total must not be the same as averaging percentages."""
    da = DirectionalAccuracy(horizon=1)
    # Group A: 1 comparison, a hit. Group B: 3 comparisons, all misses.
    a_t = np.array([[1.0], [2.0]])
    a_p = np.array([[np.nan], [2.0]])
    b_t = np.array([[1.0], [2.0], [3.0], [4.0]])
    b_p = np.array([[np.nan], [0.0], [0.0], [0.0]])

    ah, an = da.hit_counts(a_p, a_t)
    bh, bn = da.hit_counts(b_p, b_t)
    pooled = (ah + bh) / (an + bn) * 100.0
    naive_mean = (ah / an * 100.0 + bh / bn * 100.0) / 2.0
    assert pooled == 25.0
    assert naive_mean == 50.0            # the trap the count API avoids


def test_mae_is_unaffected_by_row_order():
    """Guards the claim that pointwise metrics may be concatenated freely."""
    rng = np.random.default_rng(5)
    pred = rng.normal(size=(50, N_STOCKS))
    targ = rng.normal(size=(50, N_STOCKS))
    order = rng.permutation(50)
    assert np.isclose(MAE().compute(pred, targ),
                      MAE().compute(pred[order], targ[order]))
