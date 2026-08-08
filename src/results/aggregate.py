"""Aggregation from per-seed series to the quantities the tests consume.

Two products:
  1. Per-tier headline metrics: each seed's global MAE, DA, RMSPE, then the
     mean and standard deviation across seeds (the thesis reports mean +/- std
     over the 10 seeds).
  2. Per-tier daily MAE series: the per-day MAE averaged across seeds, aligned
     on a common set of trading days shared by every tier, so the paired
     Diebold-Mariano and bootstrap tests compare like with like.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.predictions_loader import SeedSeries
from src.metrics.forecast_metrics import (
    ForecastMetric, SequentialMetric, daily_mae,
)


@dataclass(frozen=True)
class TierHeadline:
    tier: int
    n_seeds: int
    means: dict[str, float]        # metric name -> mean over seeds
    stds: dict[str, float]         # metric name -> std over seeds


@dataclass(frozen=True)
class TierDaily:
    tier: int
    dates: np.ndarray              # (T,) datetime64[D]
    mae: np.ndarray                # (T,) per-day MAE, averaged over seeds


def headline_metrics(
    tier: int, seed_series: list[SeedSeries], metrics: list[ForecastMetric],
) -> TierHeadline:
    per_metric: dict[str, list[float]] = {m.name: [] for m in metrics}
    for s in seed_series:
        for m in metrics:
            # Order-dependent metrics get the seed's own date axis so they can
            # drop any pair straddling a gap; pointwise metrics never see it.
            value = (
                m.compute_sequential(s.predictions, s.targets, dates=s.dates)
                if isinstance(m, SequentialMetric)
                else m.compute(s.predictions, s.targets)
            )
            per_metric[m.name].append(value)
    means = {k: float(np.mean(v)) for k, v in per_metric.items()}
    stds = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            for k, v in per_metric.items()}
    return TierHeadline(tier=tier, n_seeds=len(seed_series), means=means, stds=stds)


def tier_daily(tier: int, seed_series: list[SeedSeries]) -> TierDaily:
    """Per-day MAE averaged across seeds, on the union of each seed's dates.

    For each seed we compute its per-day MAE series, then average across seeds
    day by day (a day present in only some seeds averages over those present).
    """
    per_seed = {}
    for s in seed_series:
        per_seed[s.seed] = (s.dates, daily_mae(s.predictions, s.targets))

    all_dates = np.unique(np.concatenate([d for d, _ in per_seed.values()]))
    stacked = np.full((len(per_seed), all_dates.size), np.nan)
    for i, (dates, mae) in enumerate(per_seed.values()):
        pos = np.searchsorted(all_dates, dates)
        stacked[i, pos] = mae
    mean_daily = np.nanmean(stacked, axis=0)
    return TierDaily(tier=tier, dates=all_dates, mae=mean_daily)


def align_on_common_dates(tiers: dict[int, TierDaily]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Intersect trading days across all tiers; return common dates + aligned MAE."""
    common = None
    for td in tiers.values():
        common = td.dates if common is None else np.intersect1d(common, td.dates)
    aligned = {}
    for t, td in tiers.items():
        pos = np.searchsorted(td.dates, common)
        aligned[t] = td.mae[pos]
    return common, aligned
