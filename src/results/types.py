"""Typed result objects for experiment metrics.

Every metric JSON written by the training pipeline is loaded into one
of these frozen dataclasses. Downstream code (statistical tests, plotting)
works with these types, never with raw dicts or JSON strings.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JobMetrics:
    """One training job's complete metrics, as written by train_unit.py."""
    tier: int
    seed: int
    checkpoint_idx: int
    num_train_days: int
    num_val_days: int
    num_tickers: int
    epochs_run: int
    best_val_mae: float
    mae: float
    rmse: float
    r_squared: float
    mape_pct: float
    max_abs_error: float


@dataclass(frozen=True)
class TierResults:
    """All metrics for one tier, across all seeds and checkpoints."""
    tier: int
    jobs: list[JobMetrics]

    @property
    def mae_values(self) -> list[float]:
        """All MAE values, one per job (seed x checkpoint)."""
        return [j.mae for j in self.jobs]

    @property
    def mean_mae(self) -> float:
        vals = self.mae_values
        return sum(vals) / len(vals) if vals else float("nan")

    @property
    def seeds(self) -> list[int]:
        return sorted(set(j.seed for j in self.jobs))
