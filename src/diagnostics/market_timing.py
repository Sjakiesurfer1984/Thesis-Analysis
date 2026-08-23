"""Table 10: is the models' day-level signal reproducible by a naive rule?

Section 6.6 of the thesis.

Why this exists
---------------
The level correction in Table 9 flips every tier from losing to the trailing
mean to beating it. That result is weak on its own, because the corrected
forecast is algebraically close to the trailing mean itself:

    corrected_i(t) = pred_i(t) * L_i(t) / Lbar(t)

and when pred_i(t) is nearly constant across equities, say m(t), this collapses
to L_i(t) * m(t) / Lbar(t). All cross-sectional information then comes from
L_i(t), the trailing mean, and the model contributes exactly one number per day:
a market-level timing multiplier.

This diagnostic asks whether that multiplier carries non-trivial information, by
replacing it with a naive alternative, the ratio of short-window to long-window
market-wide volatility, and re-scoring. If the naive multiplier does as well,
the models added nothing. If it does worse, the learnt signal is real.

Everything is scored against the same unmultiplied trailing-mean benchmark, so
the rows are directly comparable.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from src.diagnostics.base import (
    Diagnostic, DiagnosticContext, DiagnosticResult, mae, trailing_level,
)


class MarketTimingDiagnostic(Diagnostic):
    """Compare model-supplied daily multipliers against a naive momentum rule."""

    def __init__(self, short_window: int = 20) -> None:
        self._short_window = short_window

    @property
    def key(self) -> str:
        return "market_timing"

    def run(self, ctx: DiagnosticContext) -> Optional[DiagnosticResult]:
        if not ctx.predictions:
            return None

        h = ctx.forward_horizon_days
        long_level = trailing_level(ctx.targets, h, ctx.level_window)
        short_level = trailing_level(ctx.targets, h, self._short_window)

        benchmark_mae = mae(long_level, ctx.targets)

        # Market-wide daily levels: the cross-sectional mean on each day.
        # The first `horizon` rows have no trailing window yet and are all NaN,
        # so the row mean is legitimately undefined there. Suppress the warning
        # rather than the NaN: downstream MAE masks non-finite entries anyway.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            long_market = np.nanmean(long_level, axis=1, keepdims=True)
            short_market = np.nanmean(short_level, axis=1, keepdims=True)

        rows = [{
            "multiplier": f"None ({ctx.level_window}-day trailing mean)",
            "mae": round(benchmark_mae, 5),
            "vs_benchmark_pct": 0.0,
        }]

        with np.errstate(invalid="ignore", divide="ignore"):
            naive_mult = short_market / long_market
        rows.append(self._score(
            f"Naive, {self._short_window}-day over {ctx.level_window}-day market volatility",
            long_level * naive_mult, ctx.targets, benchmark_mae))

        summary = {"benchmark_mae": benchmark_mae,
                   "short_window": self._short_window,
                   "long_window": ctx.level_window}

        for tier in sorted(ctx.predictions):
            # The model's own daily multiplier: its cross-sectional mean
            # forecast divided by the market-wide trailing level. This is
            # exactly the m(t) / Lbar(t) term in the algebra above, isolated.
            pred_market = np.nanmean(ctx.predictions[tier], axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                model_mult = pred_market / long_market
            row = self._score(ctx.tier_labels.get(tier, f"Tier {tier}"),
                              long_level * model_mult, ctx.targets, benchmark_mae)
            rows.append(row)
            summary[f"tier{tier}_vs_benchmark_pct"] = row["vs_benchmark_pct"]

        return DiagnosticResult(key=self.key, table=pd.DataFrame(rows),
                                summary=summary)

    @staticmethod
    def _score(label: str, forecast: np.ndarray, targets: np.ndarray,
               benchmark_mae: float) -> dict:
        m = mae(forecast, targets)
        return {"multiplier": label, "mae": round(m, 5),
                "vs_benchmark_pct": round(
                    (benchmark_mae - m) / benchmark_mae * 100.0, 2)}
