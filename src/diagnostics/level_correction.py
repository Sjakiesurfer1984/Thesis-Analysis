"""Table 9: forecast accuracy before and after restoring the cross-sectional level.

Section 6.6 of the thesis.

Why this exists
---------------
Table 8 shows every model's cross-sectional dispersion collapsing towards zero:
Tier 3 issues almost the same forecast for all 326 equities. The cause is that
the six inputs are 60-day rolling per-equity z-scores, which standardise away
each equity's own level, while the target is an absolute level.

This diagnostic tests whether that collapse actually accounts for the accuracy
deficit, by handing the missing level back without retraining anything:

    corrected_i(t) = pred_i(t) * L_i(t) / Lbar(t)

where L_i(t) is equity i's trailing `window`-day realised volatility and Lbar(t)
is its cross-sectional mean on that day. Both are observable on the forecast
date, so the corrected forecast is still a valid ex-ante prediction.

The benchmark row is the trailing mean itself, which is the forecaster the
models must beat.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from src.diagnostics.base import (
    Diagnostic, DiagnosticContext, DiagnosticResult,
    dispersion_ratio, mae, trailing_level,
)


class LevelCorrectionDiagnostic(Diagnostic):
    """Rescale each forecast by the observed per-equity level and re-score."""

    @property
    def key(self) -> str:
        return "level_correction"

    def run(self, ctx: DiagnosticContext) -> Optional[DiagnosticResult]:
        if not ctx.predictions:
            return None

        level = trailing_level(ctx.targets, ctx.forward_horizon_days,
                               ctx.level_window)
        # Rows before the first full trailing window are all NaN by design.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            level_mean = np.nanmean(level, axis=1, keepdims=True)
        benchmark_mae = mae(level, ctx.targets)

        rows = [{
            "model": f"Trailing mean, {ctx.level_window} days (benchmark)",
            "mae_raw": round(benchmark_mae, 5),
            "vs_benchmark_raw_pct": 0.0,
            "mae_corrected": np.nan,
            "vs_benchmark_corrected_pct": np.nan,
            "dispersion_raw": round(dispersion_ratio(level, ctx.targets), 3),
            "dispersion_corrected": np.nan,
        }]

        summary = {"benchmark_mae": benchmark_mae,
                   "level_window_days": ctx.level_window}

        for tier in sorted(ctx.predictions):
            pred = ctx.predictions[tier]
            corrected = pred * level / level_mean
            raw_mae, cor_mae = mae(pred, ctx.targets), mae(corrected, ctx.targets)
            rows.append({
                "model": ctx.tier_labels.get(tier, f"Tier {tier}"),
                "mae_raw": round(raw_mae, 5),
                "vs_benchmark_raw_pct": round(
                    (benchmark_mae - raw_mae) / benchmark_mae * 100.0, 2),
                "mae_corrected": round(cor_mae, 5),
                "vs_benchmark_corrected_pct": round(
                    (benchmark_mae - cor_mae) / benchmark_mae * 100.0, 2),
                "dispersion_raw": round(dispersion_ratio(pred, ctx.targets), 3),
                "dispersion_corrected": round(
                    dispersion_ratio(corrected, ctx.targets), 3),
            })
            summary[f"tier{tier}"] = {
                "mae_raw": raw_mae, "mae_corrected": cor_mae,
                "improvement_pct": (raw_mae - cor_mae) / raw_mae * 100.0,
            }

        return DiagnosticResult(key=self.key, table=pd.DataFrame(rows),
                                summary=summary)
