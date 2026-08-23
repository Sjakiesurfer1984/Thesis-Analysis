"""Table 11: what structure did Tier 3's inferred graph actually contain?

Section 6.7 of the thesis.

Where the input comes from
--------------------------
Tier 3 wrote one row per (seed, checkpoint, trading day) into the
``daily_statistics`` table of the experiment's PostgreSQL instance, alongside
``attention_graph_meta``. Those rows are NOT in blob storage, so once the
database is torn down they exist only in an export. Produce the export with
``tools/export_graph_stats.py`` and point ``graph_stats_csv`` in the analysis
config at the result. This diagnostic reads that CSV and nothing else, which is
what keeps Table 11 reproducible after the infrastructure is gone.

What entropy means here
-----------------------
Each day, every equity spreads its attention over the cross-section, with the
weights summing to 1. Entropy summarises how spread out that distribution is.
It is at its maximum, ln(N), when attention is perfectly uniform, and 0 when it
piles entirely onto one neighbour. Raising e to the entropy gives the effective
number of neighbours, which is the interpretable form: an entropy of 5.729 on a
326-equity panel is an effective 308 neighbours, that is, an average wearing
attention weights.

The columns are per head (``entropy_head0`` .. ``entropy_head3``); this module
averages across heads first, then across rows.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.diagnostics.base import Diagnostic, DiagnosticContext, DiagnosticResult

logger = logging.getLogger(__name__)

CROSS_HEAD_PAIRS = ("cross_head_01", "cross_head_02", "cross_head_03",
                    "cross_head_12", "cross_head_13", "cross_head_23")


class LatentGraphDiagnostic(Diagnostic):
    """Summarise the inferred adjacency and relate it to forecast error."""

    def __init__(self, near_uniform_thresholds: tuple[float, ...] = (0.95, 0.99)) -> None:
        self._thresholds = near_uniform_thresholds

    @property
    def key(self) -> str:
        return "latent_graph"

    def run(self, ctx: DiagnosticContext) -> Optional[DiagnosticResult]:
        if not ctx.graph_stats_csv:
            logger.warning("latent graph: no graph_stats_csv configured, "
                           "Table 11 skipped. Export it with "
                           "tools/export_graph_stats.py before teardown.")
            return None
        path = Path(ctx.graph_stats_csv)
        if not path.exists():
            logger.warning("latent graph: %s not found, Table 11 skipped", path)
            return None

        df = pd.read_csv(path)
        if df.empty:
            logger.warning("latent graph: %s is empty, Table 11 skipped", path)
            return None

        max_entropy = float(np.log(ctx.n_stocks))
        uniform_weight = 1.0 / ctx.n_stocks

        entropy = self._head_mean(df, "entropy_head")
        density = self._head_mean(df, "density_head")
        max_weight = self._head_mean(df, "max_weight_head")
        self_attn = self._head_mean(df, "self_attn_head")
        agreement = self._mean_of(df, CROSS_HEAD_PAIRS)
        error = df["pred_mae"] if "pred_mae" in df.columns else None

        rows = [
            self._row("Mean attention entropy", entropy.mean(),
                      f"{entropy.mean() / max_entropy * 100:.1f}% of the ln({ctx.n_stocks}) "
                      f"= {max_entropy:.3f} maximum; effective "
                      f"{np.exp(entropy.mean()):.0f} of {ctx.n_stocks} neighbours",
                      entropy, error),
        ]
        for thr in self._thresholds:
            share = float((entropy > thr * max_entropy).mean() * 100.0)
            rows.append({
                "statistic": f"Days above {thr:.0%} of maximum entropy",
                "value": round(share, 1),
                "interpretation": (
                    f"entropy > {thr * max_entropy:.4f}, an effective "
                    f"{np.exp(thr * max_entropy):.0f} of {ctx.n_stocks} neighbours"),
                "correlation_with_same_day_mae": np.nan,
            })
        rows += [
            self._row("Mean largest edge weight", max_weight.mean(),
                      f"{max_weight.mean() / uniform_weight:.0f}x the "
                      f"{uniform_weight:.5f} a uniform split would give",
                      max_weight, error),
            self._row("Mean edge density", density.mean(),
                      "share of attention weights above the uniform threshold",
                      density, error),
            self._row("Mean self-attention mass", self_attn.mean(),
                      "attention an equity places on itself",
                      self_attn, error),
            self._row("Mean cross-head agreement", agreement.mean(),
                      "mean rank correlation over the six head pairs; "
                      "far below 1 means the heads learned different structures",
                      agreement, error),
        ]

        summary = {
            "records": int(len(df)),
            "max_entropy": max_entropy,
            "mean_entropy": float(entropy.mean()),
            "mean_entropy_pct_of_max": float(entropy.mean() / max_entropy * 100),
            "effective_neighbours": float(np.exp(entropy.mean())),
            **{f"pct_days_above_{int(t * 100)}pct_max_entropy":
               float((entropy > t * max_entropy).mean() * 100.0)
               for t in self._thresholds},
        }
        logger.info("latent graph: %d records, mean entropy %.3f (%.1f%% of max)",
                    len(df), entropy.mean(), summary["mean_entropy_pct_of_max"])

        return DiagnosticResult(key=self.key, table=pd.DataFrame(rows),
                                summary=summary)

    # --- helpers ------------------------------------------------------------

    @staticmethod
    def _head_mean(df: pd.DataFrame, prefix: str) -> pd.Series:
        cols = [c for c in df.columns if c.startswith(prefix)]
        if not cols:
            return pd.Series(np.full(len(df), np.nan))
        return df[cols].mean(axis=1)

    @staticmethod
    def _mean_of(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
        present = [c for c in cols if c in df.columns]
        if not present:
            return pd.Series(np.full(len(df), np.nan))
        return df[present].mean(axis=1)

    @staticmethod
    def _row(name: str, value: float, interpretation: str,
             series: pd.Series, error: Optional[pd.Series]) -> dict:
        corr = np.nan
        if error is not None:
            ok = series.notna() & error.notna()
            if ok.sum() > 2:
                corr = float(np.corrcoef(series[ok], error[ok])[0, 1])
        return {"statistic": name, "value": round(float(value), 5),
                "interpretation": interpretation,
                "correlation_with_same_day_mae":
                    round(corr, 3) if np.isfinite(corr) else np.nan}
