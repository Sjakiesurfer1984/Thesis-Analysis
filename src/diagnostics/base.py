"""Diagnostic abstraction shared by every post-hoc analysis.

The confirmatory tests (H1, H2, H3) were specified before the run. Everything in
this package was introduced afterwards, in response to what the primary results
showed, and is reported as exploratory under Section 4.6 of the thesis.

Design
------
Strategy: each diagnostic is a class implementing ``Diagnostic``. The pipeline
holds a list of them and calls each in turn, so adding a new post-hoc analysis
means writing one class and adding one line to the registry. The orchestrator
never changes. That is the Open/Closed principle applied to the thing most
likely to grow.

Composition over inheritance: a diagnostic receives everything it needs through
``DiagnosticContext`` rather than inheriting helpers from a fat base class. The
only thing subclasses inherit is the interface.

Interface Segregation: a diagnostic that needs nothing but predictions never
sees the database configuration, because it simply does not read that field.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiagnosticContext:
    """Everything a diagnostic may read. Immutable, so no diagnostic can
    corrupt the inputs of the one that runs after it."""

    # Per tier: the seed-averaged prediction and target matrices, (days, stocks).
    predictions: dict[int, np.ndarray]
    targets: np.ndarray
    dates: np.ndarray                 # (days,) datetime64[D]
    tier_labels: dict[int, str]
    forward_horizon_days: int
    level_window: int = 120
    n_stocks: int = 326
    graph_stats_csv: Optional[str] = None
    extras: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DiagnosticResult:
    """A table to write plus a machine-readable summary."""
    key: str                          # key into src.naming.TABLE
    table: pd.DataFrame
    summary: dict
    write_index: bool = False

    def write(self, out_dir: Path, filename: str) -> Path:
        path = out_dir / filename
        self.table.to_csv(path, index=self.write_index)
        logger.info("%s ->\n%s", filename, self.table.to_string(index=self.write_index))
        return path


class Diagnostic(ABC):
    """One post-hoc analysis. Single responsibility, no side effects beyond
    the DataFrame it returns."""

    @property
    @abstractmethod
    def key(self) -> str:
        """Key into src.naming.TABLE, which fixes the output filename."""

    @abstractmethod
    def run(self, ctx: DiagnosticContext) -> Optional[DiagnosticResult]:
        """Return the result, or None if its inputs are unavailable.

        Returning None rather than raising means a missing optional input (for
        instance the Tier 3 graph statistics export) degrades the run to a
        warning instead of losing every other table.
        """


# --- small shared numerics, deliberately not methods on the base class ------

def mae(pred: np.ndarray, targ: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(targ)
    return float(np.mean(np.abs(pred[m] - targ[m]))) if m.any() else float("nan")


def trailing_rv(targets: np.ndarray, horizon: int) -> np.ndarray:
    """Realised volatility observed as at day t, i.e. ``target[t - horizon]``.

    The target at day t spans t+1..t+horizon, so the target at t-horizon spans
    t-horizon+1..t: the trailing window ending on the forecast date. Observed at
    t, and sharing no day with the target being predicted.
    """
    out = np.full_like(targets, np.nan, dtype=np.float64)
    if targets.shape[0] > horizon:
        out[horizon:] = targets[:-horizon]
    return out


def trailing_level(targets: np.ndarray, horizon: int, window: int) -> np.ndarray:
    """Per-stock rolling mean of the trailing realised volatility.

    This is the quantity the level correction multiplies by. It uses only data
    observable on the forecast date, which is what keeps the corrected forecast
    a valid ex-ante prediction.
    """
    rv = trailing_rv(targets, horizon)
    out = np.full_like(rv, np.nan, dtype=np.float64)
    for t in range(rv.shape[0]):
        block = rv[max(0, t - window + 1):t + 1]
        if np.isfinite(block).any():
            out[t] = np.nanmean(block, axis=0)
    return out


def dispersion_ratio(pred: np.ndarray, targ: np.ndarray) -> float:
    """Cross-sectional spread of the per-stock mean forecast, over the truth's.

    Step 1: average each stock down its own column of days -> one number per
    stock. Step 2: the same for the targets. Step 3: standard deviation across
    stocks of each list. Step 4: divide. 1.0 reproduces the real variety of risk
    across companies; near 0 means the same forecast for every company.
    """
    m = np.isfinite(pred) & np.isfinite(targ)
    p = np.where(m, pred, np.nan)
    t = np.where(m, targ, np.nan)
    pm, tm = np.nanmean(p, axis=0), np.nanmean(t, axis=0)
    ok = np.isfinite(pm) & np.isfinite(tm)
    if ok.sum() < 3:
        return float("nan")
    tsd = float(np.std(tm[ok]))
    return float(np.std(pm[ok]) / tsd) if tsd else float("nan")
