"""VIX ingest from FRED and regime labelling (thesis 3.6.2).

Fetches the full daily VIX closing series (FRED series VIXCLS, sourced from
CBOE), computes the long-term median over the WHOLE history, and labels each
trading day into one of three regimes:

    low         : 20-day rolling VIX <= long-term median
    high        : 20-day rolling VIX >  long-term median
    transition  : the 20 trading days immediately following any day where the
                  20-day rolling VIX crosses the long-term median (either way)

The long-term median is computed over the entire VIXCLS history on purpose,
so "long-term" is not defined by the short test window. Only the test dates
are then labelled against it.

GoF: RegimeSource is the abstraction (Strategy + Factory). FredVixSource
fetches live from FRED; CsvVixSource reads a downloaded CSV. The pipeline
depends on RegimeSource, so swapping the origin never touches callers.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Regime label constants.
LOW, HIGH, TRANSITION = "low", "high", "transition"

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"


class VixSource(ABC):
    @abstractmethod
    def load(self) -> pd.Series:
        """Return a date-indexed Series of daily VIX close, full history."""
        ...


class FredVixSource(VixSource):
    """Fetch the full VIXCLS history straight from FRED (no API key needed)."""

    def __init__(self, url: str = FRED_CSV_URL) -> None:
        self._url = url

    def load(self) -> pd.Series:
        # FRED serves a plain CSV: columns DATE, VIXCLS. Missing days are '.'.
        df = pd.read_csv(self._url)
        df.columns = [c.strip().lower() for c in df.columns]
        date_col = "date" if "date" in df.columns else df.columns[0]
        val_col = "vixcls" if "vixcls" in df.columns else df.columns[1]
        s = pd.Series(
            pd.to_numeric(df[val_col], errors="coerce").values,
            index=pd.to_datetime(df[date_col]).values,
            name="vix",
        ).dropna().sort_index()
        logger.info("FRED VIXCLS: %d daily observations, %s to %s",
                    s.size, s.index.min().date(), s.index.max().date())
        return s


class CsvVixSource(VixSource):
    """Read VIX close from a downloaded CSV (FRED or CBOE export)."""

    def __init__(self, path: str, date_col: str = "DATE",
                 value_col: str = "VIXCLS") -> None:
        self._path, self._date_col, self._value_col = path, date_col, value_col

    def load(self) -> pd.Series:
        df = pd.read_csv(self._path)
        s = pd.Series(
            pd.to_numeric(df[self._value_col], errors="coerce").values,
            index=pd.to_datetime(df[self._date_col]).values, name="vix",
        ).dropna().sort_index()
        return s


@dataclass(frozen=True)
class RegimeLabels:
    """Regime label per date, plus the median used, for reproducibility."""
    labels: pd.Series          # date-indexed, values in {low, high, transition}
    long_term_median: float

    def mask_for(self, dates: np.ndarray, regimes: tuple[str, ...]) -> np.ndarray:
        """Boolean mask over `dates` (datetime64[D]) for the given regimes."""
        idx = pd.to_datetime(dates)
        lab = self.labels.reindex(idx)
        return lab.isin(regimes).to_numpy()


class RegimeLabeller:
    """Turns a VIX series into per-day regime labels (thesis definition)."""

    def __init__(self, rolling_window: int = 20, transition_window: int = 20) -> None:
        self._roll = rolling_window
        self._trans = transition_window

    def label(self, vix: pd.Series) -> RegimeLabels:
        median = float(vix.median())
        rolling = vix.rolling(self._roll, min_periods=1).mean()

        above = rolling > median
        base = np.where(above, HIGH, LOW).astype(object)

        # A crossing is any day where `above` flips versus the day before.
        crossing = above.ne(above.shift(1)).fillna(False).to_numpy()
        cross_idx = np.flatnonzero(crossing)
        for c in cross_idx:
            end = min(c + self._trans, base.size)
            base[c:end] = TRANSITION

        labels = pd.Series(base, index=vix.index, name="regime")
        logger.info("regimes: median=%.2f, low=%d high=%d transition=%d",
                    median, int((labels == LOW).sum()),
                    int((labels == HIGH).sum()), int((labels == TRANSITION).sum()))
        return RegimeLabels(labels=labels, long_term_median=median)


def build_vix_source(kind: str, path: str | None = None) -> VixSource:
    """Factory: 'fred' for live fetch, 'csv' for a local file."""
    if kind == "fred":
        return FredVixSource()
    if kind == "csv":
        if not path:
            raise ValueError("csv VIX source needs a path")
        return CsvVixSource(path)
    raise ValueError(f"unknown VIX source kind: {kind}")
