"""Load walk-forward predictions from the locally downloaded results.

Reads the ``thesis_data`` tree produced by the download step:

    thesis_data/tier{T}/seed{S}/checkpoint{C}/walkforward/predictions.npz

Each ``predictions.npz`` holds four arrays for one 60-day checkpoint window:
    predictions (days, stocks), targets (days, stocks),
    tickers (stocks,), dates (days,)  as 'YYYY-MM-DD' strings.

Responsibility (single): turn that tree into concatenated per-(tier, seed)
day series. It knows the folder layout and the array names, nothing about
metrics, regimes, or statistics.

Only ``walkforward`` jobs are read; the hyperparameter-sweep jobs were model
selection and are not part of the reported test-set results. Checkpoints are
stitched in date order to form the continuous 2022-2024 test series.

GoF: this is a Repository. The pipeline depends on the SeriesRepository
interface, so a future S3/Azure-backed loader can replace the local one
without touching anything downstream.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeedSeries:
    """One tier + seed, all checkpoints stitched into a continuous series."""
    tier: int
    seed: int
    dates: np.ndarray        # (T,) datetime64[D], sorted, unique
    predictions: np.ndarray  # (T, N)
    targets: np.ndarray      # (T, N)
    tickers: np.ndarray      # (N,)


class SeriesRepository(ABC):
    @abstractmethod
    def load_tier(self, tier: int, seeds: list[int]) -> list[SeedSeries]:
        ...


class LocalPredictionsRepository(SeriesRepository):
    """Loads SeedSeries from a local thesis_data directory."""

    def __init__(self, root: str, job_type: str = "walkforward",
                 tier_dirs: dict[int, str] | None = None) -> None:
        self._root = Path(root)
        self._job_type = job_type
        self._tier_dirs = dict(tier_dirs or {})

    def tier_dir(self, tier: int) -> Path:
        """Folder under the root holding one tier's results tree.

        Defaults to `tier{n}`, which is what every tier except Tier 5 uses.
        Tier 5's container is named `thesis-tier2b` by the running job, so its
        path is supplied by config rather than derived here. Deriving it would
        put a second source of truth for a container name in this file, and
        the download script's header documents what happened last time two
        such sources drifted.
        """
        return self._root / self._tier_dirs.get(tier, f"tier{tier}")

    def _iter_checkpoint_files(self, tier: int, seed: int) -> list[Path]:
        base = self.tier_dir(tier) / f"seed{seed}"
        if not base.exists():
            return []
        # <tier dir>/seed{s}/checkpoint{c}/walkforward/predictions.npz
        return sorted(base.glob(f"checkpoint*/{self._job_type}/predictions.npz"))

    def load_tier(self, tier: int, seeds: list[int]) -> list[SeedSeries]:
        out: list[SeedSeries] = []
        for seed in seeds:
            files = self._iter_checkpoint_files(tier, seed)
            if not files:
                logger.warning("tier %d seed %d: no %s predictions found",
                               tier, seed, self._job_type)
                continue

            chunks = []
            for f in files:
                with np.load(f, allow_pickle=True) as z:
                    dates = np.array(z["dates"], dtype="datetime64[D]")
                    chunks.append((dates, z["predictions"], z["targets"],
                                   z["tickers"]))

            tickers = chunks[0][3]
            # Stitch by date, dropping any duplicate days from overlapping
            # windows (keep first occurrence), then sort.
            all_dates = np.concatenate([c[0] for c in chunks])
            all_pred = np.concatenate([c[1] for c in chunks], axis=0)
            all_targ = np.concatenate([c[2] for c in chunks], axis=0)

            order = np.argsort(all_dates, kind="stable")
            all_dates, all_pred, all_targ = (
                all_dates[order], all_pred[order], all_targ[order])
            _, first_idx = np.unique(all_dates, return_index=True)
            first_idx = np.sort(first_idx)

            out.append(SeedSeries(
                tier=tier, seed=seed,
                dates=all_dates[first_idx],
                predictions=all_pred[first_idx],
                targets=all_targ[first_idx],
                tickers=tickers,
            ))
            logger.info("tier %d seed %d: %d checkpoints -> %d test days",
                        tier, seed, len(files), out[-1].dates.size)
        return out
