"""Loads experiment results from object storage into typed Python objects.

Single responsibility: fetch JSON files, parse them, return TierResults.
Does not know how the storage backend works (that's MetricsReader's job)
and does not know what statistical tests will be run on the results
(that's the tests package's job).
"""
from __future__ import annotations

import json
import logging

from src.config import AnalysisConfig
from src.results.types import JobMetrics, TierResults
from src.storage.reader import MetricsReader

logger = logging.getLogger(__name__)


class ResultsLoader:
    """Loads all experiment metrics for all tiers from object storage.

    Composes a MetricsReader (injected, not created here) so the same
    loader works against MinIO, S3, or any future backend without changes.
    """

    def __init__(self, reader: MetricsReader, config: AnalysisConfig) -> None:
        self._reader = reader
        self._config = config

    def load_all(self) -> dict[int, TierResults]:
        """Load metrics for every tier specified in the config.

        Returns a dict keyed by tier number: {1: TierResults, 2: ..., ...}.
        Missing or unreadable files are logged and skipped, not fatal.
        """
        all_results: dict[int, TierResults] = {}

        for tier, bucket in sorted(self._config.buckets.items()):
            seeds = self._config.seeds_per_tier.get(tier, [])
            jobs: list[JobMetrics] = []

            for seed in seeds:
                for ckpt in range(self._config.num_checkpoints):
                    key = f"metrics/tier{tier}/seed{seed}/checkpoint{ckpt}.json"
                    try:
                        raw = self._reader.load(bucket, key)
                        data = json.loads(raw)
                        jobs.append(self._parse_job(data))
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "tier %d seed %d checkpoint %d: could not load (%s)",
                            tier, seed, ckpt, exc,
                        )

            if jobs:
                all_results[tier] = TierResults(tier=tier, jobs=jobs)
                logger.info(
                    "tier %d: loaded %d jobs (%d seeds x %d checkpoints)",
                    tier, len(jobs), len(seeds), self._config.num_checkpoints,
                )
            else:
                logger.warning("tier %d: no metrics found in bucket '%s'", tier, bucket)

        return all_results

    def _parse_job(self, data: dict) -> JobMetrics:
        """Convert a raw JSON dict into a typed JobMetrics object."""
        return JobMetrics(
            tier=int(data["tier"]),
            seed=int(data["seed"]),
            checkpoint_idx=int(data["checkpoint_idx"]),
            num_train_days=int(data["num_train_days"]),
            num_val_days=int(data["num_val_days"]),
            num_tickers=int(data["num_tickers"]),
            epochs_run=int(data["epochs_run"]),
            best_val_mae=float(data["best_val_mae"]),
            mae=float(data["mae"]),
            rmse=float(data["rmse"]),
            r_squared=float(data["r_squared"]),
            mape_pct=float(data["mape_pct"]),
            max_abs_error=float(data["max_abs_error"]),
        )
