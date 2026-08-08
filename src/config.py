"""Analysis pipeline configuration (read-only dataclass + YAML loader)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass(frozen=True)
class AnalysisConfig:
    # Where the downloaded results live (the thesis_data tree).
    data_dir: str
    job_type: str                          # 'walkforward' for reported results

    # Experiment dimensions actually run.
    tiers: list[int]
    seeds_per_tier: dict[int, list[int]]

    # VIX / regime settings.
    vix_source: str                        # 'fred' or 'csv'
    vix_csv_path: Optional[str]
    regime_rolling_window: int
    regime_transition_window: int

    # Target definition. Must match `forward_horizon_days` in the experiment
    # repo (`src/common/data/features.py`): the target is the realised
    # volatility over the next H trading days. Directional accuracy uses it to
    # pick the trailing reference, target_{t-H}, so a mismatch here silently
    # changes a primary metric.
    forward_horizon_days: int

    # Statistical test parameters.
    newey_west_lag: int
    bootstrap_iterations: int
    bootstrap_seed: int
    alpha: float

    output_dir: str = "output"


def load_analysis_config(path: str) -> AnalysisConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AnalysisConfig(
        data_dir=raw["data_dir"],
        job_type=raw.get("job_type", "walkforward"),
        tiers=[int(t) for t in raw["tiers"]],
        seeds_per_tier={int(k): list(v) for k, v in raw["seeds_per_tier"].items()},
        vix_source=raw.get("vix_source", "fred"),
        vix_csv_path=raw.get("vix_csv_path"),
        regime_rolling_window=int(raw.get("regime_rolling_window", 20)),
        regime_transition_window=int(raw.get("regime_transition_window", 20)),
        forward_horizon_days=int(raw.get("forward_horizon_days", 5)),
        newey_west_lag=int(raw.get("newey_west_lag", 9)),
        bootstrap_iterations=int(raw.get("bootstrap_iterations", 10000)),
        bootstrap_seed=int(raw.get("bootstrap_seed", 0)),
        alpha=float(raw.get("alpha", 0.05)),
        output_dir=raw.get("output_dir", "output"),
    )
