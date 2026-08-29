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

    # Post-hoc diagnostics (Section 4.6). Optional inputs; a missing one skips
    # its table with a warning rather than failing the run.
    level_window_days: int = 120           # lookback for the level correction
    n_stocks: int = 326                    # cross-section size, for ln(N)
    graph_stats_csv: Optional[str] = None  # tools/export_graph_stats.py output

    # Folder name under data_dir holding each tier's results tree.
    #
    # The download step writes one directory per storage container, and the
    # container names are not `tier{n}`: tier 5 is written to `thesis-tier2b`
    # because that is the name the running job uses. Hardcoding `tier{n}` in
    # the loader made the layout a second, silent source of truth, which is
    # exactly the drift the download script's own header warns about. The map
    # is therefore explicit in the config, and any tier absent from it falls
    # back to `tier{n}` so existing configs keep working unchanged.
    tier_dirs: dict[int, str] = field(default_factory=dict)

    # Which registered hypothesis family this execution was run under.
    # "july" is the three-hypothesis design, "august" the four.
    family: str = "august"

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
        level_window_days=int(raw.get("level_window_days", 120)),
        n_stocks=int(raw.get("n_stocks", 326)),
        graph_stats_csv=raw.get("graph_stats_csv"),
        tier_dirs={int(k): str(v) for k, v in (raw.get("tier_dirs") or {}).items()},
        family=str(raw.get("family", "august")),
        output_dir=raw.get("output_dir", "output"),
    )
