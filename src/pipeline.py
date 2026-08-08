"""End-to-end thesis analysis orchestration.

Steps:
  1. Load walk-forward predictions per tier and seed from thesis_data.
  2. Compute headline metrics (MAE, DA, RMSPE) as mean +/- std over seeds.
  3. Build per-tier daily MAE series and align tiers on common trading days.
  4. Fetch VIX from FRED, label regimes, align to the common dates.
  5. H1 (T3 vs T1) and H3 (T3 vs T4): Diebold-Mariano on the daily series.
  6. H2 (T3 vs T2): bootstrap regime-conditional difference-of-differences.
  7. Holm-Bonferroni across H1, H2, H3.
  8. Regime-stratified metric table.
  9. Write tables (CSV + JSON) and figures.

The orchestrator wires the pieces together; every computation lives in a
single-responsibility module it calls. Adding a tier or a metric does not
touch this file's logic beyond configuration.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AnalysisConfig
from src.correction.holm_bonferroni import holm_bonferroni
from src.data.predictions_loader import LocalPredictionsRepository, SeedSeries
from src.data.vix_regime import (
    HIGH, LOW, TRANSITION, RegimeLabeller, build_vix_source,
)
from src.metrics.forecast_metrics import (
    DEFAULT_METRICS, MAE, DirectionalAccuracy, RMSPE, daily_mae,
)
from src.results.aggregate import (
    align_on_common_dates, headline_metrics, tier_daily,
)
from src.tests.bootstrap import bootstrap_diff_of_diffs
from src.tests.diebold_mariano import diebold_mariano
from src import plotting as plots

logger = logging.getLogger(__name__)

TIER_LABELS = {
    1: "Tier 1 static GCN", 2: "Tier 2 rolling TGN",
    3: "Tier 3 latent TGN", 4: "Tier 4 Transformer",
}


def run(config: AnalysisConfig) -> dict:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. load ----------------------------------------------------------------
    repo = LocalPredictionsRepository(config.data_dir, config.job_type)
    per_tier: dict[int, list[SeedSeries]] = {}
    for tier in config.tiers:
        series = repo.load_tier(tier, config.seeds_per_tier.get(tier, []))
        if series:
            per_tier[tier] = series
    if not per_tier:
        raise SystemExit(f"no predictions found under {config.data_dir}")

    # 2. headline metrics ----------------------------------------------------
    metrics = DEFAULT_METRICS
    headlines = {t: headline_metrics(t, s, metrics) for t, s in per_tier.items()}
    headline_df = pd.DataFrame({
        TIER_LABELS.get(t, f"tier{t}"): {
            "MAE": f"{h.means['mae']:.5f} ± {h.stds['mae']:.5f}",
            "DA %": f"{h.means['da_pct']:.2f} ± {h.stds['da_pct']:.2f}",
            "RMSPE %": f"{h.means['rmspe_pct']:.2f} ± {h.stds['rmspe_pct']:.2f}",
            "seeds": h.n_seeds,
        } for t, h in headlines.items()
    }).T
    headline_df.to_csv(out / "table_headline_metrics.csv")
    logger.info("headline metrics:\n%s", headline_df)

    # 3. daily series + alignment -------------------------------------------
    dailies = {t: tier_daily(t, s) for t, s in per_tier.items()}
    common_dates, aligned = align_on_common_dates(dailies)
    logger.info("common test days across all tiers: %d", common_dates.size)

    # 4. VIX regimes ---------------------------------------------------------
    vix = build_vix_source(config.vix_source, config.vix_csv_path).load()
    labeller = RegimeLabeller(config.regime_rolling_window,
                              config.regime_transition_window)
    regimes = labeller.label(vix)
    stressed_mask = regimes.mask_for(common_dates, (HIGH, TRANSITION))
    calm_mask = regimes.mask_for(common_dates, (LOW,))

    # 5. H1 and H3 (Diebold-Mariano) ----------------------------------------
    results: dict[str, object] = {}
    p_values: dict[str, float] = {}
    if 3 in aligned and 1 in aligned:
        dm_h1 = diebold_mariano(aligned[3], aligned[1], 3, 1, config.newey_west_lag)
        results["h1"] = dm_h1
        p_values["H1"] = dm_h1.p_value
        plots.plot_dm(dm_h1, "H1", out)
        logger.info("H1 T3vT1: DM=%.3f p=%.4f meandiff=%+.6f",
                    dm_h1.dm_statistic, dm_h1.p_value, dm_h1.mean_diff)
    if 3 in aligned and 4 in aligned:
        dm_h3 = diebold_mariano(aligned[3], aligned[4], 3, 4, config.newey_west_lag)
        results["h3"] = dm_h3
        p_values["H3"] = dm_h3.p_value
        plots.plot_dm(dm_h3, "H3", out)
        logger.info("H3 T3vT4: DM=%.3f p=%.4f meandiff=%+.6f",
                    dm_h3.dm_statistic, dm_h3.p_value, dm_h3.mean_diff)

    # 6. H2 (bootstrap DoD) --------------------------------------------------
    if 3 in aligned and 2 in aligned:
        boot, draws = bootstrap_diff_of_diffs(
            aligned[3], aligned[2], stressed_mask, calm_mask,
            tier_a=3, tier_b=2, iterations=config.bootstrap_iterations,
            seed=config.bootstrap_seed,
        )
        results["h2"] = boot
        p_values["H2"] = boot.p_value
        plots.plot_bootstrap(boot, draws, out)
        logger.info("H2 T3vT2 DoD=%+.6f CI=[%+.6f,%+.6f] supports=%s",
                    boot.diff_of_diffs, boot.ci_lower, boot.ci_upper,
                    boot.supports_h2)

    # 7. Holm-Bonferroni -----------------------------------------------------
    corrected = holm_bonferroni(p_values, alpha=config.alpha) if p_values else []
    plots.plot_correction(corrected, results, out)

    # 8. regime-stratified table --------------------------------------------
    regime_df = _regime_table(per_tier, regimes, metrics)
    regime_df.to_csv(out / "table_regime_metrics.csv")
    plots.plot_regime_bars(regime_df, out)

    # rolling MAE over time (all tiers) + MAE distribution
    plots.plot_rolling_mae(dailies, regimes, out)
    plots.plot_mae_distributions(per_tier, out)

    # 9. machine-readable summary -------------------------------------------
    summary = _summary(headlines, results, corrected)
    with open(out / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("done. all outputs in %s/", config.output_dir)
    return summary


def _regime_table(per_tier, regimes, metrics) -> pd.DataFrame:
    """MAE, DA, RMSPE per tier per regime (pooled across seeds by day)."""
    rows = []
    for tier, series in per_tier.items():
        # Pool every seed's day-stock matrix, tag each day with its regime.
        for regime in (LOW, HIGH, TRANSITION):
            preds, targs = [], []
            for s in series:
                lab = regimes.labels.reindex(pd.to_datetime(s.dates)).to_numpy()
                sel = lab == regime
                if sel.any():
                    preds.append(s.predictions[sel])
                    targs.append(s.targets[sel])
            if not preds:
                continue
            P = np.concatenate(preds, axis=0)
            T = np.concatenate(targs, axis=0)
            row = {"tier": TIER_LABELS.get(tier, f"tier{tier}"), "regime": regime,
                   "n_day_obs": P.shape[0]}
            for m in metrics:
                row[m.name] = m.compute(P, T)
            rows.append(row)
    return pd.DataFrame(rows)


def _summary(headlines, results, corrected) -> dict:
    def dm_d(r):
        return None if r is None else {
            "tier_a": r.tier_a, "tier_b": r.tier_b, "mean_diff": r.mean_diff,
            "dm_statistic": r.dm_statistic, "p_value": r.p_value,
            "n_observations": r.n_observations, "reject_005": r.reject_at_005}

    h2 = results.get("h2")
    return {
        "headline": {t: {"means": h.means, "stds": h.stds, "seeds": h.n_seeds}
                     for t, h in headlines.items()},
        "h1": dm_d(results.get("h1")),
        "h3": dm_d(results.get("h3")),
        "h2": None if h2 is None else {
            "diff_of_diffs": h2.diff_of_diffs, "gap_stressed": h2.gap_stressed,
            "gap_calm": h2.gap_calm, "ci": [h2.ci_lower, h2.ci_upper],
            "p_value": h2.p_value, "supports_h2": h2.supports_h2,
            "n_stressed_days": h2.n_stressed_days, "n_calm_days": h2.n_calm_days},
        "holm_bonferroni": [
            {"label": c.label, "raw_p": c.raw_p_value,
             "threshold": c.adjusted_threshold, "reject": c.reject}
            for c in corrected],
    }
