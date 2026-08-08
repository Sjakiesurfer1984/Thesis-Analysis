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
from src.baselines.naive import build_benchmarks, direction_base_rates
from src.metrics.forecast_metrics import (
    MAE, DirectionalAccuracy, RMSPE, SequentialMetric, daily_mae,
    default_metrics,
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
    metrics = default_metrics(config.forward_horizon_days)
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

    # 7b. naive benchmarks: did the models beat a no-model forecaster? -------
    naive_df, base_rates = _naive_table(
        per_tier, aligned, common_dates, metrics,
        config.forward_horizon_days, config.newey_west_lag)
    naive_df.to_csv(out / "table_naive_benchmarks.csv", index=False)
    logger.info("naive benchmarks:\n%s", naive_df.to_string(index=False))
    logger.info("DA base rates: up %.2f%% / down %.2f%% -> majority class %.2f%% "
                "(n=%d)", base_rates["up_rate_pct"], base_rates["down_rate_pct"],
                base_rates["majority_class_pct"], base_rates["n"])

    # 8. regime-stratified table --------------------------------------------
    regime_df = _regime_table(per_tier, regimes, metrics)
    regime_df.to_csv(out / "table_regime_metrics.csv")
    plots.plot_regime_bars(regime_df, out)

    # rolling MAE over time (all tiers) + MAE distribution
    plots.plot_rolling_mae(dailies, regimes, out)
    plots.plot_mae_distributions(per_tier, out)

    # 9. machine-readable summary -------------------------------------------
    summary = _summary(headlines, results, corrected)
    summary["naive_benchmarks"] = naive_df.to_dict(orient="records")
    summary["direction_base_rates"] = base_rates
    with open(out / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("done. all outputs in %s/", config.output_dir)
    return summary


def _naive_table(per_tier, aligned, common_dates, metrics, horizon, hac_lag):
    """Benchmark the tiers against forecasters that contain no model.

    The realised-volatility targets are identical across tiers and seeds, since
    every model is evaluated on the same panel and the same days, so the target
    matrix is taken from the first available series. Each benchmark is scored
    with the same metric objects the tiers use, then compared to each tier's
    daily MAE with the same Diebold-Mariano test used for the pre-registered
    hypotheses.

    These comparisons are contextual rather than pre-registered: their p-values
    are reported raw and are deliberately NOT added to the Holm family, which
    covers H1, H2 and H3 only.
    """
    first = per_tier[sorted(per_tier)[0]][0]
    targets, dates = first.targets, first.dates
    pos = np.searchsorted(dates, common_dates)

    rows = []
    for bench in build_benchmarks(horizon):
        pred = bench.predict(targets, horizon)
        row = {"forecaster": bench.name, "kind": "naive"}
        for m in metrics:
            row[m.name] = (m.compute_sequential(pred, targets, dates=dates)
                           if isinstance(m, SequentialMetric)
                           else m.compute(pred, targets))
        daily = daily_mae(pred, targets)[pos]
        for tier in sorted(aligned):
            ok = np.isfinite(daily) & np.isfinite(aligned[tier])
            dm = diebold_mariano(aligned[tier][ok], daily[ok], tier, 0, hac_lag)
            row[f"vs_tier{tier}_dm"] = dm.dm_statistic
            row[f"vs_tier{tier}_p"] = dm.p_value
            row[f"vs_tier{tier}_mae_gain"] = -dm.mean_diff
        rows.append(row)

    for tier in sorted(aligned):
        rows.append({"forecaster": TIER_LABELS.get(tier, f"tier{tier}"),
                     "kind": "model", "mae": float(np.nanmean(aligned[tier]))})

    return pd.DataFrame(rows), direction_base_rates(targets, horizon)


def _regime_table(per_tier, regimes, metrics) -> pd.DataFrame:
    """MAE, DA, RMSPE per tier per regime (pooled across seeds by day).

    Two different pooling rules, because two different kinds of metric:

    Pointwise metrics (MAE, RMSPE) reduce over (day, stock) pairs and do not
    care about row order, so selecting the regime's days and concatenating
    across seeds is exact.

    Order-dependent metrics (DA) compare day t against day t-H. Selecting
    regime days first destroys that axis: the rows are no longer consecutive
    trading days, and at every seed boundary the "previous" row belongs to a
    different seed entirely. They are therefore computed per seed on the
    seed's full contiguous series, with the regime applied as a mask on the
    evaluated day t after the shift, and pooled by summing hits and
    comparisons rather than averaging percentages.
    """
    pointwise = [m for m in metrics if not isinstance(m, SequentialMetric)]
    sequential = [m for m in metrics if isinstance(m, SequentialMetric)]
    rows = []
    for tier, series in per_tier.items():
        for regime in (LOW, HIGH, TRANSITION):
            preds, targs = [], []
            counts: dict[str, list[int]] = {m.name: [0, 0] for m in sequential}
            for s in series:
                lab = regimes.labels.reindex(pd.to_datetime(s.dates)).to_numpy()
                sel = lab == regime
                if not sel.any():
                    continue
                preds.append(s.predictions[sel])
                targs.append(s.targets[sel])
                for m in sequential:
                    # Full series in, regime as a day mask: the reference day
                    # t-H is free to sit outside the regime, which is correct.
                    h, n = m.hit_counts(s.predictions, s.targets,
                                        dates=s.dates, day_mask=sel)
                    counts[m.name][0] += h
                    counts[m.name][1] += n
            if not preds:
                continue
            P = np.concatenate(preds, axis=0)
            T = np.concatenate(targs, axis=0)
            row = {"tier": TIER_LABELS.get(tier, f"tier{tier}"), "regime": regime,
                   "n_day_obs": P.shape[0]}
            for m in pointwise:
                row[m.name] = m.compute(P, T)
            for m in sequential:
                hits, total = counts[m.name]
                row[m.name] = float("nan") if total == 0 else hits / total * 100.0
                row[f"{m.name}_n"] = total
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
