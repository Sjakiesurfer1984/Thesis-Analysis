"""End-to-end thesis analysis orchestration.

Steps:
  1. Load walk-forward predictions per tier and seed from thesis_data.
  2. Compute headline metrics (MAE, DA, RMSPE) as mean +/- std over seeds.
  3. Build per-tier daily MAE series and align tiers on common trading days.
  4. Fetch VIX from FRED, label regimes, align to the common dates.
  5. The confirmatory family of src/hypotheses.py (H1, H2a, H2b, H3):
     Diebold-Mariano on the aligned daily loss series, one test each.
  6. Secondary, not in the family: the regime-conditional bootstrap
     difference-of-differences for Tier 3 against Tier 2.
  7. Holm-Bonferroni across the four confirmatory p-values only.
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
from src.baselines.naive import (
    build_benchmarks, direction_base_rates, level_dispersion,
)
from src.metrics.forecast_metrics import (
    MAE, DirectionalAccuracy, RMSPE, SequentialMetric, daily_mae,
    default_metrics,
)
from src.results.aggregate import (
    align_on_common_dates, headline_metrics, tier_daily,
)
from src.tests.bootstrap import bootstrap_diff_of_diffs
from src.tests.diebold_mariano import diebold_mariano
from src.diagnostics import DiagnosticContext, build_diagnostics
from src.hypotheses import BY_LABEL, Comparison, family_for
from src.naming import SUMMARY_JSON, TABLE
from src import plotting as plots

logger = logging.getLogger(__name__)

# Tier 5 is the complete-graph control. It is numbered 5 because that is the
# key the experiment repo's buckets map uses, and it is labelled "Tier 2B"
# because that is the name the thesis and the storage container use. Both
# names refer to Tier 2's model with the correlation mask removed.
TIER_LABELS = {
    1: "Tier 1 static GCN", 2: "Tier 2 rolling TGN",
    3: "Tier 3 latent TGN", 4: "Tier 4 Transformer",
    5: "Tier 2B complete-graph TGN",
}


def run(config: AnalysisConfig) -> dict:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. load ----------------------------------------------------------------
    repo = LocalPredictionsRepository(config.data_dir, config.job_type,
                                      config.tier_dirs)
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
    headline_df.to_csv(out / TABLE["forecast_accuracy"])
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

    # 5. the confirmatory family (Diebold-Mariano, one test per comparison) --
    #
    # A comparison whose tiers are not both present is skipped with a warning
    # rather than silently dropped, because a family of three tested as if it
    # were the pre-registered four would understate the correction.
    family = family_for(config.family)
    logger.info("confirmatory family %r: %s", config.family,
                ", ".join(c.label for c in family))
    results: dict[str, object] = {}
    p_values: dict[str, float] = {}
    for comparison in family:
        # A bootstrap member is tested in step 6, where the resamples are
        # drawn. Testing it here would need the regime masks twice.
        if comparison.statistic != "dm":
            continue
        a, b = comparison.tier_a, comparison.tier_b
        if a not in aligned or b not in aligned:
            logger.warning(
                "%s (%s): tier %d or %d has no aligned series, test skipped. "
                "The Holm correction will run over %d hypotheses, not %d.",
                comparison.label, comparison.description, a, b,
                len(p_values), len(family))
            continue
        dm = diebold_mariano(aligned[a], aligned[b], a, b,
                             config.newey_west_lag,
                             horizon=config.forward_horizon_days)
        results[comparison.label.lower()] = dm
        p_values[comparison.label] = dm.p_value
        plots.plot_dm(dm, comparison.label, out)
        logger.info("%s %s: DM=%+.3f p=%.4f meandiff=%+.6f",
                    comparison.label, comparison.description,
                    dm.dm_statistic, dm.p_value, dm.mean_diff)

    # 6. secondary analysis, NOT in the family -------------------------------
    #
    # The regime-conditional difference-of-differences was the original H2
    # statistic. Section 3.7.3 demotes it: it asks whether an existing gap
    # widens under stress, which presupposes a gap, and the stressed subsample
    # is small enough that its interval is wide. It is reported without
    # multiplicity correction and carries no inferential claim, so its p-value
    # deliberately does not enter p_values.
    if 3 in aligned and 2 in aligned:
        boot, draws = bootstrap_diff_of_diffs(
            aligned[3], aligned[2], stressed_mask, calm_mask,
            tier_a=3, tier_b=2, iterations=config.bootstrap_iterations,
            seed=config.bootstrap_seed,
        )
        results["regime_dod"] = boot
        member = next((c for c in family if c.statistic == "regime_dod"), None)
        if member is not None:
            results[member.label.lower()] = boot
            p_values[member.label] = boot.p_value
            logger.info("%s %s: DoD=%+.6f p=%.4f (in the family)",
                        member.label, member.description,
                        boot.diff_of_diffs, boot.p_value)
        plots.plot_bootstrap(boot, draws, out)
        logger.info("secondary, regime DoD T3vT2=%+.6f CI=[%+.6f,%+.6f] "
                    "(not in the Holm family)",
                    boot.diff_of_diffs, boot.ci_lower, boot.ci_upper)

    # 7. Holm-Bonferroni over the confirmatory family only -------------------
    corrected = holm_bonferroni(p_values, alpha=config.alpha) if p_values else []
    plots.plot_correction(corrected, results, out)
    _hypothesis_table(corrected, results).to_csv(
        out / TABLE["hypothesis_tests"], index=False)

    # 7b. naive benchmarks: did the models beat a no-model forecaster? -------
    naive_df, base_rates = _naive_table(
        per_tier, aligned, common_dates, metrics,
        config.forward_horizon_days, config.newey_west_lag)
    naive_df.drop(columns=[c for c in DISPERSION_COLS if c in naive_df.columns])\
        .to_csv(out / TABLE["naive_benchmarks"], index=False)
    logger.info("naive benchmarks:\n%s", naive_df.to_string(index=False))
    logger.info("DA base rates: up %.2f%% / down %.2f%% -> majority class %.2f%% "
                "(n=%d)", base_rates["up_rate_pct"], base_rates["down_rate_pct"],
                base_rates["majority_class_pct"], base_rates["n"])

    # 7c. dispersion is its own table, not a column block on the naive table --
    _dispersion_table(naive_df).to_csv(out / TABLE["dispersion"], index=False)

    # 8. regime-stratified table --------------------------------------------
    regime_df = _regime_table(per_tier, regimes, metrics)
    regime_df.to_csv(out / TABLE["regime_metrics"])
    plots.plot_regime_bars(regime_df, out)

    # rolling MAE over time (all tiers) + MAE distribution
    plots.plot_rolling_mae(dailies, regimes, out)
    plots.plot_mae_distributions(per_tier, out)

    # 8b. post-hoc diagnostics (Section 4.6): Tables 9, 10 and 11 -----------
    ctx = DiagnosticContext(
        predictions=_tier_matrices(per_tier),
        targets=_reference_targets(per_tier),
        dates=_reference_dates(per_tier),
        tier_labels=TIER_LABELS,
        forward_horizon_days=config.forward_horizon_days,
        level_window=config.level_window_days,
        n_stocks=config.n_stocks,
        graph_stats_csv=config.graph_stats_csv,
    )
    diagnostics: dict[str, dict] = {}
    for diagnostic in build_diagnostics():
        result = diagnostic.run(ctx)
        if result is None:
            logger.warning("diagnostic %s produced no table", diagnostic.key)
            continue
        result.write(out, TABLE[result.key])
        diagnostics[result.key] = result.summary

    # 9. machine-readable summary -------------------------------------------
    summary = _summary(headlines, results, corrected, family)
    summary["diagnostics"] = diagnostics
    summary["naive_benchmarks"] = naive_df.to_dict(orient="records")
    summary["direction_base_rates"] = base_rates
    with open(out / SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("done. all outputs in %s/", config.output_dir)
    return summary


# --- helpers used by run() --------------------------------------------------

DISPERSION_COLS = ("pred_level_sd", "target_level_sd", "dispersion_ratio",
                   "level_correlation")


def _tier_matrices(per_tier: dict[int, list[SeedSeries]]) -> dict[int, np.ndarray]:
    """Seed-averaged prediction matrix per tier, (days, stocks).

    The diagnostics compare forecasters, not seeds, so each tier is reduced to
    the mean forecast over its seeds on the days every seed shares. Averaging
    before scoring is deliberate: it matches how Tables 9 to 11 are reported.
    """
    out: dict[int, np.ndarray] = {}
    for tier, series in per_tier.items():
        if not series:
            continue
        common = series[0].dates
        for s in series[1:]:
            common = np.intersect1d(common, s.dates)
        if common.size == 0:
            logger.warning("tier %d: seeds share no common dates", tier)
            continue
        stack = [s.predictions[np.searchsorted(s.dates, common)] for s in series]
        out[tier] = np.mean(np.stack(stack, axis=0), axis=0)
    return out


def _reference_series(per_tier: dict[int, list[SeedSeries]]) -> SeedSeries:
    """Any seed of the lowest-numbered tier. Targets are identical across
    tiers and seeds by construction, so one is as good as another."""
    tier = sorted(per_tier)[0]
    return per_tier[tier][0]


def _reference_targets(per_tier: dict[int, list[SeedSeries]]) -> np.ndarray:
    ref = _reference_series(per_tier)
    tiers = {t: s for t, s in per_tier.items() if s}
    common = ref.dates
    for series in tiers.values():
        for s in series:
            common = np.intersect1d(common, s.dates)
    return ref.targets[np.searchsorted(ref.dates, common)]


def _reference_dates(per_tier: dict[int, list[SeedSeries]]) -> np.ndarray:
    ref = _reference_series(per_tier)
    common = ref.dates
    for series in per_tier.values():
        for s in series:
            common = np.intersect1d(common, s.dates)
    return common


def _statistic_cells(comparison, result) -> dict[str, object]:
    """The statistic columns for one row, formatted for the test that made it.

    A Diebold-Mariano result and a bootstrap result share no field names, and
    reading `dm_statistic` off a bootstrap is an AttributeError rather than a
    wrong number, which is the better failure but still a failure.
    """
    if result is None:
        return {"statistic": "", "mean_daily_differential": "", "n_days": ""}
    if comparison is not None and comparison.statistic == "regime_dod":
        return {
            "statistic": f"DoD = {result.diff_of_diffs:+.6f}",
            "mean_daily_differential": f"{result.diff_of_diffs:+.6f}",
            "n_days": result.n_stressed_days + result.n_calm_days,
        }
    return {
        "statistic": f"DM = {result.dm_statistic:+.3f}",
        "mean_daily_differential": f"{result.mean_diff:+.6f}",
        "n_days": result.n_observations,
    }


def _hypothesis_table(corrected, results) -> pd.DataFrame:
    """Table 5: the pre-registered family with its Holm thresholds.

    Rows come out in Holm order, smallest p-value first, because that is the
    order in which the procedure is applied and the order in which the
    thresholds make sense to read.
    """
    rows = []
    for c in corrected:
        comparison = BY_LABEL.get(c.label)
        result = results.get(c.label.lower())
        rows.append({
            "hypothesis": c.label,
            "comparison": comparison.description if comparison else "",
            "isolates": comparison.isolates if comparison else "",
            **_statistic_cells(comparison, result),
            "raw_p": round(c.raw_p_value, 4),
            "holm_threshold": round(c.adjusted_threshold, 4),
            "outcome": "Null rejected" if c.reject else "Null retained",
        })
    return pd.DataFrame(rows)


def _dispersion_table(naive_df: pd.DataFrame) -> pd.DataFrame:
    """Table 8: cross-sectional dispersion of per-equity mean forecasts.

    Split out of the naive-benchmark table because it answers a different
    question. The benchmark table asks whether a forecaster is accurate on
    average; this one asks whether it distinguishes one company from another,
    and the two failures are independent.
    """
    cols = ["forecaster"] + [c for c in DISPERSION_COLS if c in naive_df.columns]
    table = naive_df[cols].copy()
    rename = {"pred_level_sd": "forecast_spread_across_equities",
              "target_level_sd": "realised_spread_across_equities",
              "dispersion_ratio": "dispersion_ratio",
              "level_correlation": "correlation_with_realised_level"}
    return table.rename(columns=rename)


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
            dm = diebold_mariano(aligned[tier][ok], daily[ok], tier, 0, hac_lag,
                                 horizon=horizon)
            row[f"vs_tier{tier}_dm"] = dm.dm_statistic
            row[f"vs_tier{tier}_p"] = dm.p_value
            row[f"vs_tier{tier}_mae_gain"] = -dm.mean_diff
        rows.append(row)

    # Level diagnostic: can each forecaster reproduce the cross-sectional
    # dispersion of risk, given the models see only z-scored inputs?
    for bench in build_benchmarks(horizon):
        d = level_dispersion(bench.predict(targets, horizon), targets, horizon)
        for r in rows:
            if r["forecaster"] == bench.name:
                r.update(d)

    # Seed-averaged, not seed 0.
    #
    # This previously read `series[0].predictions`, one seed. Every other table
    # in Chapter 6 is a mean over the ten seeds, and the thesis says so, so this
    # was the only reported figure in the chapter that was not. It also
    # overstated the dispersion: seed-to-seed noise adds cross-sectional spread
    # that averaging removes, which is why the two tiers with the widest seed
    # spread, Tier 2 and Tier 2B, moved most between the two computations.
    #
    # `_tier_matrices` and `_reference_targets` are the same pair the level
    # correction already uses, so the dispersion ratio in this table and the one
    # in the level-correction table are now the same quantity computed on the
    # same arrays, rather than two different estimands sharing a name.
    seed_mean = _tier_matrices(per_tier)
    ref_targets = _reference_targets(per_tier)
    for tier in sorted(aligned):
        if tier not in seed_mean:
            logger.warning("tier %d: no seed-averaged matrix, dispersion skipped", tier)
            continue
        d = level_dispersion(seed_mean[tier], ref_targets, horizon)
        rows.append({"forecaster": TIER_LABELS.get(tier, f"tier{tier}"),
                     "kind": "model", "mae": float(np.nanmean(aligned[tier])),
                     **d})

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


def _summary(headlines, results, corrected, family: tuple[Comparison, ...]) -> dict:
    def dm_d(r):
        return None if r is None else {
            "tier_a": r.tier_a, "tier_b": r.tier_b, "mean_diff": r.mean_diff,
            "dm_statistic": r.dm_statistic, "p_value": r.p_value,
            "n_observations": r.n_observations, "reject_005": r.reject_at_005}

    def entry(c: Comparison) -> dict | None:
        """One family member's summary block, from whichever test made it.

        A Diebold-Mariano result and a bootstrap result share no field names,
        so a single formatter would read `mean_diff` off an object that has
        `diff_of_diffs` and fail at the last line of the run, after every table
        and figure has already been written.
        """
        r = results.get(c.label.lower())
        if r is None:
            return None
        if c.statistic == "regime_dod":
            return {"tier_a": c.tier_a, "tier_b": c.tier_b,
                    "diff_of_diffs": r.diff_of_diffs,
                    "gap_stressed": r.gap_stressed, "gap_calm": r.gap_calm,
                    "ci": [r.ci_lower, r.ci_upper], "p_value": r.p_value,
                    "n_stressed_days": r.n_stressed_days,
                    "n_calm_days": r.n_calm_days}
        return dm_d(r)

    boot = results.get("regime_dod")
    return {
        "headline": {t: {"means": h.means, "stds": h.stds, "seeds": h.n_seeds}
                     for t, h in headlines.items()},
        "confirmatory": {
            c.label: entry(c)
            for c in family
        },
        # Secondary. Reported, not corrected, not a hypothesis (Section 3.7.3).
        "regime_dod_secondary": None if boot is None else {
            "comparison": "Tier 3 vs Tier 2, stressed minus calm",
            "diff_of_diffs": boot.diff_of_diffs, "gap_stressed": boot.gap_stressed,
            "gap_calm": boot.gap_calm, "ci": [boot.ci_lower, boot.ci_upper],
            "p_value": boot.p_value,
            "n_stressed_days": boot.n_stressed_days,
            "n_calm_days": boot.n_calm_days},
        "holm_bonferroni": [
            {"label": c.label, "raw_p": c.raw_p_value,
             "threshold": c.adjusted_threshold, "reject": c.reject}
            for c in corrected],
    }
