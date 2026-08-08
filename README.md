# Thesis analysis pipeline (H1, H2, H3)

Post-experiment statistical analysis for the four-tier GNN volatility
forecasting thesis. Reads the downloaded walk-forward predictions, computes
the thesis metrics, runs the three hypothesis tests with the correct
statistics, applies Holm-Bonferroni, and produces the results tables and
figures.

This is a rewrite of the earlier skeleton so it runs off the real
`predictions.npz` files (predictions, targets, dates, tickers) rather than
the scalar `metrics.json`. It computes MAE, Directional Accuracy and RMSPE,
runs Diebold-Mariano on the daily loss series (Newey-West HAC), and runs the
real regime-stratified bootstrap for H2.

## What it computes

Metrics (thesis 3.5): MAE and Directional Accuracy (primary), RMSPE
(supplementary), each reported as mean +/- std across seeds.

- **H1** Tier 3 vs Tier 1, Diebold-Mariano on daily MAE, HAC lag 9.
- **H3** Tier 3 vs Tier 4, Diebold-Mariano on daily MAE, HAC lag 9.
- **H2** Tier 3 vs Tier 2, bootstrap difference-of-differences of the
  regime-conditional MAE gap (stressed = high-vol + transition, calm =
  low-vol), 10,000 day-level resamples, 95% CI.
- Holm-Bonferroni correction across the three.

Regimes come from FRED VIXCLS (full history, live fetch by default): the
long-term median is taken over the whole series, then each test day is
labelled low / high / transition per thesis 3.6.2.

## Setup

Dependencies and packaging live in `pyproject.toml`. Install editable:

```bash
uv pip install -e .      # or: pip install -e .
```

## Run

Point `configs/production.yaml` at your downloaded data and set the seeds you
actually ran, then:

```bash
python -m src.main --config configs/production.yaml
```

`data_dir` must contain `tier1/ tier2/ tier3/ tier4/`, each with
`seed{S}/checkpoint{C}/walkforward/predictions.npz`. VIX is fetched live from
FRED by default (no API key). To use a downloaded CSV instead, set
`vix_source: csv` and `vix_csv_path:` in the config.

## Smoke test (no real data needed)

```bash
python unit_tests/make_synthetic.py
python -m src.main --config configs/test_synthetic.yaml
```

## Outputs (in `output/`)

- `table_headline_metrics.csv` - MAE, DA, RMSPE per tier, mean +/- std
- `table_regime_metrics.csv` - the same metrics per tier per regime
- `analysis_summary.json` - all test results, machine-readable
- `dm_h1_*.png`, `dm_h3_*.png` - Diebold-Mariano figures
- `bootstrap_h2.png` - H2 difference-of-differences distribution + CI
- `regime_mae_bars.png` - MAE by tier and regime (the H2 picture)
- `rolling_mae_over_time.png` - rolling MAE per tier, regimes shaded
- `mae_distributions.png` - per-seed MAE violin by tier
- `correction_summary.png` - Holm-Bonferroni table

## Design

SOLID with GoF patterns. `SeriesRepository` (Repository) abstracts data
loading; `VixSource` (Strategy + Factory) abstracts the VIX origin;
`ForecastMetric` (Strategy) makes metrics pluggable; the statistical tests
are pure functions over aligned daily series. `pipeline.run` composes them and
owns no numerics itself.

## Directional accuracy: the reference for "the current period"

Thesis Section 3.5.2 defines DA as calling whether realised volatility rises
or falls "relative to the current period". Because the target is forward
looking,

    target_t = sqrt( sum of squared log returns over days t+1 .. t+H ),  H = 5

the reference is `target_{t-H}`, which spans days t-H+1 .. t: the trailing
H-day realised volatility ending on the forecast date. It is observed at
forecast time and shares no day with `target_t`.

It is deliberately **not** `target_{t-1}`. That spans days t .. t+H-1, so it
is not observable at time t (H-1 of its days lie in the future, which breaks
the temporal-buffer discipline of Sections 3.7.2 and 3.7.3), and it overlaps
`target_t` in H-1 of H days, leaving a difference driven by a single day
swapping in and out. A metric built on that reference sits near 50% however
good the model is. `unit_tests/test_directional_accuracy.py` pins this down.

`forward_horizon_days` in the config must match `forward_horizon_days` in the
experiment repo's `features.py`. It is the only number the two repositories
have to agree on.

DA is order-dependent, so it implements `SequentialMetric` and is computed per
seed on that seed's contiguous date axis, never on a concatenation of
regime-filtered days. Regime stratification is applied as a mask on the
evaluated day t after the shift, then pooled by summing hits and comparisons.
MAE and RMSPE are pointwise and unaffected by any of this.
