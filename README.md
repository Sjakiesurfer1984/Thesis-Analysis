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

## One thing to confirm

Directional Accuracy needs a reference for "the current period". This code
uses the previous trading day's realised volatility (see
`metrics/forecast_metrics.py`, `DirectionalAccuracy`). If your thesis text
fixes a different baseline, change it there; nothing else moves.
