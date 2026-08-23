"""Bootstrap confidence intervals on per-tier MAE, the test H1 actually names.

WHY THIS EXISTS
---------------
Thesis A, Section 1.2.2, defines H1 in two parts. "Matches or exceeds" is
defined as a Tier 3 MAE no worse than Tier 1 MAE *within bootstrap confidence
intervals*; a strict-improvement claim additionally requires Diebold-Mariano at
p < 0.05. Only the Diebold-Mariano statistic was ever computed, so the weaker
of the two claims was never assessed with the procedure the hypothesis names.

Nothing is retrained. The daily loss series is already in the artefacts.

THE RESAMPLING UNIT IS THE DAY, NOT THE STOCK-DAY
-------------------------------------------------
Errors on the same trading day are strongly dependent across the 326 equities,
because volatility is largely a market-wide level. Resampling stock-days would
treat 243,848 correlated observations as independent and produce an interval
several times too narrow. Days are resampled instead, with all 326 equities on
a drawn day moving together, which is the same unit the H2 bootstrap uses and
the same dependence the Diebold-Mariano HAC estimator corrects for.

Usage:
    python -m tools.h1_bootstrap_ci --config configs/production.yaml
"""
from __future__ import annotations

import argparse
import json
import numpy as np

from src.config import load_analysis_config
from src.data.predictions_loader import LocalPredictionsRepository
from src.metrics.forecast_metrics import daily_mae
from src.results.aggregate import align_on_common_dates, tier_daily

TIER_LABELS = {1: "Tier 1, static GCN", 2: "Tier 2, rolling TGN",
               3: "Tier 3, latent graph TGN", 4: "Tier 4, multivariate Transformer",
               5: "Tier 2B, complete-graph TGN"}


def bootstrap_mean(series: np.ndarray, iterations: int, rng: np.random.Generator
                   ) -> tuple[float, float, float]:
    """Percentile interval for the mean of a daily series, resampling days."""
    finite = series[np.isfinite(series)]
    n = finite.size
    draws = np.empty(iterations)
    for i in range(iterations):
        draws[i] = finite[rng.integers(0, n, n)].mean()
    return float(finite.mean()), float(np.percentile(draws, 2.5)), \
        float(np.percentile(draws, 97.5))


def paired_difference(a: np.ndarray, b: np.ndarray, iterations: int,
                      rng: np.random.Generator) -> tuple[float, float, float]:
    """Interval for mean(a) - mean(b), resampling the SAME days for both.

    Pairing matters. The two tiers are scored on identical days, so a day that
    is hard for one is hard for the other, and resampling them independently
    would discard that and widen the interval for no reason.
    """
    ok = np.isfinite(a) & np.isfinite(b)
    x, y = a[ok], b[ok]
    n = x.size
    draws = np.empty(iterations)
    for i in range(iterations):
        idx = rng.integers(0, n, n)
        draws[i] = x[idx].mean() - y[idx].mean()
    return float(x.mean() - y.mean()), float(np.percentile(draws, 2.5)), \
        float(np.percentile(draws, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = load_analysis_config(args.config)
    repo = LocalPredictionsRepository(config.data_dir, config.job_type,
                                      config.tier_dirs)
    per_tier = {t: s for t in config.tiers
                if (s := repo.load_tier(t, config.seeds_per_tier.get(t, [])))}
    _, aligned = align_on_common_dates({t: tier_daily(t, s)
                                        for t, s in per_tier.items()})

    rng = np.random.default_rng(config.bootstrap_seed)
    print(f"{args.iterations} day-level resamples, "
          f"{np.isfinite(aligned[sorted(aligned)[0]]).sum()} evaluated days\n")

    result: dict[str, object] = {"iterations": args.iterations, "tiers": {}}
    print(f"{'tier':<34} {'MAE':>9} {'95% CI':>24}")
    for tier in sorted(aligned):
        mean, lo, hi = bootstrap_mean(aligned[tier], args.iterations, rng)
        result["tiers"][TIER_LABELS.get(tier, f"tier{tier}")] = {
            "mae": mean, "ci_lower": lo, "ci_upper": hi}
        print(f"{TIER_LABELS.get(tier, tier):<34} {mean:>9.5f} "
              f"[{lo:.5f}, {hi:.5f}]")

    if 3 in aligned and 1 in aligned:
        diff, lo, hi = paired_difference(aligned[3], aligned[1],
                                         args.iterations, rng)
        overlaps = lo <= 0 <= hi
        result["h1_paired_difference"] = {
            "tier_3_minus_tier_1": diff, "ci_lower": lo, "ci_upper": hi,
            "interval_includes_zero": overlaps}
        print(f"\nH1, Tier 3 minus Tier 1, paired by day: {diff:+.6f} "
              f"[{lo:+.6f}, {hi:+.6f}]")
        print("The interval " + ("includes" if overlaps else "excludes") +
              " zero, so Tier 3 is " +
              ("indistinguishable from" if overlaps else
               ("better than" if diff < 0 else "worse than")) +
              " Tier 1 under the interval criterion.")
        print("Thesis A's 'matches or exceeds' is therefore " +
              ("satisfied." if overlaps or diff < 0 else "NOT satisfied."))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
