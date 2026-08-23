"""Single source of truth for output file names.

Every table and figure the analysis produces is numbered to match the thesis
document, so a reader can go from "Table 9" in Chapter 6 straight to
``table_09_level_correction.csv`` in the output directory without a lookup.

Rationale: the numbering previously lived only in the thesis. Any renumbering
in the document silently broke the correspondence, and two artefacts named
"correction" meant two different things. Centralising it here means the
pipeline, the plotting module and the diagnostics all read the same map, and a
renumber is a one-line change in one file.

Figures 1 to 5 are the architecture diagrams in Chapter 3 and Figure 6 is the
system architecture in Chapter 5; none are produced by this pipeline, so the
generated figures start at 7.
"""
from __future__ import annotations

from typing import Final

# --- Chapter 6 and 7 tables -------------------------------------------------
TABLE: Final[dict[str, str]] = {
    "forecast_accuracy":  "table_04_forecast_accuracy.csv",   # 6.1, Table 4
    "hypothesis_tests":   "table_05_hypothesis_tests.csv",    # 6.2, Table 5
    "regime_metrics":     "table_06_regime_metrics.csv",      # 6.3, Table 6
    "naive_benchmarks":   "table_07_naive_benchmarks.csv",    # 6.4, Table 7
    "dispersion":         "table_08_dispersion.csv",          # 6.5, Table 8
    "level_correction":   "table_09_level_correction.csv",    # 6.6, Table 9
    "market_timing":      "table_10_market_timing.csv",       # 6.6, Table 10
    "latent_graph":       "table_11_latent_graph.csv",        # 6.7, Table 11
}

# --- Chapter 6 figures ------------------------------------------------------
#
# Renumbered when the confirmatory family went from three hypotheses to four
# (Section 3.7, drafted 15 August 2026, before the run was dispatched). The
# family is H1, H2a, H2b, H3 and each gets a Diebold-Mariano figure, so the
# four sit together as Figures 8 to 11 in family order. The regime bootstrap
# moved to Figure 12 because it is now a secondary analysis reported after the
# confirmatory block, not the H2 test itself.
FIGURE: Final[dict[str, str]] = {
    "mae_distributions":  "figure_07_mae_distributions.png",  # 6.1, Figure 7
    "dm_h1":              "figure_08_dm_h1_tier3_vs_tier1.png",   # 6.2, Figure 8
    "dm_h2a":             "figure_09_dm_h2a_tier2_vs_tier2b.png", # 6.2, Figure 9
    "dm_h2b":             "figure_10_dm_h2b_tier2b_vs_tier3.png", # 6.2, Figure 10
    "dm_h3":              "figure_11_dm_h3_tier3_vs_tier4.png",   # 6.2, Figure 11
    "bootstrap_h2":       "figure_12_bootstrap_regime_dod.png",   # 6.3, Figure 12
    "regime_mae_bars":    "figure_13_regime_mae_bars.png",    # 6.3, Figure 13
    "rolling_mae":        "figure_14_rolling_mae_over_time.png",  # 6.3, Figure 14
}

# Rendered image of the Holm-Bonferroni table. It duplicates Table 5 exactly and
# is NOT a numbered thesis figure; it is kept only as a quick visual check.
# Named "holm" rather than "correction" so it is never confused with the LEVEL
# correction in Section 6.6.
SUPPLEMENTARY: Final[dict[str, str]] = {
    "holm_summary": "supplementary_holm_correction.png",
}

SUMMARY_JSON: Final[str] = "analysis_summary.json"
