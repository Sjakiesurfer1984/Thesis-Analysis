"""Plotting functions for the analysis pipeline.

All plots use matplotlib with a consistent style. Each function takes
typed result objects and a save path, produces one figure, saves it,
and returns the path. No function opens a display window.

Plots produced:
  - MAE distribution per tier (violin + strip plot)
  - Pairwise MAE difference distributions for H1, H2, H3
  - Bootstrap distribution with CI shading for H2
  - Summary results table as a figure
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display, file output only
import matplotlib.pyplot as plt
import numpy as np

from src.correction.holm_bonferroni import CorrectedResult
from src.results.types import TierResults
from src.tests.bootstrap import BootstrapResult
from src.tests.diebold_mariano import DMTestResult

logger = logging.getLogger(__name__)

# Consistent colour palette across all plots.
TIER_COLOURS = {
    1: "#4A90D9",   # blue
    2: "#D97B4A",   # orange
    3: "#8B5CF6",   # purple, the contribution
    4: "#2ECC71",   # green
}
TIER_LABELS = {
    1: "Tier 1: Static GCN",
    2: "Tier 2: Rolling TGN",
    3: "Tier 3: Latent TGN",
    4: "Tier 4: Transformer",
}


def plot_mae_distributions(
    results: dict[int, TierResults],
    output_dir: str,
) -> str:
    """Violin + strip plot of MAE distributions across all tiers.

    One violin per tier showing the distribution of MAE values across
    seeds and checkpoints. Individual job MAEs are overlaid as scatter
    points so the sample size is visible.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    tiers = sorted(results.keys())
    positions = list(range(len(tiers)))
    data = [results[t].mae_values for t in tiers]
    colours = [TIER_COLOURS.get(t, "#999") for t in tiers]

    parts = ax.violinplot(data, positions=positions, showmedians=True, showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colours[i])
        pc.set_alpha(0.4)
    parts["cmedians"].set_color("black")

    # Overlay individual points with jitter
    rng = np.random.default_rng(0)
    for i, (tier, vals) in enumerate(zip(tiers, data)):
        jitter = rng.uniform(-0.1, 0.1, size=len(vals))
        ax.scatter(
            [i + j for j in jitter], vals,
            color=colours[i], s=30, alpha=0.7, edgecolors="white", linewidth=0.5,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([TIER_LABELS.get(t, f"Tier {t}") for t in tiers], fontsize=9)
    ax.set_ylabel("MAE (validation)")
    ax.set_title("MAE distribution by tier (across seeds and checkpoints)")
    ax.grid(axis="y", alpha=0.3)

    path = str(Path(output_dir) / "mae_distributions.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    return path


def plot_dm_result(
    dm: DMTestResult,
    output_dir: str,
) -> str:
    """Visualise a Diebold-Mariano test result.

    Shows the mean MAE difference, the DM statistic, the critical region,
    and whether the null is rejected.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    # Standard normal distribution for reference
    x = np.linspace(-4, 4, 300)
    from scipy.stats import norm
    y = norm.pdf(x)
    ax.plot(x, y, color="#666", linewidth=1.5)
    ax.fill_between(x, y, where=(np.abs(x) > 1.96), color="#FF6B6B", alpha=0.3, label="reject region")

    # DM statistic as a vertical line
    colour = "#8B5CF6" if dm.reject_at_005 else "#999"
    ax.axvline(dm.dm_statistic, color=colour, linewidth=2.5, label=f"DM = {dm.dm_statistic:.3f}")

    ax.set_xlabel("DM statistic")
    ax.set_ylabel("density")
    ax.set_title(
        f"H{'1' if dm.tier_b == 1 else '3'}: Tier {dm.tier_a} vs Tier {dm.tier_b}   "
        f"(p = {dm.p_value:.4f}, {'REJECT' if dm.reject_at_005 else 'fail to reject'})"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    suffix = f"dm_tier{dm.tier_a}_vs_tier{dm.tier_b}"
    path = str(Path(output_dir) / f"{suffix}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    return path


def plot_bootstrap_distribution(
    boot: BootstrapResult,
    boot_samples: np.ndarray,
    output_dir: str,
) -> str:
    """Histogram of bootstrap difference-of-differences with CI shading."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(boot_samples, bins=80, color="#8B5CF6", alpha=0.5, density=True, edgecolor="white")

    # CI shading
    ax.axvspan(boot.ci_lower, boot.ci_upper, alpha=0.15, color="#4A90D9", label=f"95% CI [{boot.ci_lower:.4f}, {boot.ci_upper:.4f}]")
    ax.axvline(boot.diff_of_diffs, color="#D94A4A", linewidth=2, label=f"observed = {boot.diff_of_diffs:.4f}")
    ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.5, label="zero (no difference)")

    ax.set_xlabel("difference-of-differences (high_vol gap - low_vol gap)")
    ax.set_ylabel("density")
    ax.set_title(
        f"H2: Bootstrap diff-of-diffs, Tier {boot.tier_a} vs Tier {boot.tier_b}   "
        f"(p = {boot.p_value:.4f}, {'REJECT' if boot.reject_at_005 else 'fail to reject'})"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    path = str(Path(output_dir) / "bootstrap_h2.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    return path


def plot_correction_summary(
    corrected: list[CorrectedResult],
    dm_h1: DMTestResult | None,
    boot_h2: BootstrapResult | None,
    dm_h3: DMTestResult | None,
    output_dir: str,
) -> str:
    """Summary table as a figure, showing all three hypotheses with correction."""
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.axis("off")

    headers = ["Hypothesis", "Comparison", "Test", "Raw p-value", "Holm threshold", "Reject?", "Mean MAE diff"]
    rows = []
    for cr in corrected:
        if cr.label == "H1" and dm_h1:
            rows.append([cr.label, f"T3 vs T1", "DM", f"{cr.raw_p_value:.4f}", f"{cr.adjusted_threshold:.4f}",
                         "YES" if cr.reject else "no", f"{dm_h1.mean_diff:+.5f}"])
        elif cr.label == "H2" and boot_h2:
            rows.append([cr.label, f"T3 vs T2", "Bootstrap", f"{cr.raw_p_value:.4f}", f"{cr.adjusted_threshold:.4f}",
                         "YES" if cr.reject else "no", f"{boot_h2.diff_of_diffs:+.5f}"])
        elif cr.label == "H3" and dm_h3:
            rows.append([cr.label, f"T3 vs T4", "DM", f"{cr.raw_p_value:.4f}", f"{cr.adjusted_threshold:.4f}",
                         "YES" if cr.reject else "no", f"{dm_h3.mean_diff:+.5f}"])

    table = ax.table(
        cellText=rows, colLabels=headers, loc="center",
        cellLoc="center", colColours=["#E8EAF6"] * len(headers),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    # Colour reject cells
    for i, row in enumerate(rows):
        if row[5] == "YES":
            table[i + 1, 5].set_facecolor("#C8E6C9")
        else:
            table[i + 1, 5].set_facecolor("#FFCDD2")

    ax.set_title("Hypothesis test results with Holm-Bonferroni correction", fontsize=12, fontweight="bold", pad=20)

    path = str(Path(output_dir) / "correction_summary.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    return path
