"""Figures for the thesis results chapter.

All functions take typed results and a save directory, render one figure to
PNG, and return the path. Agg backend only, no display windows. Colours are
consistent across every figure, with Tier 3 (the contribution) in purple.
"""
from __future__ import annotations

import logging
from pathlib import Path

from src.hypotheses import BY_LABEL
from src.naming import FIGURE, SUPPLEMENTARY

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data.vix_regime import HIGH, LOW, TRANSITION

logger = logging.getLogger(__name__)

TIER_COLOURS = {1: "#4A90D9", 2: "#D97B4A", 3: "#8B5CF6", 4: "#2ECC71"}
REGIME_COLOURS = {LOW: "#9BC4E2", HIGH: "#E4948B", TRANSITION: "#F2C14E"}


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved %s", path)
    return str(path)


def plot_dm(dm, label: str, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.linspace(-4, 4, 300)
    ax.plot(x, norm.pdf(x), color="#666", lw=1.5)
    ax.fill_between(x, norm.pdf(x), where=(np.abs(x) > 1.96),
                    color="#FF6B6B", alpha=0.3, label="reject region (|z|>1.96)")
    colour = "#8B5CF6" if dm.reject_at_005 else "#999"
    ax.axvline(dm.dm_statistic, color=colour, lw=2.5,
               label=f"DM = {dm.dm_statistic:.3f}")
    verdict = "REJECT H0" if dm.reject_at_005 else "fail to reject"
    ax.set_title(f"{label}: Tier {dm.tier_a} vs Tier {dm.tier_b}  "
                 f"(p={dm.p_value:.4f}, mean diff={dm.mean_diff:+.5f}, {verdict})")
    ax.set_xlabel("Diebold-Mariano statistic"); ax.set_ylabel("density")
    ax.legend(fontsize=8); ax.grid(alpha=0.2)
    return _save(fig, out / FIGURE[f"dm_{label.lower()}"])


def plot_bootstrap(boot, draws: np.ndarray, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(draws, bins=80, color="#8B5CF6", alpha=0.5, density=True,
            edgecolor="white")
    ax.axvspan(boot.ci_lower, boot.ci_upper, alpha=0.15, color="#4A90D9",
               label=f"95% CI [{boot.ci_lower:+.5f}, {boot.ci_upper:+.5f}]")
    ax.axvline(boot.diff_of_diffs, color="#D94A4A", lw=2,
               label=f"observed DoD = {boot.diff_of_diffs:+.5f}")
    ax.axvline(0, color="black", lw=1, ls="--", alpha=0.6, label="zero")
    verdict = "supports H2" if boot.supports_h2 else "does not support H2"
    ax.set_title(f"H2 bootstrap: Tier 3 vs Tier 2 diff-of-diffs "
                 f"(stressed gap minus calm gap, {verdict})")
    ax.set_xlabel("difference-of-differences in daily MAE"); ax.set_ylabel("density")
    ax.legend(fontsize=8); ax.grid(alpha=0.2)
    return _save(fig, out / FIGURE["bootstrap_h2"])


def plot_correction(corrected, results, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
    headers = ["Hypothesis", "Comparison", "Test", "Raw p", "Holm threshold", "Reject?"]
    # Descriptions come from the family declaration, not a second copy here.
    comp = {label: c.description for label, c in BY_LABEL.items()}
    rows = [[c.label, comp.get(c.label, ""), "Diebold-Mariano",
             f"{c.raw_p_value:.4f}", f"{c.adjusted_threshold:.4f}",
             "YES" if c.reject else "no"] for c in corrected]
    if not rows:
        rows = [["-", "-", "-", "-", "-", "-"]]
    table = ax.table(cellText=rows, colLabels=headers, loc="center",
                     cellLoc="center", colColours=["#E8EAF6"] * len(headers))
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.0, 1.8)
    for i, r in enumerate(rows):
        if r[5] == "YES":
            table[i + 1, 5].set_facecolor("#C8E6C9")
        elif r[5] == "no":
            table[i + 1, 5].set_facecolor("#FFCDD2")
    ax.set_title("Hypothesis tests with Holm-Bonferroni correction",
                 fontsize=12, fontweight="bold", pad=18)
    return _save(fig, out / SUPPLEMENTARY["holm_summary"])


def plot_regime_bars(regime_df: pd.DataFrame, out: Path) -> str:
    """Grouped bars: MAE per tier, grouped by regime (the H2 picture)."""
    if regime_df.empty:
        return ""
    order = [LOW, HIGH, TRANSITION]
    tiers = list(dict.fromkeys(regime_df["tier"]))
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / max(len(tiers), 1)
    x = np.arange(len(order))
    for i, tier in enumerate(tiers):
        vals = [regime_df[(regime_df.tier == tier) & (regime_df.regime == r)]["mae"].mean()
                for r in order]
        ax.bar(x + i * width, vals, width, label=tier)
    ax.set_xticks(x + width * (len(tiers) - 1) / 2)
    ax.set_xticklabels(["low vol", "high vol", "transition"])
    ax.set_ylabel("MAE"); ax.set_title("MAE by tier and market regime")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    return _save(fig, out / FIGURE["regime_mae_bars"])


def plot_rolling_mae(dailies, regimes, out: Path, window: int = 20) -> str:
    """Rolling MAE per tier across the test period, regimes shaded."""
    fig, ax = plt.subplots(figsize=(13, 5))
    for tier, td in sorted(dailies.items()):
        s = pd.Series(td.mae, index=pd.to_datetime(td.dates)).rolling(window, min_periods=1).mean()
        ax.plot(s.index, s.values, color=TIER_COLOURS.get(tier), lw=1.4,
                label=f"Tier {tier}")
    # Shade stressed days lightly.
    lab = regimes.labels
    for t, td in dailies.items():
        idx = pd.to_datetime(td.dates)
        break
    stressed = lab.reindex(idx).isin([HIGH, TRANSITION]).to_numpy()
    ax.fill_between(idx, 0, 1, where=stressed, transform=ax.get_xaxis_transform(),
                    color="#E4948B", alpha=0.12, label="high-vol / transition")
    ax.set_ylabel(f"{window}-day rolling MAE"); ax.set_xlabel("date")
    ax.set_title("Rolling MAE over the test period by tier")
    ax.legend(fontsize=8, ncol=5); ax.grid(alpha=0.2)
    return _save(fig, out / FIGURE["rolling_mae"])


def plot_mae_distributions(per_tier, out: Path) -> str:
    """Violin + jittered points of per-seed global MAE by tier."""
    from src.metrics.forecast_metrics import MAE
    mae = MAE()
    tiers = sorted(per_tier.keys())
    data = [[mae.compute(s.predictions, s.targets) for s in per_tier[t]] for t in tiers]
    fig, ax = plt.subplots(figsize=(10, 6))
    parts = ax.violinplot(data, positions=range(len(tiers)), showmedians=True,
                          showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(TIER_COLOURS.get(tiers[i], "#999")); pc.set_alpha(0.4)
    parts["cmedians"].set_color("black")
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals,
                   color=TIER_COLOURS.get(tiers[i], "#999"), s=30, alpha=0.7,
                   edgecolors="white", zorder=3)
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([f"Tier {t}" for t in tiers])
    ax.set_ylabel("global MAE (per seed)")
    ax.set_title("Per-seed MAE distribution by tier")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out / FIGURE["mae_distributions"])
