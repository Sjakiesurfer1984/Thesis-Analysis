"""Figure: the distribution of Tier 3's daily mean attention entropy.

This replaces a figure that was drawn over the whole attention archive. The
archive holds Tier 2 as well as Tier 3, and the two attend to different
things: Tier 2 over the neighbours its correlation mask admits, Tier 3 over
the entire cross-section. Pooling them produces a bimodal histogram whose two
modes are the two tiers rather than two states of one tier, and the printed
figure and Table 11 both read that bimodality as a property of the inferred
graph.

On Tier 3 alone the picture is not bimodal and is much starker. The mean sits
at 98.5 per cent of the ln(326) uniform maximum, an effective 299 of 326
neighbours, and 96 per cent of records lie above 95 per cent of the maximum.
The inferred graph is close to uniform almost always, which is the same
statement as the collapse to a cross-sectional average that Chapter 8
identifies as the mechanism.

Both executions are drawn, because they agree to three decimal places and the
agreement is itself worth showing: the temporal defects did not touch this.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, save)

N_STOCKS = 326
MAX_ENTROPY = math.log(N_STOCKS)
# Repo-relative by default so the figure is reproducible from a clean
# checkout; override with argv[1] to draw from a series held elsewhere.
SERIES = Path(__file__).resolve().parents[2] / "_attn_series"
RUNS = [("first execution", "tier3_july.csv", "#9E9E9E", (0, (5, 3))),
        ("corrected execution", "tier3_august.csv", TIER_COLOURS["Tier 3"],
         "solid")]


def entropies(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8") as fh:
        return np.array([float(r["entropy"]) for r in csv.DictReader(fh)])


def draw(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    bins = np.linspace(0.88, 1.001, 70)

    for label, name, colour, dash in RUNS:
        e = entropies(SERIES / name) / MAX_ENTROPY
        ax.hist(e, bins=bins, histtype="step", linewidth=1.8, color=colour,
                linestyle=dash, zorder=3,
                label=f"{label}   n = {len(e):,}, mean {e.mean():.3f}")

    top = ax.get_ylim()[1]
    for cut, text in ((0.95, "95% of maximum: 96% of records lie above"),
                      (0.99, "99% of maximum: 52%")):
        ax.axvline(cut, color=MUTED, lw=1.0, linestyle=(0, (2, 3)), zorder=2)
        ax.text(cut - 0.0015, top * 0.62, text, rotation=90, va="center",
                ha="right", fontsize=SMALL_SIZE, color=MUTED)

    ax.set_xlabel(f"daily mean attention entropy as a share of the "
                  f"ln({N_STOCKS}) = {MAX_ENTROPY:.3f} uniform maximum",
                  fontsize=BODY_SIZE, color=MUTED)
    ax.set_ylabel("records", fontsize=BODY_SIZE, color=MUTED)
    ax.tick_params(labelsize=SMALL_SIZE, colors=INK, length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FAINT)
    ax.grid(axis="y", color=FAINT, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=SMALL_SIZE, frameon=False, loc="upper left")

    ax.set_title("Tier 3's inferred graph is close to uniform, in both "
                 "executions",
                 fontsize=LABEL_SIZE + 1, fontweight="bold", loc="left",
                 pad=24)
    ax.text(0, 1.055,
            "Tier 3 only, on the 748 evaluated days, ten seeds. The earlier "
            "version of this figure pooled Tier 2's mask-restricted "
            "attention with Tier 3's, and its two modes were the two tiers.",
            transform=ax.transAxes, fontsize=SMALL_SIZE, color=MUTED,
            va="bottom")
    fig.tight_layout()
    save(fig, out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        SERIES = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out/fig_attention_entropy.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(out)
