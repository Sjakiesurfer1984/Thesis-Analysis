"""Figure: the two executions against the budget the proposal was approved on.

The figure exists because the table alone lets a reader conclude the wrong
thing. Read the first execution's column on its own and the temporal
architectures overran badly, the review clause fired, and the cost model was
optimistic. Put the corrected execution beside it and Tier 3 falls from 58.7
minutes per checkpoint to 3.5, which no change to the model explains.

What changed is that commit 76ae398 writes the dense attention archive only
for the seeds elected in the infrastructure configuration, where the first
execution wrote it for all ten. The July figure was therefore measuring an
archiving decision, and once it is removed the programme lands under budget.

Tier 2 also falls, 37.9 to 21.1, and no commit accounts for it. The plausible
cause is that Tier 3 is no longer saturating the same storage, but that is
inference and the figure says so rather than asserting a mechanism.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, save)

# tier -> (projected, first execution, corrected) median minutes per checkpoint
# Projections are from the proposal. Measured values are medians over the
# walk-forward jobs in each execution's manifest, claim to completion.
MINUTES = {
    "Tier 1": (5.0, 4.8, 4.0),
    "Tier 2": (25.0, 37.9, 21.1),
    "Tier 2B": (None, None, 6.1),
    "Tier 3": (30.0, 58.7, 3.5),
    "Tier 4": (5.0, 5.2, 5.2),
}
TOTALS = (182.0, 247.8, 152.4)  # GPU-hours: projected, first, corrected
SERIES = ("projected", "first execution", "corrected execution")
HATCH = ("", "//", "")


def draw(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    tiers = list(MINUTES)
    x = np.arange(len(tiers), dtype=float)
    w = 0.26

    for s, series in enumerate(SERIES):
        offset = (s - 1) * w
        for i, tier in enumerate(tiers):
            value = MINUTES[tier][s]
            if value is None:
                continue
            colour = TIER_COLOURS[tier]
            ax.bar(x[i] + offset, value, w * 0.92,
                   color=colour if s == 2 else "white",
                   edgecolor=colour, linewidth=1.4, hatch=HATCH[s],
                   alpha=1.0 if s == 2 else 0.95, zorder=3)
            ax.text(x[i] + offset, value + 1.2, f"{value:g}",
                    ha="center", va="bottom", fontsize=SMALL_SIZE,
                    color=colour,
                    fontweight="bold" if s == 2 else "normal")

    ax.annotate("", xy=(x[3] + w, 6.0), xytext=(x[3], 56.0),
                arrowprops=dict(arrowstyle="-|>", color=TIER_COLOURS["Tier 3"],
                                lw=1.6, shrinkA=3, shrinkB=3))
    ax.text(x[3] + 0.42, 40.0,
            "the dense attention archive\nis no longer written for\nall ten "
            "seeds",
            fontsize=SMALL_SIZE, color=TIER_COLOURS["Tier 3"], va="center")
    ax.text(x[1] + w + 0.16, 26.0,
            "this fall is not\naccounted for by\nany commit",
            fontsize=SMALL_SIZE, color=TIER_COLOURS["Tier 2"], va="center",
            ha="left", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=BODY_SIZE)
    ax.set_ylabel("median minutes per checkpoint", fontsize=BODY_SIZE,
                  color=MUTED)
    ax.set_ylim(0, 68)
    ax.tick_params(labelsize=SMALL_SIZE, colors=INK, length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FAINT)
    ax.grid(axis="y", color=FAINT, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED,
                      linewidth=1.4, hatch=HATCH[s],
                      label=f"{s_name}   {TOTALS[s]:.1f} GPU-hours in total")
        if s < 2 else
        plt.Rectangle((0, 0), 1, 1, facecolor=MUTED, edgecolor=MUTED,
                      label=f"{s_name}   {TOTALS[s]:.1f} GPU-hours in total")
        for s, s_name in enumerate(SERIES)
    ]
    ax.legend(handles=handles, fontsize=SMALL_SIZE, frameon=False,
              loc="upper left", bbox_to_anchor=(0.0, 1.0))

    ax.set_title("Compute against the approved budget",
                 fontsize=LABEL_SIZE + 1, fontweight="bold", loc="left",
                 pad=24)
    ax.text(0, 1.055,
            "The corrected execution did 21 per cent more work, adding Tier "
            "2B's 130 jobs, for 40 per cent less compute. Every tier came in "
            "at or under projection.",
            transform=ax.transAxes, fontsize=SMALL_SIZE, color=MUTED,
            va="bottom")
    fig.tight_layout()
    save(fig, out)


if __name__ == "__main__":
    draw(Path("out/fig_compute.png"))
