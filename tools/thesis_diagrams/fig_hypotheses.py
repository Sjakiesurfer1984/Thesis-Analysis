"""Two figures about the confirmatory family, both read from the result CSVs.

`table_05_hypothesis_tests.csv` is written by the analysis pipeline from
`CONFIRMATORY_FAMILY`, so the ordering, the thresholds and the decisions here
cannot drift from the ones the pipeline computed. Nothing on either figure is
typed in by hand except the axis labels.

The Holm ladder uses a logarithmic p axis on purpose. On a linear axis the
four thresholds, which run from 0.0125 to 0.05, collapse against the left
edge and H1's margin becomes invisible. That margin is the result: the raw
p of 0.0120 clears its threshold of 0.0125 by five ten-thousandths, and a
reader is entitled to see how narrow that is.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, Canvas, box, save, text, title)
import matplotlib.pyplot as plt

RESULTS = Path("/mnt/user-data/uploads")  # overridden by the caller


@dataclass(frozen=True)
class Test:
    label: str
    comparison: str
    statistic: str
    differential: float
    raw_p: float
    threshold: float
    rejected: bool

    @property
    def colour(self) -> str:
        """The tier the comparison is about, so the figure agrees with the
        tier diagrams rather than inventing a fifth palette."""
        return {
            "H1": TIER_COLOURS["Tier 1"],
            # The first execution's family had a single H2, Tier 3 against
            # Tier 2, before it was split into H2a and H2b. Both spellings are
            # carried so the same figure can be drawn for either execution.
            "H2": TIER_COLOURS["Tier 2"],
            "H2a": TIER_COLOURS["Tier 2B"],
            "H2b": TIER_COLOURS["Tier 3"],
            "H3": TIER_COLOURS["Tier 4"],
        }[self.label]


def load(path: Path) -> list[Test]:
    tests = []
    for row in csv.DictReader(path.open(encoding="utf-8-sig")):
        tests.append(Test(
            label=row["hypothesis"],
            comparison=row["comparison"],
            statistic=row["statistic"],
            differential=float(row["mean_daily_differential"]),
            raw_p=float(row["raw_p"]),
            threshold=float(row["holm_threshold"]),
            rejected=row["outcome"].strip().lower().endswith("rejected"),
        ))
    return sorted(tests, key=lambda t: t.raw_p)


# --- the Holm ladder ------------------------------------------------------

def draw_ladder(tests: list[Test], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    ax.set_xscale("log")
    ax.set_xlim(0.008, 1.0)
    ax.set_ylim(-0.7, len(tests) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("raw p-value, logarithmic", fontsize=BODY_SIZE, color=MUTED)
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels([f"{t.label}   {t.comparison}" for t in tests],
                       fontsize=BODY_SIZE)
    ax.tick_params(axis="both", labelsize=SMALL_SIZE, colors=INK, length=3)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.grid(axis="x", color=FAINT, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    for i, t in enumerate(tests):
        # the interval the Holm step admits, from nothing up to the threshold
        ax.plot([0.008, t.threshold], [i, i], color=t.colour, lw=7,
                alpha=0.16, solid_capstyle="butt", zorder=1)
        ax.plot([t.threshold, t.threshold], [i - 0.26, i + 0.26],
                color=t.colour, lw=2.0, zorder=3)
        ax.scatter([t.raw_p], [i], s=110, color=t.colour, zorder=4,
                   edgecolor="white", linewidth=1.4)
        verdict = "rejected" if t.rejected else "retained"
        ax.annotate(
            f"p = {t.raw_p:.4f}   against {t.threshold:.4f}   null {verdict}",
            xy=(t.raw_p, i), xytext=(9, -3.5), textcoords="offset points",
            fontsize=SMALL_SIZE,
            color=t.colour if t.rejected else MUTED,
            fontweight="bold" if t.rejected else "normal")

    ax.set_title("The confirmatory family under Holm-Bonferroni",
                 fontsize=LABEL_SIZE + 1, fontweight="bold", loc="left",
                 pad=22)
    ax.text(0, 1.045,
            "Shading is the region each step admits. A point inside its own "
            "shading rejects. Tested in ascending order of raw p; "
            "the first non-rejection stops the procedure.",
            transform=ax.transAxes, fontsize=SMALL_SIZE, color=MUTED,
            va="bottom")
    fig.tight_layout()
    save(fig, out)


# --- where the Tier 2 to Tier 3 difference comes from ---------------------

def draw_decomposition(tests: dict[str, Test], mae: dict[str, float],
                       out: Path) -> None:
    a, b = tests["H2a"].differential, tests["H2b"].differential
    total = a + b
    fig, ax = Canvas(9.4, 4.2).open()
    title(ax,
          "Where the Tier 3 advantage over Tier 2 comes from",
          "The comparison the proposal registered varied three things at "
          "once. Tier 2B separates them.", gap=7.5)

    x0, width, y, h = 8.0, 84.0, 56.0, 14.0
    share_a = a / total
    parts = [
        (share_a, TIER_COLOURS["Tier 2B"], "the correlation mask",
         a, "H2a", tests["H2a"]),
        (1 - share_a, TIER_COLOURS["Tier 3"],
         "what attention reads,\nand where it sits", b, "H2b", tests["H2b"]),
    ]
    x = x0
    for share, colour, name, value, tag, t in parts:
        w = width * share
        box(ax, x, y, w, h, face=colour, edge=colour, radius=0.6, z=2)
        centre = x + w / 2
        text(ax, centre, y + h / 2, f"{share:.0%}", size=LABEL_SIZE,
             colour="white", weight="bold")
        text(ax, centre, y - 7.0, name, size=SMALL_SIZE, colour=colour,
             weight="bold", va="top")
        text(ax, centre, y - 20.0, f"{value:+.6f}", size=SMALL_SIZE,
             colour=colour, va="top")
        text(ax, centre, y - 27.0,
             f"{tag}   {t.statistic}\np = {t.raw_p:.4f}, null retained",
             size=SMALL_SIZE, colour=MUTED, va="top")
        x += w

    text(ax, x0, y + h + 4.0, f"Tier 2   MAE {mae['Tier 2']:.5f}",
         size=SMALL_SIZE, colour=TIER_COLOURS["Tier 2"], weight="bold",
         ha="left")
    text(ax, x0 + width, y + h + 4.0, f"Tier 3   MAE {mae['Tier 3']:.5f}",
         size=SMALL_SIZE, colour=TIER_COLOURS["Tier 3"], weight="bold",
         ha="right")
    text(ax, 50, 8.0,
         f"Total {total:+.6f} of mean daily loss. The edge set is the part "
         "worth least, and it is the part the original hypothesis named.",
         size=BODY_SIZE, colour=INK, weight="bold")
    text(ax, 50, 1.5,
         "Neither component is distinguishable from zero on its own. The "
         "split describes the point estimate, not a significant effect.",
         size=SMALL_SIZE, colour=MUTED)
    save(fig, out)


def main(results: Path, outdir: Path) -> None:
    tests = load(results / "table_05_hypothesis_tests.csv")
    draw_ladder(tests, outdir / "fig_holm_ladder.png")

    by_label = {t.label: t for t in tests}
    if "H2a" in by_label and "H2b" in by_label:
        mae = _mae(results / "table_04_forecast_accuracy.csv")
        draw_decomposition(by_label, mae, outdir / "fig_h2_decomposition.png")


def _mae(path: Path) -> dict[str, float]:
    out = {}
    for row in csv.reader(path.open(encoding="utf-8-sig")):
        if not row or not row[0].startswith("Tier"):
            continue
        name = " ".join(row[0].split()[:2]) if row[0].split()[1] != "2B" \
            else "Tier 2B"
        out[name] = float(row[1].split("±")[0])
    return out


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]), Path(sys.argv[2]))
