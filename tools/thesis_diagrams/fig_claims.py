"""Figure: what the corrected execution supports, and what it does not.

A discussion chapter that states a result and then spends a page qualifying it
reads as hedging. The same content in two columns reads as precision, and it
is much harder for an examiner to find a claim that has been quietly left
standing. Every line on the left is traceable to a number in Chapter 6; every
line on the right names the specific reason the stronger claim is unavailable.

The rejection of H1 sits on the left, but with its margin attached. It cleared
its Holm threshold by five ten-thousandths, and a figure that showed the
rejection without the margin would be making a claim the data does not carry.
"""
from __future__ import annotations

from pathlib import Path

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, Canvas, box, save, text, title)

SUPPORTED = [
    ("Tier 3 is more accurate than Tier 1",
     "DM = -2.519, p = 0.0120 against a Holm threshold of 0.0125. "
     "The margin is five ten-thousandths: a family of five comparisons "
     "would not have rejected."),
    ("The latent graph trains stably at scale",
     "755 jobs, ten seeds, thirteen checkpoints. Seed dispersion is one to "
     "two orders of magnitude below the between-tier differences."),
    ("The inferred structure is a usable object",
     "Dense, asymmetric, recomputed every trading day, never thresholded, "
     "and archived across all evaluation days."),
    ("The correlation mask is worth little",
     "It accounts for 14 per cent of the Tier 2 to Tier 3 difference. The "
     "other 86 per cent is what attention reads and where it sits."),
]

UNSUPPORTED = [
    ("That the gain is structure, not capacity",
     "H1 is not capacity-controlled. Tier 3 carries ten times Tier 1's "
     "parameters and a different architecture."),
    ("That a learnt graph beats a heuristic one",
     "H2a and H2b both retain the null. Neither component of the "
     "decomposition is distinguishable from zero."),
    ("That structure beats no structure at all",
     "Tier 4 has no graph and no memory and is nominally the most accurate "
     "model tested. H3 retains, with the sign against the hypothesis."),
    ("Anything beyond this universe and horizon",
     "One survivor panel of 326 companies, 748 evaluated days, one target "
     "definition. The regime-conditional result sits outside the "
     "confirmatory family and carries no correction."),
]

COLUMNS = [
    ("What the results support", SUPPORTED, TIER_COLOURS["Tier 3"], 1.5),
    ("What they do not support", UNSUPPORTED, TIER_COLOURS["Tier 2"], 51.0),
]
COL_W = 47.0
TOP = 74.0
ROW_H = 16.5
GAP = 1.8

# One line of body text, in canvas units. The canvas is 100 units tall
# whatever the figure's inches are, so this is derived from the two together
# rather than guessed: 6.2 inches is 446 points, and a 9 point line sets
# about 10.8 points.
LINE = 10.8 / (6.2 * 72.0) * 100.0


def draw(out: Path) -> None:
    fig, ax = Canvas(10.6, 6.2).open()
    title(ax,
          "What the corrected execution licenses",
          "Each claim on the left is a number in Chapter 6. Each claim on "
          "the right names the reason the stronger version is "
          "unavailable.", gap=7.0)

    for heading, items, colour, x in COLUMNS:
        box(ax, x, 79.0, COL_W, 6.5, face=colour, edge=colour, z=2)
        text(ax, x + COL_W / 2, 82.2, heading, size=LABEL_SIZE,
             colour="white", weight="bold")
        y = TOP
        for claim, because in items:
            bottom = y - ROW_H
            box(ax, x, bottom, COL_W, ROW_H, face="#FBFBFC", edge=FAINT,
                lw=0.9)
            ax.plot([x + 0.9, x + 0.9], [bottom + 1.4, y - 1.4],
                    color=colour, lw=2.4, solid_capstyle="round", zorder=3)
            wrapped = _wrap(claim, 44)
            text(ax, x + 3.0, y - 3.4, wrapped, size=BODY_SIZE,
                 colour=INK, weight="bold", ha="left", va="top")
            text(ax, x + 3.0,
                 y - 3.4 - LINE * wrapped.count("\n") - LINE * 1.55,
                 _wrap(because, 58), size=SMALL_SIZE, colour=MUTED,
                 ha="left", va="top")
            y = bottom - GAP

    save(fig, out)


def _wrap(s: str, width: int) -> str:
    """Wrap to a character count rather than to the axes, because the text is
    positioned by hand and matplotlib will not reflow it."""
    words, lines, line = s.split(), [], ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if len(candidate) > width and line:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return "\n".join(lines)


if __name__ == "__main__":
    draw(Path("out/fig_claims.png"))
