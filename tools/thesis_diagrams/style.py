"""Shared drawing vocabulary for the thesis diagrams.

The figures in Chapter 6 are produced by the analysis pipeline from the result
CSVs. The figures here are different: they are diagrams of the design and of
the argument, with no data behind them beyond numbers already reported. They
still have to look like they belong beside the plotted ones, so the palette,
the type sizes and the box vocabulary live here rather than being repeated in
each drawing.

The tier colours are the ones the analysis pipeline already uses, and they
passed `scripts/validate_palette.js` for normal vision, protanopia,
deuteranopia and tritanopia. Nothing here may introduce a new tier colour.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TIER_COLOURS: dict[str, str] = {
    "Tier 1": "#4A90D9",
    "Tier 2": "#D97B4A",
    "Tier 2B": "#C2185B",
    "Tier 3": "#8B5CF6",
    "Tier 4": "#2ECC71",
}
NAIVE = "#8C8C8C"
INK = "#1A1A1A"
MUTED = "#5A5A5A"
FAINT = "#D8D8D8"
PAPER = "#FFFFFF"

TITLE_SIZE = 13
LABEL_SIZE = 10
BODY_SIZE = 9
SMALL_SIZE = 8

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})


@dataclass(frozen=True)
class Canvas:
    """A blank axes in figure coordinates, so every diagram measures alike.

    Diagrams are laid out by hand rather than by a plotting routine, and the
    one thing that makes hand layout tolerable is that every drawing uses the
    same coordinate system: 0 to 100 across, 0 to 100 up, origin bottom left.
    """

    width: float
    height: float

    def open(self) -> tuple[plt.Figure, plt.Axes]:
        fig, ax = plt.subplots(figsize=(self.width, self.height))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        return fig, ax


def box(ax, x, y, w, h, *, face=PAPER, edge=FAINT, lw=1.2, radius=1.2, z=1):
    """A rounded rectangle positioned by its bottom-left corner."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=z,
        mutation_aspect=1,
    )
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, *, size=BODY_SIZE, colour=INK, weight="normal",
         ha="center", va="center", z=3, style="normal"):
    return ax.text(x, y, s, fontsize=size, color=colour, fontweight=weight,
                   ha=ha, va=va, zorder=z, fontstyle=style)


def arrow(ax, x0, y0, x1, y1, *, colour=MUTED, lw=1.3, z=2, dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=11,
        linewidth=lw, color=colour, zorder=z,
        linestyle=(0, (4, 3)) if dashed else "solid",
        shrinkA=0, shrinkB=0,
    ))


def title(ax, s, subtitle: str = "", gap: float = 5.5) -> None:
    """Title at the top left, subtitle under it.

    `gap` is in the 0 to 100 canvas units, which are not a fixed number of
    points: a short figure has the same 100 units as a tall one, so the same
    gap puts the subtitle through the title. Short figures pass a larger gap.
    """
    text(ax, 0, 99, s, size=TITLE_SIZE, weight="bold", ha="left", va="top")
    if subtitle:
        text(ax, 0, 99 - gap, subtitle, size=BODY_SIZE, colour=MUTED,
             ha="left", va="top")


def save(fig, path) -> None:
    # Create the destination rather than failing on it. Every one of these
    # scripts writes to out/ and none of them created it, so a clean
    # checkout produced four tracebacks and one figure.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")
