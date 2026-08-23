"""Figure: what actually differs between the five tiers.

Every fact on this diagram is read from the model definitions in the tagged
commit, not from the prose:

  tier1/model.py   static correlation graph, no memory, no attention
  tier2/model.py   message = [features, memory, time] -> GRU -> attention over
                   neighbours, queries from the updated memory, keys and values
                   from memory and the time encoding, masked by edge_index
  tier2b/train_unit.py  the same Tier2TGN with CompleteGraphStrategy, so the
                   mask is the only collaborator that changes
  tier3/model.py   attention over the six engineered features first, dense and
                   unmasked, and its output enters the GRU message
  tier4/model.py   two encoder layers, stateless, no graph

The point of the figure is the brackets underneath. H2a and H2b each vary one
row, and the diagram is what makes that checkable at a glance rather than a
claim the reader has to take on trust. H1 and H3 are drawn on the same footing
so that what they do not control is equally visible.

Parameter counts are the rounded figures the thesis already states. The
docstrings in the repository disagree with each other at the unit level, Tier 2
reading 47,737 in one place and 47,753 in another, so quoting an exact count
here would put a fourth number into circulation for no gain.
"""
from __future__ import annotations

from pathlib import Path

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, Canvas, arrow, box, save, text, title)

TIERS = [
    ("Tier 1", "static GCN", "~4,700", [
        "correlation threshold,\nfitted once on train",
        "none",
        "no attention",
        "graph convolution\nonly",
    ]),
    ("Tier 2", "rolling TGN", "~47,800", [
        "correlation threshold,\nrefreshed every 20 days",
        "GRU, 64 per company",
        "memory and time\n(80-dim), masked",
        "after the\nmemory update",
    ]),
    ("Tier 2B", "complete-graph TGN", "~47,800", [
        "complete: all 326\nattend to all 326",
        "GRU, 64 per company",
        "memory and time\n(80-dim), unmasked",
        "after the\nmemory update",
    ]),
    ("Tier 3", "latent TGN", "~45,700", [
        "none given; inferred\nafresh each day",
        "GRU, 64 per company",
        "the six engineered\nfeatures (6-dim)",
        "before it: its output\nenters the message",
    ]),
    ("Tier 4", "Transformer", "~66,900", [
        "none",
        "none",
        "projected features\n(64-dim)",
        "two encoder layers,\nstateless",
    ]),
]

ROWS = ["Edge set", "Persistent memory", "Attention reads", "Attention sits"]

# (tag, pair as the hypothesis states it, first column, last column,
#  what the comparison varies, colour key)
#
# The pair is written out rather than derived from the column order. H2a is
# stated as Tier 2 against Tier 2B and H3 as Tier 3 against Tier 4, and
# deriving the wording from left-to-right position would silently reverse both.
COMPARISONS = [
    ("H1", "Tier 3 against Tier 1", 0, 3,
     "ten times the parameters, a different architecture: "
     "not capacity-controlled", "Tier 1"),
    ("H2a", "Tier 2 against Tier 2B", 1, 2,
     "the correlation mask, and nothing else", "Tier 2B"),
    ("H2b", "Tier 2B against Tier 3", 2, 3,
     "what attention reads, and where it sits", "Tier 3"),
    ("H3", "Tier 3 against Tier 4", 3, 4,
     "Tier 4 is 47 per cent larger: a conservative test", "Tier 4"),
]

LEFT = 15.0
GAP = 1.2
HEAD_TOP = 82.0
HEAD_H = 8.0
ROW_TOP = 75.0
ROW_H = 12.5
BRACKET_YS = [19.0, 13.5, 8.0, 2.5]


def draw(out: Path) -> None:
    fig, ax = Canvas(11.2, 6.8).open()
    title(ax,
          "What separates the five tiers",
          "Read from the model definitions at commit 76ae398. Each comparison "
          "below is named by the rows it varies.")

    span = (100.0 - LEFT - GAP * (len(TIERS) - 1)) / len(TIERS)
    xs = [LEFT + i * (span + GAP) for i in range(len(TIERS))]

    for i, row in enumerate(ROWS):
        y = ROW_TOP - i * ROW_H
        text(ax, LEFT - 2.5, y - ROW_H / 2 + 1.0, row, size=BODY_SIZE,
             colour=MUTED, weight="bold", ha="right")

    for (name, sub, params, cells), x in zip(TIERS, xs):
        colour = TIER_COLOURS[name]
        box(ax, x, HEAD_TOP, span, HEAD_H, face=colour, edge=colour, z=2)
        text(ax, x + span / 2, HEAD_TOP + HEAD_H - 3.0, name,
             size=LABEL_SIZE, colour="white", weight="bold")
        text(ax, x + span / 2, HEAD_TOP + 3.0, sub,
             size=SMALL_SIZE, colour="white")
        text(ax, x + span / 2, HEAD_TOP - 3.2, f"{params} parameters",
             size=SMALL_SIZE, colour=colour, weight="bold")

        for i, cell in enumerate(cells):
            y = ROW_TOP - (i + 1) * ROW_H
            box(ax, x, y, span, ROW_H - 1.6, face="#FBFBFC", edge=FAINT, lw=0.9)
            text(ax, x + span / 2, y + (ROW_H - 1.6) / 2, cell,
                 size=SMALL_SIZE, colour=INK)

    for (tag, pair, first, last, caption, key), y in zip(COMPARISONS,
                                                         BRACKET_YS):
        _bracket(ax, xs[first], xs[last] + span, y, tag, caption,
                 TIER_COLOURS[key], pair)

    save(fig, out)


def _bracket(ax, x0, x1, y, tag, caption, colour, pair) -> None:
    """A span marker under the columns a comparison holds between."""
    ax.plot([x0, x1], [y, y], color=colour, lw=1.5, zorder=3)
    for x in (x0, x1):
        ax.plot([x, x], [y, y + 1.4], color=colour, lw=1.5, zorder=3)
    text(ax, LEFT - 2.5, y, f"{tag}   {pair}", size=SMALL_SIZE,
         colour=colour, weight="bold", ha="right")
    text(ax, (x0 + x1) / 2, y + 3.0, caption, size=SMALL_SIZE, colour=MUTED)


if __name__ == "__main__":
    draw(Path("out/fig_tier_comparison.png"))
