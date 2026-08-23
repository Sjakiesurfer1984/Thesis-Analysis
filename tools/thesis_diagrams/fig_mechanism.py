"""Figure: the one architectural difference the thesis is about.

Tier 2B and Tier 3 hold everything constant that can be held constant. Same
326 companies, same six features, same GRU of width 64, same prediction head,
same loss, same complete edge set, same seeds. What differs is two things, and
both of them are visible here as the order of the boxes:

  what attention reads    Tier 2B queries and keys come from the updated
                          memory and the time encoding, 80-dimensional.
                          Tier 3's come from the six engineered features.
  where attention sits    Tier 2B updates memory and then attends. Tier 3
                          attends first, and the attention output is a term
                          in the message the GRU consumes, which is why the
                          message is 144-dimensional rather than 86.

Both are read from tier2/model.py and tier3/model.py at commit 76ae398. The
dimensions on the diagram are the tensor shapes in those files, not rounded
descriptions of them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from style import (BODY_SIZE, FAINT, INK, LABEL_SIZE, MUTED, SMALL_SIZE,
                   TIER_COLOURS, Canvas, arrow, box, save, text, title)


@dataclass(frozen=True)
class Step:
    """One box in a forward pass, with an optional second line inside it."""

    label: str
    detail: str = ""
    height: float = 10.0
    marked: bool = False


TIER_2B = [
    Step("Six engineered features", "N x 6", 8.5),
    Step("message  =  features  ||  memory  ||  time", "N x 86", 9.5),
    Step("GRU memory update", "memory at t,  N x 64", 9.5),
    Step("Attention over the complete graph",
         "queries, keys and values from memory and time,  N x 80",
         12.0, marked=True),
    Step("head( memory  ||  attention output )", "N x 128,  softplus", 9.5),
]

TIER_3 = [
    Step("Six engineered features", "N x 6", 8.5),
    Step("Multi-head attention over the features",
         "queries, keys and values all from the six features,  N x 6\n"
         "scores are 4 x N x N: dense, asymmetric, never thresholded",
         12.0, marked=True),
    Step("message  =  attention output  ||  memory  ||  time", "N x 144", 9.5),
    Step("GRU memory update", "memory at t,  N x 64", 9.5),
    Step("head( memory  ||  attention output )", "N x 128,  softplus", 9.5),
]

PANELS = [("Tier 2B", TIER_2B), ("Tier 3", TIER_3)]

TOP = 74.0
GAP = 4.0
PANEL_W = 45.0
PANEL_X = [1.5, 53.5]


def draw(out: Path) -> None:
    fig, ax = Canvas(11.0, 7.0).open()
    title(ax,
          "Where attention sits, and what it reads",
          "One trading day through each model. Everything not shown is "
          "identical between them:\nsame companies, same features, same GRU, "
          "same head, same loss, same seeds.")

    for (name, steps), x in zip(PANELS, PANEL_X):
        colour = TIER_COLOURS[name]
        box(ax, x, 79.0, PANEL_W, 7.0, face=colour, edge=colour, z=2)
        text(ax, x + PANEL_W / 2, 82.5, name, size=LABEL_SIZE,
             colour="white", weight="bold")
        _stack(ax, x, steps, colour)

    text(ax, 50, 3.5,
         "Tier 2B updates memory, then attends. Tier 3 attends, then feeds "
         "that attention into the memory update.",
         size=BODY_SIZE, colour=INK, weight="bold")
    save(fig, out)


def _stack(ax, x, steps: list[Step], colour: str) -> None:
    y = TOP
    for i, step in enumerate(steps):
        bottom = y - step.height
        face = "#FFFFFF" if not step.marked else _tint(colour)
        edge = colour if step.marked else FAINT
        box(ax, x, bottom, PANEL_W, step.height, face=face, edge=edge,
            lw=1.6 if step.marked else 1.0)
        if step.detail:
            text(ax, x + PANEL_W / 2, bottom + step.height * 0.66, step.label,
                 size=BODY_SIZE, colour=INK,
                 weight="bold" if step.marked else "normal")
            text(ax, x + PANEL_W / 2, bottom + step.height * 0.27, step.detail,
                 size=SMALL_SIZE, colour=colour if step.marked else MUTED)
        else:
            text(ax, x + PANEL_W / 2, bottom + step.height / 2, step.label,
                 size=BODY_SIZE, colour=INK)
        if i < len(steps) - 1:
            arrow(ax, x + PANEL_W / 2, bottom, x + PANEL_W / 2, bottom - GAP,
                  colour=MUTED)
        y = bottom - GAP


def _tint(hex_colour: str, amount: float = 0.90) -> tuple[float, float, float]:
    """The tier colour lifted towards white, so marked boxes read as a fill
    rather than as a second foreground colour competing with the text."""
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(c + (1.0 - c) * amount for c in (r, g, b))


if __name__ == "__main__":
    draw(Path("out/fig_mechanism.png"))
