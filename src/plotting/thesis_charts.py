"""The four Chapter 6 charts that are built from the results tables.

WHY THESE ARE HERE
------------------
`src/plotting/__init__.py` draws the figures that need the raw arrays: the
Diebold-Mariano densities, the bootstrap histogram, the regime bars, the rolling
error and the per-seed violins. The remaining four Chapter 6 figures were made
by hand from the CSVs and existed only as image files, which meant that when the
corrected execution replaced every table, the figures beside them still showed
the superseded run. Nineteen of the twenty-two images in rev 0.12 were
byte-identical to rev 0.10, dated before the corrected execution existed.

So they are code now, driven by the same CSVs the tables come from. Point this
at an output directory and the figures cannot disagree with the tables in it.

COLOUR
------
Tiers keep the palette already in use. Tier 2B is new and needed a fifth hue.
It was chosen by running the palette through a colour-vision validator rather
than by eye: candidates in the orange and gold family failed the normal-vision
separation check against Tier 2's orange at ΔE 8 to 15, and teal passed only
into the 6-8 warning band under protanopia. #C2185B clears every check, with
worst adjacent separation ΔE 15.9 under deuteranopia and 19.8 under normal
vision.

Every bar is also directly labelled, so identity never rests on colour alone,
and the charts survive being printed in greyscale.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Existing tier palette, unchanged, plus the validated fifth.
TIER_COLOURS: dict[str, str] = {
    "Tier 1": "#4A90D9",
    "Tier 2": "#D97B4A",
    "Tier 2B": "#C2185B",
    "Tier 3": "#8B5CF6",
    "Tier 4": "#2ECC71",
}
NAIVE_COLOUR = "#8C8C8C"        # one grey for every parameter-free rule
INK = "#222222"
INK_MUTED = "#666666"
GRID = "#DDDDDD"
DPI = 150


def _tier_key(name: str) -> str | None:
    """Map a row label such as 'Tier 2B, complete-graph TGN' to 'Tier 2B'."""
    for key in ("Tier 2B", "Tier 1", "Tier 2", "Tier 3", "Tier 4"):
        if name.startswith(key):
            return key
    return None


def _colour(name: str) -> str:
    key = _tier_key(name)
    return TIER_COLOURS[key] if key else NAIVE_COLOUR


def _short(name: str) -> str:
    """Row labels are long enough to collide on an axis; shorten them."""
    key = _tier_key(name)
    if key:
        return key
    return (name.replace("EWMA (lambda=0.94)", "EWMA, λ=0.94")
                .replace("Trailing mean (", "Trailing mean, ")
                .replace("days)", "days")
                .replace("Naive, ", "Naive "))


def _style(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(INK)


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# --- the four figures -------------------------------------------------------

def naive_benchmarks(out: Path) -> Path | None:
    """Every forecaster's MAE on identical days, learnt and parameter-free."""
    src = out / "table_07_naive_benchmarks.csv"
    if not src.exists():
        return None
    rows = sorted(_rows(src), key=lambda r: float(r["mae"]))
    names = [_short(r["forecaster"]) for r in rows]
    values = [float(r["mae"]) for r in rows]
    colours = [_colour(r["forecaster"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar(names, values, color=colours, width=0.62, zorder=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.5f}", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    best_naive = min(float(r["mae"]) for r in rows if _tier_key(r["forecaster"]) is None)
    ax.axhline(best_naive, color=INK_MUTED, lw=1.2, ls="--", zorder=1,
               label=f"best forecaster with no learnt parameters, {best_naive:.5f}")
    ax.set_ylabel("Mean absolute error")
    ax.set_ylim(0, max(values) * 1.16)
    ax.legend(frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _style(ax)
    return _save(fig, out / "figure_15_naive_benchmarks.png")


def dispersion(out: Path) -> Path | None:
    """Spread of each forecaster's per-equity mean, against the realised spread."""
    src = out / "table_08_dispersion.csv"
    if not src.exists():
        return None
    rows = sorted(_rows(src), key=lambda r: -float(r["dispersion_ratio"]))
    names = [_short(r["forecaster"]) for r in rows]
    values = [float(r["dispersion_ratio"]) for r in rows]
    colours = [_colour(r["forecaster"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar(names, values, color=colours, width=0.62, zorder=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    ax.axhline(1.0, color=INK_MUTED, lw=1.2, ls="--", zorder=1,
               label="ratio of one: forecasts vary between equities as much as reality does")
    ax.set_ylabel("Dispersion ratio")
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _style(ax)
    return _save(fig, out / "figure_16_dispersion.png")


def level_correction(out: Path) -> Path | None:
    """Each tier against the benchmark, before and after restoring the level."""
    src = out / "table_09_level_correction.csv"
    if not src.exists():
        return None
    rows = _tier_sort([r for r in _rows(src) if r.get("vs_benchmark_corrected_pct")], "model")
    names = [_short(r["model"]) for r in rows]
    raw = [float(r["vs_benchmark_raw_pct"]) for r in rows]
    corrected = [float(r["vs_benchmark_corrected_pct"]) for r in rows]

    x = range(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.6))
    b1 = ax.bar([i - width / 2 - 0.01 for i in x], raw, width, zorder=2,
                color="#B9C6D4", label="as forecast")
    b2 = ax.bar([i + width / 2 + 0.01 for i in x], corrected, width, zorder=2,
                color=[_colour(r["model"]) for r in rows])
    from matplotlib.patches import Patch
    legend_handles = [b1,
                      Patch(facecolor="white", edgecolor=INK_MUTED,
                            label="after restoring each equity's own level, "
                                  "coloured by tier")]
    for bars, vals in ((b1, raw), (b2, corrected)):
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v,
                    f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=1)
    ax.set_xticks(list(x), names)
    ax.set_ylabel("Accuracy against the 120-day trailing mean (%)")
    ax.set_ylim(min(raw) * 1.22, max(corrected) * 1.35)
    ax.legend(handles=legend_handles, frameon=False, fontsize=9, ncol=2,
              loc="lower center", bbox_to_anchor=(0.5, 1.01))
    _style(ax)
    return _save(fig, out / "figure_17_level_correction.png")


def market_timing(out: Path) -> Path | None:
    """What one daily multiplier, shared by all equities, is worth."""
    src = out / "table_10_market_timing.csv"
    if not src.exists():
        return None
    rows = _tier_sort([r for r in _rows(src) if not r["multiplier"].startswith("None")],
                      "multiplier")
    names = [_short(r["multiplier"]) for r in rows]
    values = [float(r["vs_benchmark_pct"]) for r in rows]
    colours = [_colour(r["multiplier"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar(names, values, color=colours, width=0.6, zorder=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK_MUTED, lw=1.2, zorder=1,
               label="the 120-day trailing mean with no multiplier")
    ax.set_ylabel("Change in accuracy against the benchmark (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    ax.set_ylim(min(values) * 1.4, max(values) * 1.3)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _style(ax)
    return _save(fig, out / "figure_18_market_timing.png")


TIER_ORDER = ("Tier 1", "Tier 2", "Tier 2B", "Tier 3", "Tier 4")


def _tier_sort(rows: list[dict], field: str) -> list[dict]:
    """Tier 2B beside the tier it modifies, not at the end of the alphabet."""
    def key(r: dict) -> int:
        k = _tier_key(r[field])
        return TIER_ORDER.index(k) if k in TIER_ORDER else len(TIER_ORDER)
    return sorted(rows, key=key)


BUILDERS = (naive_benchmarks, dispersion, level_correction, market_timing)


def build_all(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    print(f"building table-driven figures in {out}")
    made = [p for builder in BUILDERS if (p := builder(out)) is not None]
    if not made:
        print("  nothing built: no result tables found")
    return made


if __name__ == "__main__":
    import sys
    for target in sys.argv[1:] or ["output"]:
        build_all(target)
