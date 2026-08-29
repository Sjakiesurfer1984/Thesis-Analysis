"""Reduce a joined graph-statistics CSV to the one column the entropy figure reads.

`fig_attention.py` draws the distribution of Tier 3's daily mean attention
entropy, one record per evaluated day per seed. Its input is deliberately thin:
a single `entropy` column, already averaged over the four heads, so the figure
cannot silently re-derive the statistic a different way from the one Table 11
reports.

Both executions are written, because the figure draws them together and the
agreement between them is part of what it shows.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HEAD_COLUMNS = [f"entropy_head{h}" for h in range(4)]


def series(graph_stats: Path) -> pd.DataFrame:
    """Mean entropy across the four attention heads, one row per record."""
    df = pd.read_csv(graph_stats)
    missing = [c for c in HEAD_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{graph_stats} is missing {missing}")
    return pd.DataFrame({"entropy": df[HEAD_COLUMNS].mean(axis=1)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph-stats", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = series(args.graph_stats)
    df.to_csv(args.out, index=False)
    print(f"  wrote {args.out}  {len(df):,} records  "
          f"mean entropy {df['entropy'].mean():.4f}")


if __name__ == "__main__":
    main()
