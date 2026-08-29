"""Rebuild a joined graph-statistics CSV from a bulk PostgreSQL table export.

WHY THIS EXISTS
---------------
`tools/export_graph_stats.py` produces the file Table 11 reads, by joining
`daily_statistics` to `attention_graph_meta` inside the database. That is the
right tool while the server is alive. The corrected execution was exported
differently: `db_export_aug26_76ae398/_export_manifest.json` records a dump of
five raw tables, with no join among them, so the file the diagnostic wants was
never written and the server it would have come from is gone.

Nothing is lost. Both tables are in the dump and the join is on one key. This
does locally what the exporter did remotely, and writes the same columns in the
same order, so the diagnostic cannot tell the two apart.

WHY THE FILTERS MATTER
----------------------
The export covers every instrumented tier: Tier 2, Tier 3 and Tier 2B all write
attention statistics. Table 11 is Tier 3 alone. Joining without filtering would
report three architectures as one, and the resulting entropy would be a mixture
that describes none of them.

The job type filter is the same argument. Hyperparameter sweep jobs write rows
too, and they are not the reported walk-forward evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# The column order `export_graph_stats.py` emits, which is what the diagnostic
# in `src/diagnostics/latent_graph.py` reads. Reproduced here rather than
# imported because the exporter builds it in SQL, not in Python.
META_COLUMNS: tuple[str, ...] = (
    "tier", "seed", "checkpoint_idx", "trading_day", "day_index",
    "vix_close", "regime",
)
HEADS = (0, 1, 2, 3)
PAIRS = ("01", "02", "03", "12", "13", "23")
STAT_COLUMNS: tuple[str, ...] = (
    *[f"density_head{h}" for h in HEADS],
    *[f"mean_degree_head{h}" for h in HEADS],
    *[f"max_weight_head{h}" for h in HEADS],
    *[f"entropy_head{h}" for h in HEADS],
    *[f"self_attn_head{h}" for h in HEADS],
    *[f"cross_head_{p}" for p in PAIRS],
    "memory_norm_mean", "memory_drift_mean", "update_gate_mean",
    "pred_mae", "pred_rmse", "pred_mean_residual", "pred_std_residual",
)


def join(daily_path: Path, meta_path: Path, tier: int,
         job_type: str | None) -> pd.DataFrame:
    """One row per evaluated day, seed and checkpoint, for a single tier."""
    daily = pd.read_csv(daily_path)
    meta = pd.read_csv(meta_path)

    print(f"  daily_statistics rows      {len(daily):>8,}")
    print(f"  attention_graph_meta rows  {len(meta):>8,}")
    print(f"  tiers present              {sorted(meta['tier'].unique())}")
    if "job_type" in meta.columns:
        print(f"  job types present          {sorted(meta['job_type'].unique())}")

    keep = meta[meta["tier"] == tier]
    if job_type and "job_type" in meta.columns:
        keep = keep[keep["job_type"] == job_type]
    print(f"  meta rows for tier {tier}"
          f"{' + ' + job_type if job_type else ''}: {len(keep):,}")

    merged = daily.merge(keep, left_on="meta_id", right_on="id",
                         how="inner", suffixes=("", "_meta"))
    missing = [c for c in (*META_COLUMNS, *STAT_COLUMNS) if c not in merged.columns]
    if missing:
        raise SystemExit(f"join is missing columns: {missing}")
    return merged[[*META_COLUMNS, *STAT_COLUMNS]].sort_values(
        ["seed", "checkpoint_idx", "trading_day"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daily", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--job-type", default="walkforward",
                    help="pass an empty string to keep every job type")
    args = ap.parse_args()

    df = join(args.daily, args.meta, args.tier, args.job_type or None)
    df.to_csv(args.out, index=False)
    print(f"\n  wrote {args.out}  {len(df):,} rows x {len(df.columns)} columns")
    print(f"  distinct trading days      {df['trading_day'].nunique():,}")
    print(f"  distinct seeds             {sorted(df['seed'].unique())}")


if __name__ == "__main__":
    main()
