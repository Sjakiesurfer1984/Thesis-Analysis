"""Export Tier 3's latent-graph statistics from PostgreSQL to CSV.

RUN THIS BEFORE THE DATABASE IS TORN DOWN.

The attention statistics behind Table 11 live only in the experiment's
PostgreSQL instance, in ``daily_statistics`` joined to ``attention_graph_meta``.
They are not in blob storage. Once the server is deleted they are gone, and
Section 6.7 becomes unreproducible.

Usage (credentials come from the environment, never from the command line, so
they do not land in your shell history):

    $env:PGHOST     = "<server>.postgres.database.azure.com"
    $env:PGUSER     = "<user>"
    $env:PGPASSWORD = "<password>"
    $env:PGDATABASE = "thesis"
    python tools/export_graph_stats.py --out graph_stats_tier3.csv

Then point the analysis config at it:

    graph_stats_csv: graph_stats_tier3.csv

If neither psycopg nor psycopg2 is installed, run the equivalent with psql:

    psql -c "\\copy (SELECT ...) TO 'graph_stats_tier3.csv' CSV HEADER"

and pass --print-sql to get the exact statement.
"""
from __future__ import annotations

import argparse
import os
import sys

SQL = """
SELECT m.tier, m.seed, m.checkpoint_idx, m.trading_day, m.day_index,
       m.vix_close, m.regime,
       d.density_head0, d.density_head1, d.density_head2, d.density_head3,
       d.mean_degree_head0, d.mean_degree_head1, d.mean_degree_head2,
       d.mean_degree_head3,
       d.max_weight_head0, d.max_weight_head1, d.max_weight_head2,
       d.max_weight_head3,
       d.entropy_head0, d.entropy_head1, d.entropy_head2, d.entropy_head3,
       d.self_attn_head0, d.self_attn_head1, d.self_attn_head2,
       d.self_attn_head3,
       d.cross_head_01, d.cross_head_02, d.cross_head_03,
       d.cross_head_12, d.cross_head_13, d.cross_head_23,
       d.memory_norm_mean, d.memory_drift_mean, d.update_gate_mean,
       d.pred_mae, d.pred_rmse, d.pred_mean_residual, d.pred_std_residual
FROM daily_statistics d
JOIN attention_graph_meta m ON m.id = d.meta_id
WHERE m.tier = %(tier)s AND m.job_type = %(job_type)s
ORDER BY m.seed, m.checkpoint_idx, m.trading_day
"""


def _connect():
    """Prefer psycopg 3, fall back to psycopg2. Connection details come from
    the standard PG* environment variables."""
    try:
        import psycopg
        return psycopg.connect()
    except ImportError:
        pass
    try:
        import psycopg2
        return psycopg2.connect()
    except ImportError:
        sys.exit("neither psycopg nor psycopg2 is installed. "
                 "pip install 'psycopg[binary]', or use --print-sql with psql.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="graph_stats_tier3.csv")
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--job-type", default="walkforward")
    ap.add_argument("--print-sql", action="store_true",
                    help="print the SELECT and exit, for use with psql \\copy")
    args = ap.parse_args()

    if args.print_sql:
        print(SQL.replace("%(tier)s", str(args.tier))
                 .replace("%(job_type)s", f"'{args.job_type}'"))
        return 0

    if not os.environ.get("PGHOST"):
        sys.exit("PGHOST is not set. See the module docstring.")

    import csv
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(SQL, {"tier": args.tier, "job_type": args.job_type})
            headers = [c[0] for c in cur.description]
            rows = cur.fetchall()
    finally:
        conn.close()

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    print(f"wrote {len(rows)} rows to {args.out}")
    if not rows:
        print("WARNING: zero rows. Check --tier and --job-type.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
