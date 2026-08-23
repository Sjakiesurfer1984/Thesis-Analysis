"""Are all four tiers scored on exactly the same (day, company) cells?

Run this from the root of the Thesis-Analysis repository, with the same config
the real analysis uses:

    python -m tools.check_masks --config configs/production.yaml

It loads the predictions exactly the way the pipeline does, then answers one
question and prints one verdict. It writes nothing and changes nothing.

WHAT IT IS CHECKING
-------------------
`src/metrics/forecast_metrics.py` builds its mask per model:

    mask = np.isfinite(pred) & np.isfinite(targ)

so each tier's MAE is averaged over the cells that tier happens to have. If the
tiers have different NaN patterns, two daily MAEs on the same day are averaged
over different sets of companies, and the Diebold-Mariano test then subtracts
them as though they were comparable. The difference would be a difference in
sample composition rather than in accuracy.

Two levels are checked, because a NaN in ONE seed propagates: the tier matrices
the diagnostics use are `np.mean` over seeds, and the mean of anything with a
NaN in it is a NaN.

    level 1: every raw per-seed prediction array
    level 2: the seed-averaged tier matrices actually scored
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

# Make the repo root importable no matter where this is launched from, so both
# of these work:
#     python tools/check_masks.py --config configs/production.yaml
#     python -m tools.check_masks  --config configs/production.yaml
_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from src.config import load_analysis_config
    from src.data.predictions_loader import LocalPredictionsRepository
    # Imported from the pipeline on purpose: this must reproduce exactly what
    # the real run does, not a re-implementation that could drift from it.
    from src.pipeline import _tier_matrices, _reference_targets
except ModuleNotFoundError as exc:
    raise SystemExit(
        "\n"
        "WRONG REPOSITORY.\n"
        "\n"
        "This belongs in Thesis-ANALYSIS, not the training pipeline. Both repos\n"
        "have src/ and configs/, which is why this is easy to get wrong.\n"
        "\n"
        "You are in the right one if this file exists:\n"
        "    src/metrics/forecast_metrics.py\n"
        "\n"
        "You are in the training repo if this one exists instead:\n"
        "    src/models/tier1/model.py\n"
        "\n"
        f"(import that failed: {exc.name})\n"
    ) from None


def _cell_report(name: str, targets: np.ndarray,
                 arrays: dict[str, np.ndarray]) -> bool:
    common = np.isfinite(targets)
    for a in arrays.values():
        common &= np.isfinite(a)

    print(f"\n{name}")
    print("-" * 72)
    days, stocks = targets.shape
    print(f"  grid                     {days} days x {stocks} companies "
          f"= {targets.size:,} cells")
    print(f"  target finite            {int(np.isfinite(targets).sum()):,}")
    print(f"  finite for ALL of them   {int(common.sum()):,}")
    print()

    aligned = True
    for key, a in sorted(arrays.items()):
        own = np.isfinite(a) & np.isfinite(targets)
        extra = int((own & ~common).sum())
        flag = "" if extra == 0 else "   <-- SCORED ON CELLS OTHERS ARE NOT"
        print(f"  {key:<22} scored on {int(own.sum()):>10,} cells, "
              f"{extra:>7,} unique to it{flag}")
        if extra:
            aligned = False

    counts = np.vstack([(np.isfinite(a) & np.isfinite(targets)).sum(axis=1)
                        for a in arrays.values()])
    bad_days = int((counts.min(axis=0) != counts.max(axis=0)).sum())
    print(f"\n  days where they use different company counts: {bad_days} of {days}")
    return aligned and bad_days == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_analysis_config(args.config)
    repo = LocalPredictionsRepository(cfg.data_dir, cfg.job_type)

    per_tier = {}
    for tier in cfg.tiers:
        s = repo.load_tier(tier, cfg.seeds_per_tier.get(tier, []))
        if s:
            per_tier[tier] = s
    if not per_tier:
        print(f"no predictions found under {cfg.data_dir}")
        return 2

    targets = _reference_targets(per_tier)
    dates_n = targets.shape[0]

    # level 1: every raw seed, trimmed to the common day axis
    raw = {}
    for tier, series in per_tier.items():
        for s in series:
            arr = s.predictions
            if arr.shape[0] != dates_n:              # trim to the common axis
                arr = arr[-dates_n:]
            raw[f"tier{tier} seed{s.seed}"] = arr
    ok_raw = _cell_report(f"LEVEL 1.  all {len(raw)} raw per-seed arrays", targets, raw)

    # level 2: the seed-averaged matrices the diagnostics actually score
    mats = {f"tier{t}": m for t, m in _tier_matrices(per_tier).items()}
    ok_mat = _cell_report(f"LEVEL 2.  the {len(mats)} seed-averaged tier matrices",
                          targets, mats)

    print("\n" + "=" * 72)
    if ok_raw and ok_mat:
        print("VERDICT: ALIGNED.")
        print("Every tier and every seed is scored on identical cells. The per-model")
        print("mask and a shared mask give the same numbers, so the reported MAEs and")
        print("all three hypothesis tests compare accuracy, not sample composition.")
        print("\nPut this in the reproducibility section:")
        print("  All forecasters are scored on an identical set of (day, company)")
        print("  cells, verified by tools/check_masks.py.")
        return 0
    print("VERDICT: NOT ALIGNED.")
    print("At least one forecaster is scored on cells another is not. Recompute the")
    print("metrics under a mask shared across the target and every forecaster, then")
    print("re-run the tests and report the shared-mask numbers. See patch_note.md.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
