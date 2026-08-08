"""Verify a downloaded results tree is COMPLETE before any analysis runs.

The failure this exists to prevent is silent, not loud: a partial download
still produces a results table, it just produces the wrong one, because the
missing seeds and checkpoints are absent rather than flagged. Run this first,
on whichever copy of the data you intend to analyse.

    python tools/verify_download.py <results_dir> --checkpoints 13 --seeds 10

It walks the tree, finds every predictions.npz, works out which
(tier, seed, checkpoint) cells exist, and reports exactly which are missing.
It also cross-checks the provenance SHA in metadata.json, and sanity-checks
each array's shape and date range.

Exit code 0 means complete and consistent, 1 means do not analyse this tree.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# tier1/seed3/checkpoint7/walkforward/predictions.npz, in any nesting order.
_TIER = re.compile(r"tier[-_]?(\d+)", re.I)
_SEED = re.compile(r"seed[-_]?(\d+)", re.I)
_CKPT = re.compile(r"checkpoint[-_]?(\d+)", re.I)


def _coords(path: Path) -> tuple[int, int, int] | None:
    """Pull (tier, seed, checkpoint) out of a path, or None if not all present."""
    s = str(path)
    tier, seed, ckpt = _TIER.search(s), _SEED.search(s), _CKPT.search(s)
    if not (tier and seed and ckpt):
        return None
    return int(tier.group(1)), int(seed.group(1)), int(ckpt.group(1))


def scan(root: Path, job_type: str) -> tuple[dict, list[Path]]:
    """Map (tier, seed, ckpt) -> predictions.npz path, for one job type."""
    found: dict[tuple[int, int, int], Path] = {}
    unplaceable: list[Path] = []
    for npz in root.rglob("predictions.npz"):
        if job_type and job_type not in str(npz):
            continue
        key = _coords(npz)
        if key is None:
            unplaceable.append(npz)
        else:
            found[key] = npz
    return found, unplaceable


def report_completeness(found: dict, tiers: list[int], seeds: int,
                        checkpoints: int) -> bool:
    print(f"\nExpected grid: tiers {tiers} x {seeds} seeds x "
          f"{checkpoints} checkpoints = {len(tiers) * seeds * checkpoints} cells")
    ok = True
    for tier in tiers:
        missing = [(s, c)
                   for s in range(seeds)
                   for c in range(checkpoints)
                   if (tier, s, c) not in found]
        have = seeds * checkpoints - len(missing)
        flag = "OK " if not missing else "BAD"
        print(f"  [{flag}] tier{tier}: {have}/{seeds * checkpoints}")
        if missing:
            ok = False
            by_seed: dict[int, list[int]] = defaultdict(list)
            for s, c in missing:
                by_seed[s].append(c)
            for s in sorted(by_seed):
                cks = by_seed[s]
                whole = " (entire seed)" if len(cks) == checkpoints else ""
                print(f"        seed{s}: missing checkpoints "
                      f"{sorted(cks)}{whole}")
    return ok


def report_provenance(root: Path) -> bool:
    shas: dict[str, int] = defaultdict(int)
    for meta in root.rglob("metadata.json"):
        try:
            with open(meta, "r", encoding="utf-8") as f:
                shas[str(json.load(f).get("git_commit", "MISSING"))] += 1
        except (json.JSONDecodeError, OSError):
            shas["UNREADABLE"] += 1
    print(f"\nProvenance ({sum(shas.values())} metadata.json files):")
    for sha, n in sorted(shas.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {sha}")
    if len(shas) == 1 and "MISSING" not in shas and "UNREADABLE" not in shas:
        print("  [OK ] single code version across the whole run")
        return True
    print("  [BAD] more than one code version, or unrecorded provenance")
    return False


def report_arrays(found: dict, sample: int) -> bool:
    """Open a sample of arrays: shapes must agree and dates must be sorted."""
    keys = sorted(found)[:sample] if sample else sorted(found)
    print(f"\nArray sanity ({len(keys)} of {len(found)} files opened):")
    widths, ok = set(), True
    spans: list[tuple[str, str]] = []
    for key in keys:
        try:
            with np.load(found[key], allow_pickle=True) as z:
                p, t = z["predictions"], z["targets"]
                d = z["dates"] if "dates" in z else None
        except (OSError, ValueError, KeyError) as exc:
            print(f"  [BAD] {found[key]}: {exc}")
            ok = False
            continue
        if p.shape != t.shape:
            print(f"  [BAD] {key}: predictions {p.shape} != targets {t.shape}")
            ok = False
        widths.add(p.shape[1])
        if d is not None:
            dd = np.asarray(d).astype("datetime64[D]")
            if not np.all(dd[1:] > dd[:-1]):
                print(f"  [BAD] {key}: dates not strictly increasing")
                ok = False
            spans.append((str(dd.min()), str(dd.max())))
    if len(widths) > 1:
        print(f"  [BAD] inconsistent stock counts across files: {sorted(widths)}")
        ok = False
    elif widths:
        print(f"  [OK ] stock count consistent: {widths.pop()}")
    if spans:
        print(f"  [OK ] date span {min(s for s, _ in spans)} "
              f"to {max(e for _, e in spans)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir")
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--checkpoints", type=int, default=13)
    ap.add_argument("--job-type", default="walkforward",
                    help="substring the path must contain; '' for all")
    ap.add_argument("--sample", type=int, default=20,
                    help="how many npz files to open; 0 opens all")
    args = ap.parse_args()

    root = Path(args.results_dir)
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 1

    found, unplaceable = scan(root, args.job_type)
    print(f"Scanned {root}")
    print(f"Found {len(found)} predictions.npz matching job type "
          f"'{args.job_type or 'any'}'")
    if unplaceable:
        print(f"[WARN] {len(unplaceable)} files whose tier/seed/checkpoint "
              f"could not be read from the path, e.g. {unplaceable[0]}")

    complete = report_completeness(found, args.tiers, args.seeds,
                                   args.checkpoints)
    provenance = report_provenance(root)
    arrays = report_arrays(found, args.sample) if found else False

    good = complete and provenance and arrays
    print("\n" + ("COMPLETE. Safe to analyse."
                  if good else
                  "INCOMPLETE OR INCONSISTENT. Do not analyse this tree."))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
