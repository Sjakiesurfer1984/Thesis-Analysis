"""Does restoring the volatility level rescue the models?

THE TEST
--------
The diagnostic showed the models predict almost the same volatility for every
stock: Tier 3's cross-sectional spread is 0.7 per cent of the truth. So the
models learned a market-level volatility signal that moves over time, and lost
the ability to say which companies are risky.

This script asks whether the temporal signal is worth anything once the missing
level is handed back. Nothing is retrained. For each day t and stock i:

    L_i(t)          = trailing mean of observed realised volatility for stock i
                      (observable at t, no future information)
    Lbar(t)         = cross-sectional mean of L at time t
    corrected_i(t)  = model_i(t) * L_i(t) / Lbar(t)

The model keeps supplying the market-level timing; the observed level supplies
the cross-sectional scale. If the corrected forecast beats the pure trailing mean,
the architecture was learning something real and the normalisation was the
binding constraint. If it does not, the models add nothing beyond a moving average
and the problem is deeper than preprocessing.

Two controls make the result interpretable:

  trailing mean       = L_i(t) alone, no model. The benchmark to beat.
  flat market timing  = Lbar(t) * L_i(t) / Lbar(t) = L_i(t), identical to the
                        trailing mean, which is why the model term is the only
                        thing that can create a difference.

Run:
    python tools/level_correction.py C:/VSCProjects/2026/Thesis/results_full
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

_TIER = re.compile(r"tier[-_]?(\d+)", re.I)
_SEED = re.compile(r"seed[-_]?(\d+)", re.I)
_CKPT = re.compile(r"checkpoint[-_]?(\d+)", re.I)
TIER_NAMES = {1: "Tier 1 static GCN", 2: "Tier 2 rolling TGN",
              3: "Tier 3 latent TGN", 4: "Tier 4 Transformer"}


def load_seed(root: Path, tier: int, seed: int, job: str = "walkforward"):
    """Stitch one tier+seed's checkpoints into continuous (T, N) arrays."""
    base = root / f"tier{tier}" / f"seed{seed}"
    files = sorted(base.glob(f"checkpoint*/{job}/predictions.npz"),
                   key=lambda p: int(_CKPT.search(str(p)).group(1)))
    if not files:
        return None
    preds, targs, dates = [], [], []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            preds.append(z["predictions"].astype(np.float64))
            targs.append(z["targets"].astype(np.float64))
            dates.append(np.asarray(z["dates"]).astype("datetime64[D]"))
    d = np.concatenate(dates)
    order = np.argsort(d)
    return (np.concatenate(preds)[order], np.concatenate(targs)[order], d[order])


def trailing_rv(targets: np.ndarray, h: int) -> np.ndarray:
    out = np.full_like(targets, np.nan)
    if targets.shape[0] > h:
        out[h:] = targets[:-h]
    return out


def trailing_level(targets: np.ndarray, h: int, window: int) -> np.ndarray:
    """Rolling mean of the observed trailing realised volatility, per stock."""
    rv = trailing_rv(targets, h)
    out = np.full_like(rv, np.nan)
    for t in range(rv.shape[0]):
        block = rv[max(0, t - window + 1):t + 1]
        if np.isfinite(block).any():
            out[t] = np.nanmean(block, axis=0)
    return out


def mae(pred: np.ndarray, targ: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(targ)
    return float(np.mean(np.abs(pred[m] - targ[m]))) if m.any() else float("nan")


def dispersion(pred: np.ndarray, targ: np.ndarray) -> float:
    """Cross-sectional spread of per-stock mean forecast, over the truth's."""
    m = np.isfinite(pred) & np.isfinite(targ)
    p = np.where(m, pred, np.nan); t = np.where(m, targ, np.nan)
    pm, tm = np.nanmean(p, axis=0), np.nanmean(t, axis=0)
    ok = np.isfinite(pm) & np.isfinite(tm)
    return float(np.std(pm[ok]) / np.std(tm[ok]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--window", type=int, default=120,
                    help="lookback for the level estimate and the benchmark")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    root = Path(args.results_dir)
    h, W = args.horizon, args.window

    ref = None
    for tier in (1, 2, 3, 4):
        ref = load_seed(root, tier, args.seeds[0])
        if ref:
            break
    if ref is None:
        print(f"no predictions under {root}")
        return 1
    _, targets, _ = ref

    L = trailing_level(targets, h, W)
    Lbar = np.nanmean(L, axis=1, keepdims=True)

    bench_mae = mae(L, targets)
    print(f"level window = {W} days, horizon = {h}, seeds = {args.seeds}\n")
    print(f"{'forecaster':26s}{'MAE':>10}{'dispersion':>12}{'vs bench':>10}")
    print(f"{'Trailing mean (benchmark)':26s}{bench_mae:10.5f}"
          f"{dispersion(L, targets):12.3f}{'--':>10}")

    for tier in (1, 2, 3, 4):
        raw, cor, disp_raw, disp_cor = [], [], [], []
        for seed in args.seeds:
            got = load_seed(root, tier, seed)
            if not got:
                continue
            pred, targ, _ = got
            corrected = pred * L / Lbar
            raw.append(mae(pred, targ)); cor.append(mae(corrected, targ))
            disp_raw.append(dispersion(pred, targ))
            disp_cor.append(dispersion(corrected, targ))
        if not raw:
            continue
        name = TIER_NAMES.get(tier, f"tier{tier}")
        print(f"{name + ' raw':26s}{np.mean(raw):10.5f}{np.mean(disp_raw):12.3f}"
              f"{(bench_mae - np.mean(raw)) / bench_mae * 100:+9.2f}%")
        print(f"{name + ' level-corrected':26s}{np.mean(cor):10.5f}"
              f"{np.mean(disp_cor):12.3f}"
              f"{(bench_mae - np.mean(cor)) / bench_mae * 100:+9.2f}%")

    print("\nPositive 'vs bench' means the forecaster beats the trailing mean.")
    print("If level-corrected rows turn positive, the models' temporal signal is")
    print("real and the input normalisation was what held them back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
