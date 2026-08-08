"""Generate a small synthetic thesis_data tree + VIX CSV to smoke-test the
pipeline wiring end to end (loader -> metrics -> tests -> plots -> tables).

Not part of the analysis; a test fixture only. Tier 3 is made deliberately
better in high-VIX windows so H2 has something to detect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("synthetic_data")
N_STOCKS = 20
CKPTS = 4          # 4 checkpoints x 60 days = 240 test days
DAYS = 60
SEEDS = [0, 1, 2]
rng = np.random.default_rng(42)

start = pd.Timestamp("2022-01-03")
bdays = pd.bdate_range(start, periods=CKPTS * DAYS)
tickers = np.array([f"S{i:02d}" for i in range(N_STOCKS)], dtype="<U10")

# A synthetic VIX with a calm start, a spike in the middle, calm end.
vix_days = pd.bdate_range("2015-01-01", periods=3000)
base = 16 + 4 * np.sin(np.arange(vix_days.size) / 120)
base[1400:1500] += 25  # a stress spike that overlaps the test window region
vix = pd.Series(base + rng.normal(0, 1, vix_days.size), index=vix_days)
Path("synthetic_vix.csv").write_text(
    "DATE,VIXCLS\n" + "\n".join(f"{d.date()},{v:.2f}" for d, v in vix.items()))

# Tier "skill": lower error is better. Tier 3 best, and extra-good in stress.
tier_noise = {1: 0.020, 2: 0.016, 3: 0.014, 4: 0.015}

for tier in (1, 2, 3, 4):
    for seed in SEEDS:
        for c in range(CKPTS):
            d = bdays[c * DAYS:(c + 1) * DAYS]
            truth = np.abs(rng.normal(0.03, 0.015, (DAYS, N_STOCKS))).astype("float32")
            noise = tier_noise[tier]
            # Tier 3 halves its error on the middle (stress) checkpoints.
            if tier == 3 and c in (1, 2):
                noise *= 0.5
            pred = (truth + rng.normal(0, noise, truth.shape)).astype("float32")
            pred = np.clip(pred, 1e-4, None)
            out = ROOT / f"tier{tier}" / f"seed{seed}" / f"checkpoint{c}" / "walkforward"
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "predictions.npz",
                     predictions=pred, targets=truth,
                     tickers=tickers,
                     dates=np.array([str(x.date()) for x in d], dtype="<U10"))

print("synthetic tree written to", ROOT.resolve())
