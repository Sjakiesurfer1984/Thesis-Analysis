import sys, glob, re, numpy as np
root, W, H = sys.argv[1], 120, 5
def load(tier, seed):
    fs = glob.glob(f"{root}/tier{tier}/seed{seed}/checkpoint*/walkforward/predictions.npz")
    if not fs: return None
    fs.sort(key=lambda p: int(re.search(r"checkpoint(\d+)", p).group(1)))
    P, T, D = [], [], []
    for f in fs:
        z = np.load(f, allow_pickle=True)
        P.append(z["predictions"].astype(float)); T.append(z["targets"].astype(float))
        D.append(np.asarray(z["dates"]).astype("datetime64[D]"))
    o = np.argsort(np.concatenate(D))
    return np.concatenate(P)[o], np.concatenate(T)[o]
def mae(a, b):
    m = np.isfinite(a) & np.isfinite(b); return float(np.mean(np.abs(a[m]-b[m])))
def disp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    am = np.nanmean(np.where(m,a,np.nan),0); bm = np.nanmean(np.where(m,b,np.nan),0)
    k = np.isfinite(am) & np.isfinite(bm); return float(np.std(am[k])/np.std(bm[k]))
_, tg = load(1, 0)
rv = np.full_like(tg, np.nan); rv[H:] = tg[:-H]
L = np.full_like(rv, np.nan)
for t in range(rv.shape[0]):
    blk = rv[max(0,t-W+1):t+1]
    if np.isfinite(blk).any(): L[t] = np.nanmean(blk, 0)
Lbar = np.nanmean(L, 1, keepdims=True)
bench = mae(L, tg)
print(f"benchmark trailing mean ({W}d):  MAE {bench:.5f}  dispersion {disp(L,tg):.3f}")
for tier in (1,2,3,4):
    r=[];c=[];dr=[];dc=[]
    for s in (0,1,2):
        g = load(tier, s)
        if not g: continue
        p, t = g; corr = p * L / Lbar
        r.append(mae(p,t)); c.append(mae(corr,t)); dr.append(disp(p,t)); dc.append(disp(corr,t))
    if not r: continue
    print(f"tier {tier}  raw       MAE {np.mean(r):.5f}  disp {np.mean(dr):.3f}  vs bench {(bench-np.mean(r))/bench*100:+6.2f}%")
    print(f"tier {tier}  corrected MAE {np.mean(c):.5f}  disp {np.mean(dc):.3f}  vs bench {(bench-np.mean(c))/bench*100:+6.2f}%")
