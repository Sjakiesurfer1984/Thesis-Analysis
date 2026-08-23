import sys, glob, re, numpy as np
root, H = sys.argv[1], 5
def load(tier, seed):
    fs = glob.glob(f"{root}/tier{tier}/seed{seed}/checkpoint*/walkforward/predictions.npz")
    if not fs: return None
    fs.sort(key=lambda p: int(re.search(r"checkpoint(\d+)", p).group(1)))
    P,T,D=[],[],[]
    for f in fs:
        z=np.load(f,allow_pickle=True)
        P.append(z["predictions"].astype(float)); T.append(z["targets"].astype(float))
        D.append(np.asarray(z["dates"]).astype("datetime64[D]"))
    o=np.argsort(np.concatenate(D)); return np.concatenate(P)[o], np.concatenate(T)[o]
def roll(rv,w):
    o=np.full_like(rv,np.nan)
    for t in range(rv.shape[0]):
        b=rv[max(0,t-w+1):t+1]
        if np.isfinite(b).any(): o[t]=np.nanmean(b,0)
    return o
def mae(a,b):
    m=np.isfinite(a)&np.isfinite(b); return float(np.mean(np.abs(a[m]-b[m])))
_,tg = load(1,0)
rv=np.full_like(tg,np.nan); rv[H:]=tg[:-H]
L120=roll(rv,120); L20=roll(rv,20)
Lbar=np.nanmean(L120,1,keepdims=True); Lbar20=np.nanmean(L20,1,keepdims=True)
base=mae(L120,tg)
print(f"A  benchmark, multiplier = 1                 MAE {base:.5f}   +0.00%")
naive=L120*(Lbar20/Lbar)
print(f"B  naive market timing (20d/120d mkt ratio)  MAE {mae(naive,tg):.5f}  {(base-mae(naive,tg))/base*100:+6.2f}%")
for tier in (1,2,3,4):
    vals=[]
    for s in (0,1,2):
        g=load(tier,s)
        if not g: continue
        p,t=g
        m=np.nanmean(p,1,keepdims=True)
        vals.append(mae(L120*(m/Lbar), t))
    if vals:
        v=np.mean(vals)
        print(f"C  model market timing, tier {tier}              MAE {v:.5f}  {(base-v)/base*100:+6.2f}%")
