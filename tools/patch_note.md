# The one-line fix, if the check comes back NOT ALIGNED

`src/metrics/forecast_metrics.py` currently derives the mask inside every
metric, per model:

```python
def _finite_mask(pred, targ):
    return np.isfinite(pred) & np.isfinite(targ)
```

That is correct for scoring one model on its own. It is wrong for comparing
two, because each ends up averaged over a different set of cells.

Fix: compute the mask ONCE, across the target and every model in the
comparison set, and pass it in.

```python
def shared_mask(targets, preds):
    m = np.isfinite(targets)
    for arr in preds.values():
        m &= np.isfinite(arr)
    return m

def daily_mae(pred, targ, mask=None):
    mask = _finite_mask(pred, targ) if mask is None else mask
    return np.nanmean(np.where(mask, np.abs(pred - targ), np.nan), axis=1)
```

Then in the pipeline, build the mask once before scoring anything and hand
the same array to every tier and every benchmark. The default keeps existing
single-model behaviour, so nothing else changes.

## The sentence for the reproducibility section

> All models and benchmarks are scored on an identical set of (day, company)
> cells. The mask is the intersection of finite target values and finite
> predictions across every forecaster in the comparison set, computed once and
> shared, so that pairwise tests compare accuracy rather than sample
> composition.
