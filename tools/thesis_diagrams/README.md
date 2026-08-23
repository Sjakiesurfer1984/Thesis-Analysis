# Thesis diagrams

Six figures that are drawn rather than plotted from a result table, plus one
that is plotted but had to be rebuilt.

`style.py` holds the shared vocabulary: the tier palette the analysis pipeline
already uses and that `scripts/validate_palette.js` has checked for normal,
protanopic, deuteranopic and tritanopic vision, the box and arrow primitives,
and a canvas whose coordinates are 0 to 100 in both directions so that every
diagram is laid out on the same measure.

| script | figure | source of its facts |
|---|---|---|
| `fig_tier_comparison.py` | what separates the five tiers | the model definitions at commit 76ae398 |
| `fig_mechanism.py` | Tier 2B against Tier 3, one trading day | `tier2/model.py`, `tier3/model.py` |
| `fig_hypotheses.py` | the Holm ladder and the H2 decomposition | `output/table_05_hypothesis_tests.csv`, `table_04_forecast_accuracy.csv` |
| `fig_compute.py` | compute against the approved budget | both executions' job manifests |
| `fig_claims.py` | what the results license and what they do not | numbers reported in Chapter 6 |
| `fig_attention.py` | Tier 3's attention entropy distribution | `_attn_series/tier3_{july,august}.csv` |

Nothing here reads a model or a checkpoint. Every number is either already in
a result CSV or already in the thesis, which is what keeps these figures from
becoming a second, divergent source of truth.

## Running them

    python fig_tier_comparison.py
    python fig_mechanism.py
    python fig_claims.py
    python fig_compute.py
    python fig_hypotheses.py <results dir> <output dir>
    python fig_attention.py

`fig_attention.py` needs the Tier 3 series, which is not in the analysis
output because the analysis pipeline does not read the attention archive. It
comes from the database export, filtered to Tier 3 and to the evaluated test
days, by the exporter described in the thesis change log. The filter matters:
the archive holds Tier 2 and Tier 2B as well, they attend to different things,
and pooling them is what produced the superseded version of Table 11.
