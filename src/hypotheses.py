"""The confirmatory hypothesis family, declared once.

Section 3.7 of the thesis fixes the family at four comparisons, and it was
fixed on 15 August 2026, before the run was dispatched on 16 August. Nothing
here may change in response to a result.

WHY THIS FILE EXISTS
--------------------
The family was previously spelled out in three places: the pipeline decided
which tests to run, the results table had its own map of labels to
descriptions, and the correction figure had a third. Adding H2a and H2b would
have meant editing all three and hoping they agreed. They are now one tuple,
and the pipeline, the table and the figure all read it.

WHY H2 IS TWO COMPARISONS
-------------------------
The original H2 compared Tier 3 against Tier 2 and attributed the difference
to graph construction. Those two tiers differ in three respects at once: the
correlation mask, what the attention reads, and whether memory is updated
before or after attention. No statistical procedure applied to that comparison
can separate them.

Tier 2B is Tier 2's model with the correlation mask removed and nothing else
changed, so the comparison splits cleanly:

    H2a  Tier 2  vs Tier 2B   isolates the mask
    H2b  Tier 2B vs Tier 3    isolates the attention inputs and pipeline order

The original Tier 3 against Tier 2 difference is still reported as the sum of
the two, with its interval, but carries no test of its own: it is by
construction a function of the other two, so testing it would cost power in
the correction without adding information.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class Comparison:
    """One confirmatory test: which two tiers, and what it isolates."""
    label: str          # "H1", "H2a", ...
    tier_a: int         # loss_a in the Diebold-Mariano differential
    tier_b: int
    description: str    # for the results table
    isolates: str       # what a rejection would be evidence about
    # Which test produces this comparison's p-value. "dm" is a
    # Diebold-Mariano test on the daily loss differential; "regime_dod" is
    # the regime-conditional bootstrap. July's H2 is the second kind, and
    # a family that could only hold the first is why July could not be run.
    statistic: str = "dm"


AUGUST_FAMILY: Final[tuple[Comparison, ...]] = (
    Comparison(
        label="H1", tier_a=3, tier_b=1,
        description="Tier 3 vs Tier 1",
        isolates="persistent memory and learnt attention against a static "
                 "correlation graph with neither",
    ),
    Comparison(
        label="H2a", tier_a=2, tier_b=5,
        description="Tier 2 vs Tier 2B",
        isolates="the rolling-correlation mask, with the model, the attention "
                 "inputs, the pipeline order and the hyperparameters fixed",
    ),
    Comparison(
        label="H2b", tier_a=5, tier_b=3,
        description="Tier 2B vs Tier 3",
        isolates="the attention inputs and the pipeline order jointly, with "
                 "the edge set identical on both sides",
    ),
    Comparison(
        label="H3", tier_a=3, tier_b=4,
        description="Tier 3 vs Tier 4",
        isolates="graph-structured attention against unstructured full "
                 "attention over the cross-section",
    ),
)

# The three-hypothesis family registered before the first execution. H2 here
# is the regime-conditional difference-of-differences, which Section 3.7.3
# later demoted out of the family; that demotion applies to the corrected
# execution and must not be applied retrospectively to the first, or the first
# execution gets reported under a design it was not run under.
JULY_FAMILY: Final[tuple[Comparison, ...]] = (
    Comparison(
        label="H1", tier_a=3, tier_b=1,
        description="Tier 3 vs Tier 1",
        isolates="persistent memory and learnt attention against a static "
                 "correlation graph with neither",
    ),
    Comparison(
        label="H2", tier_a=3, tier_b=2,
        description="Tier 3 vs Tier 2, regime-conditional",
        isolates="whether an existing accuracy gap widens under market stress",
        statistic="regime_dod",
    ),
    Comparison(
        label="H3", tier_a=3, tier_b=4,
        description="Tier 3 vs Tier 4",
        isolates="graph-structured attention against unstructured full "
                 "attention over the cross-section",
    ),
)

FAMILIES: Final[dict[str, tuple[Comparison, ...]]] = {
    "july": JULY_FAMILY,
    "august": AUGUST_FAMILY,
}

# Retained so that anything still importing the old name gets the family it
# always got, rather than a silent change of design.
CONFIRMATORY_FAMILY: Final[tuple[Comparison, ...]] = AUGUST_FAMILY


def family_for(name: str) -> tuple[Comparison, ...]:
    """The registered family for one execution, by config name."""
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(
            f"unknown family {name!r}; expected one of {sorted(FAMILIES)}") from None


# label -> Comparison, across both families, for the table and figure builders.
BY_LABEL: Final[dict[str, Comparison]] = {
    c.label: c for family in FAMILIES.values() for c in family}
