"""Holm-Bonferroni correction across H1, H2, H3 (family-wise error at alpha).

Ranks the p-values ascending, tests the k-th smallest against alpha/(m-k),
and once one test fails every larger p-value fails too. Strictly more
powerful than plain Bonferroni with the same family-wise guarantee.

Reference: Holm, S. (1979). Scandinavian Journal of Statistics, 6(2), 65-70.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorrectedResult:
    label: str
    raw_p_value: float
    adjusted_threshold: float
    reject: bool


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> list[CorrectedResult]:
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    results: list[CorrectedResult] = []
    still_rejecting = True
    for rank, (label, p) in enumerate(ordered):
        threshold = alpha / (m - rank)
        reject = still_rejecting and (p < threshold)
        if not reject:
            still_rejecting = False
        results.append(CorrectedResult(label, p, threshold, reject))
    return results
