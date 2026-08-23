"""Factory for the post-hoc diagnostics the pipeline runs.

Adding a diagnostic is one class plus one line here. The pipeline never changes,
which is the point: post-hoc analyses are the part of this codebase most likely
to grow, so they are the part that must be open for extension.
"""
from __future__ import annotations

from src.diagnostics.base import Diagnostic
from src.diagnostics.latent_graph import LatentGraphDiagnostic
from src.diagnostics.level_correction import LevelCorrectionDiagnostic
from src.diagnostics.market_timing import MarketTimingDiagnostic


def build_diagnostics() -> list[Diagnostic]:
    """Order matters only for the log; each diagnostic is independent."""
    return [
        LevelCorrectionDiagnostic(),
        MarketTimingDiagnostic(short_window=20),
        LatentGraphDiagnostic(),
    ]
