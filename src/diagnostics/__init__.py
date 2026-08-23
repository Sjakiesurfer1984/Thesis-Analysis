"""Post-hoc diagnostics (thesis Section 4.6, results Sections 6.5 to 6.7)."""
from src.diagnostics.base import (
    Diagnostic, DiagnosticContext, DiagnosticResult,
)
from src.diagnostics.registry import build_diagnostics

__all__ = ["Diagnostic", "DiagnosticContext", "DiagnosticResult",
           "build_diagnostics"]
