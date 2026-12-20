"""FoldGuard: CPU-only preflight validator and regression diff harness for bio-AI models."""

from foldguard.models import DiffMetric, Finding, FoldGuardUsageError, Report, Severity

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DiffMetric",
    "Finding",
    "FoldGuardUsageError",
    "Report",
    "Severity",
]
