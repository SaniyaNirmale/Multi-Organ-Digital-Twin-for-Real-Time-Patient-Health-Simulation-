"""
src/__init__.py
---------------
Package initialiser — exposes the primary public API of each submodule
for convenient top-level imports.

Usage:
    from src import calculate_egfr, assess_liver_injury, assess_cardiac_injury
    from src import compute_organ_health
"""

from .egfr_calculator import calculate_egfr
from .liver_scoring import assess_liver_injury
from .cardiac_scoring import assess_cardiac_injury
from .organ_health_engine import compute_organ_health

__all__ = [
    "calculate_egfr",
    "assess_liver_injury",
    "assess_cardiac_injury",
    "compute_organ_health",
]
