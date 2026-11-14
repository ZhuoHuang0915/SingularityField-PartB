"""Finite-element analysis modules used by the optimizer."""

from .fe import FE
from .anisotropic_fe import (
    AnisotropicFE,
    aggregate_singularity_resin_failure,
    compute_von_mises_isotropic_failure_index,
    resin_von_mises_strength,
)
__all__ = [
    "FE",
    "AnisotropicFE",
    "aggregate_singularity_resin_failure",
    "compute_von_mises_isotropic_failure_index",
    "resin_von_mises_strength",
]
