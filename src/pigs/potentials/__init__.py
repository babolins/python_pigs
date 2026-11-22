"""User-supplied and built-in potentials. See ARCHITECTURE.md §6.5."""

from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)

__all__ = [
    "CouplingTensor",
    "CustomPotential",
    "DipoleDipole",
    "ExternalField",
    "HarmonicTrap",
    "Potential",
    "QuarticTrap",
]
