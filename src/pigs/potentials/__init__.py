"""User-supplied and built-in potentials. See ARCHITECTURE.md §6.5."""

from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.lattice_sums import dipolar_coupling_tensor, dipolar_lattice_sum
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
    "dipolar_coupling_tensor",
    "dipolar_lattice_sum",
]
