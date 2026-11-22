"""Degrees of freedom. Each DOF supplies the same kernel bundle (:class:`DOFKernels`), so
every move is written once and works for all DOFs. See ARCHITECTURE.md §6.1."""

from pigs.dof.base import DegreeOfFreedom, DOFKernels
from pigs.dof.linear_rotor import LinearRotor
from pigs.dof.translation import Translation

__all__ = ["DOFKernels", "DegreeOfFreedom", "LinearRotor", "Translation"]
