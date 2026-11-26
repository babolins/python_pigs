"""Degrees of freedom: configuration objects (dimension, kinetic constants, boundary) for
the C++ engine's DOF kernels."""

from pigs.dof.base import DegreeOfFreedom
from pigs.dof.linear_rotor import LinearRotor
from pigs.dof.translation import Translation

__all__ = ["DegreeOfFreedom", "LinearRotor", "Translation"]
