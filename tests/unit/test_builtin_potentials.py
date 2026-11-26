"""Tests for the built-in potentials."""

import math

import numpy as np
import pytest

from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, Translation
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)

NO_U = np.zeros(0)
Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])


def one_body(pot, x, u=NO_U, p=0, species=0):
    return pot.one_body(np.asarray(x, dtype=float), u, p, species, pot.params)


def pair(pot, dr, ui=NO_U, uj=NO_U, i=0, j=1):
    return pot.pair(np.asarray(dr, dtype=float), ui, uj, i, j, 0, 0, pot.params)


def system(n=2, ndim=2, rotation=True, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


# --------------------------------------------------------------------------- values


def test_harmonic_trap_values():
    assert one_body(HarmonicTrap(3.0), [1.0, 2.0, -2.0]) == pytest.approx(1.5 * 9.0)
    # V = k sum(x^2) / 2 with k = m omega^2
    centred = HarmonicTrap(2.0, center=[1.0, -1.0])
    assert one_body(centred, [2.0, 1.0]) == pytest.approx(1.0 * (1.0 + 4.0))
    assert one_body(centred, [1.0, -1.0]) == 0.0


def test_external_field_values():
    u = np.array([0.6, 0.0, 0.8])
    assert one_body(ExternalField(2.0), [], u) == pytest.approx(-1.6)  # V = -h u_z
    assert one_body(ExternalField(2.0, axis=X), [], u) == pytest.approx(-1.2)


def test_dipole_dipole_values_2d_positions_3d_dipoles():
    """Dipoles in a plane: dr has 2 components, dipoles 3."""
    pot = DipoleDipole(4 * np.pi)  # C/(4 pi) = 1
    assert pair(pot, [2.0, 0.0], Z, Z) == pytest.approx(1 / 8)  # (1 - 0) / r^3
    assert pair(pot, [2.0, 0.0], X, X) == pytest.approx((1 - 3) / 8)  # head to tail
    assert pair(pot, [0.0, 2.0], X, X) == pytest.approx(1 / 8)  # side by side
    # ui.uj = 0, (ui.rhat)(uj.rhat) = 1/2, r^3 = 2 sqrt 2
    assert pair(pot, [1.0, 1.0], X, Y) == pytest.approx(-1.5 / (2 * math.sqrt(2)))
    assert pair(DipoleDipole(2.0), [1.0], Z, Z) == pytest.approx(2.0 / (4 * np.pi))  # 1D


def test_dipole_dipole_fixed_axis_ignores_u():
    pot = DipoleDipole(4 * np.pi, fixed_axis=[0.0, 0.0, 2.0])
    assert pair(pot, [2.0, 0.0]) == pytest.approx(1 / 8)  # u is empty: never read
    assert pair(pot, [2.0, 0.0], X, Y) == pair(pot, [2.0, 0.0], Z, Z)
    tilted = DipoleDipole(4 * np.pi, fixed_axis=[1.0, 0.0, 0.0])
    assert pair(tilted, [2.0, 0.0]) == pytest.approx(-2 / 8)
    assert pair(tilted, [0.0, 2.0]) == pytest.approx(1 / 8)
    # with the dipoles pointing along the axis it equals the free form
    free = DipoleDipole(4 * np.pi)
    dr = np.array([0.3, -0.7])
    assert pair(tilted, dr) == pytest.approx(pair(free, dr, X, X))
    tilted.validate(system(rotation=False))  # no rotation DOF needed


def test_coupling_tensor_values(rng):
    s = rng.standard_normal((3, 3, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2  # S_ij = S_ji^T
    pot = CouplingTensor(s)
    ui, uj = Z, X
    assert pair(pot, [], ui, uj, 0, 2) == pytest.approx(ui @ s[0, 2] @ uj)
    assert pair(pot, [], uj, ui, 2, 0) == pytest.approx(ui @ s[0, 2] @ uj)
    assert one_body(pot, [], X, p=1) == pytest.approx(X @ s[1, 1] @ X)
    assert pair(pot, [], ui, uj, 0, 2) == pair(pot, [5.0], ui, uj, 0, 2)  # dr is ignored
    assert pot.terms[0].images == "included"


def test_coupling_tensor_validates_the_tensor(rng):
    s = rng.standard_normal((2, 2, 3, 3))
    with pytest.raises(ValueError, match=r"S\[i, j\] == S\[j, i\]"):
        CouplingTensor(s)
    for shape in ((2, 3, 3), (2, 3, 3, 3), (2, 2, 3, 2), (2, 2, 2, 2, 3, 3)):
        with pytest.raises(ValueError, match="shape"):
            CouplingTensor(np.zeros(shape))
    bad = np.zeros((2, 2, 3, 3))
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CouplingTensor(bad)


def test_constructors_reject_non_finite_numbers():
    for make in (HarmonicTrap, QuarticTrap, ExternalField, DipoleDipole):
        with pytest.raises(ValueError, match="finite"):
            make(np.nan)
        with pytest.raises(ValueError, match="finite"):
            make(np.inf)
        with pytest.raises(TypeError):
            make("a")  # type: ignore[arg-type]  # a wrong type is the point
    with pytest.raises(ValueError, match="center"):
        HarmonicTrap(1.0, center=[np.nan])
    with pytest.raises(ValueError, match="fixed_axis"):
        DipoleDipole(1.0, fixed_axis=[0.0, 0.0, 0.0])


# ------------------------------------------------------------------------ validators


def test_validators_reject_a_missing_dof():
    translation_only = system(rotation=False)
    rotation_only = system(ndim=0)
    for pot in (HarmonicTrap(1.0), QuarticTrap(1.0), DipoleDipole(1.0, fixed_axis=Z)):
        pot.validate(translation_only)
        with pytest.raises(ValueError, match="translation"):
            pot.validate(rotation_only)
    for pot in (ExternalField(1.0), CouplingTensor(np.zeros((2, 2, 3, 3)))):
        pot.validate(rotation_only)
        with pytest.raises(ValueError, match="rotation"):
            pot.validate(translation_only)
    with pytest.raises(ValueError, match="rotation"):
        DipoleDipole(1.0).validate(translation_only)
    DipoleDipole(1.0).validate(system())


def test_dipole_dipole_is_rejected_under_a_periodic_box():
    periodic = system(boundary=PeriodicBox(10.0))
    with pytest.raises(ValueError):
        DipoleDipole(1.0).validate(periodic)
    with pytest.raises(ValueError):
        DipoleDipole(1.0, fixed_axis=Z).validate(system(boundary=PeriodicBox(10.0), rotation=False))
    DipoleDipole(1.0).validate(system(boundary=OpenBoundary()))


def test_traps_are_rejected_under_a_periodic_dimension():
    # V(x) of the wrapped position is discontinuous at the box edge.
    for trap in (HarmonicTrap(1.0), QuarticTrap(1.0)):
        with pytest.raises(ValueError, match="periodic"):
            trap.validate(system(boundary=PeriodicBox(10.0)))
        with pytest.raises(ValueError, match="periodic"):
            trap.validate(system(boundary=PeriodicBox([10.0, math.inf])))  # one periodic dimension
        trap.validate(system(boundary=OpenBoundary()))
        trap.validate(system(boundary=None))
