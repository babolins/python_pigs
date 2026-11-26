"""Tests for the built-in potentials."""

import itertools
import math

import numpy as np
import pytest

from helpers.harness import energy_setup
from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, TimeGrid, Translation
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)

Z = np.array([0.0, 0.0, 1.0])
GRID = TimeGrid(1.0, 3)


def system(n=2, ndim=2, rotation=True, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


# ------------------------------------------------------- values, against closed forms


def energy(pot, x, u=None, boundary=None):
    """Total slice energy of ``pot`` (its C++ plugin in the C++ ``Energy``) at ``x``, ``u``."""
    n, d = x.shape
    setup = energy_setup(system(n, d, u is not None, boundary), GRID, pot, "none")
    e_out = np.empty(n)
    u = np.zeros((n, 0)) if u is None else u
    return setup.kernels.slice_energy(x, u, setup.species, None, e_out, None)


def unit_rows(rng, n):
    u = rng.standard_normal((n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def dipole_sum(c, x, ui):
    """``C/(4 pi) sum_{i<j} (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3`` with ``u`` along rows."""
    total = 0.0
    for i, j in itertools.combinations(range(len(x)), 2):
        r = np.zeros(3)
        r[: x.shape[1]] = x[i] - x[j]
        d = np.linalg.norm(r)
        total += (ui[i] @ ui[j] - 3 * (ui[i] @ r) * (ui[j] @ r) / d**2) / d**3
    return c / (4 * np.pi) * total


def test_harmonic_trap_energy(rng):
    x = rng.standard_normal((3, 2))
    assert energy(HarmonicTrap(3.0), x) == pytest.approx(1.5 * np.sum(x**2), rel=1e-12)
    centre = np.array([1.0, -1.0])
    assert energy(HarmonicTrap(2.0, center=centre), x) == pytest.approx(
        np.sum((x - centre) ** 2), rel=1e-12
    )


def test_quartic_trap_energy(rng):
    x = rng.standard_normal((2, 3))
    assert energy(QuarticTrap(0.7), x) == pytest.approx(0.7 * np.sum(x**4), rel=1e-12)


def test_external_field_energy(rng):
    u, x = unit_rows(rng, 3), rng.standard_normal((3, 2))
    assert energy(ExternalField(2.0), x, u) == pytest.approx(-2.0 * u[:, 2].sum(), rel=1e-12)
    axis = np.array([3.0, 0.0, 4.0]) / 5.0
    assert energy(ExternalField(2.0, axis=axis), x, u) == pytest.approx(
        -2.0 * (u @ axis).sum(), rel=1e-12
    )


def test_dipole_dipole_energy_2d_positions_3d_dipoles(rng):
    x, u = 2.0 * rng.standard_normal((3, 2)), unit_rows(rng, 3)
    assert energy(DipoleDipole(5.0), x, u) == pytest.approx(dipole_sum(5.0, x, u), rel=1e-12)
    line = np.array([[0.0], [2.0]])  # 1D: dr has one component
    assert energy(DipoleDipole(4 * np.pi), line, np.array([Z, Z])) == pytest.approx(1 / 8)


def test_dipole_dipole_fixed_axis_ignores_u(rng):
    x, axis = 2.0 * rng.standard_normal((3, 2)), np.array([1.0, 0.0, 2.0]) / np.sqrt(5.0)
    fixed = DipoleDipole(5.0, fixed_axis=axis)
    expected = dipole_sum(5.0, x, np.tile(axis, (3, 1)))
    assert energy(fixed, x, unit_rows(rng, 3)) == pytest.approx(expected, rel=1e-12)
    assert energy(fixed, x) == pytest.approx(expected, rel=1e-12)  # no rotation DOF at all


def test_coupling_tensor_energy_is_independent_of_positions_and_boundary(rng):
    s = rng.standard_normal((3, 3, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2  # S_ij = S_ji^T
    x, u = rng.uniform(0.0, 5.0, (3, 2)), unit_rows(rng, 3)
    expected = sum(u[i] @ s[i, i] @ u[i] for i in range(3))
    expected += sum(u[i] @ s[i, j] @ u[j] for i, j in itertools.combinations(range(3), 2))
    pot = CouplingTensor(s)
    assert pot.terms[0].images == "included"
    assert energy(pot, x, u) == pytest.approx(expected, rel=1e-12)
    assert energy(pot, x, u, PeriodicBox(5.0)) == pytest.approx(expected, rel=1e-12)


def test_rotor_only_system_without_spatial_dimensions(rng):
    """ndim = 0 (``x`` of shape ``(n, 0)``): the built-in plugins are instantiated for zero
    dimensions, so a pair term and ``ExternalField`` give their closed forms."""
    s = rng.standard_normal((3, 3, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2
    u, x = unit_rows(rng, 3), np.zeros((3, 0))
    pair = sum(u[i] @ s[i, i] @ u[i] for i in range(3))
    pair += sum(u[i] @ s[i, j] @ u[j] for i, j in itertools.combinations(range(3), 2))
    assert energy(CouplingTensor(s), x, u) == pytest.approx(pair, rel=1e-12)
    assert energy(ExternalField(2.0), x, u) == pytest.approx(-2.0 * u[:, 2].sum(), rel=1e-12)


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
