"""Potentials: containers, composition, cutoffs, validation, and built-in potentials."""

import itertools
import math

import numpy as np
import pytest
from numba import njit

import pigs
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.potentials import CustomPotential, Potential
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)
from pigs.system import System

INF = float("inf")


@njit
def trap(x, u, p, species_p, params):
    return 0.5 * params[0] * np.sum(x * x)


@njit
def field(x, u, p, species_p, params):
    return -params[0] * u[2]


@njit
def spring(dr, ui, uj, i, j, species_i, species_j, params):
    return 0.5 * params[0] * np.sum(dr * dr)


@njit
def yukawa_like(dr, ui, uj, i, j, species_i, species_j, params):
    return params[0][0] / (1.0 + np.sum(dr * dr)) + params[1]


@njit
def counting_pair(dr, ui, uj, i, j, species_i, species_j, params):
    params[1] += 1.0
    return params[0]


def not_njit(*args):
    return 0.0


X = np.array([0.3, -0.4])
U = np.array([0.0, 0.6, 0.8])
NO_U = np.zeros(0)


def call_one(pot, params=None):
    return pot.one_body(X, U, 0, 0, pot.params if params is None else params)


def call_pair(pot, dr, params=None):
    return pot.pair(dr, U, U, 0, 1, 0, 0, pot.params if params is None else params)


def test_sum_composition():
    """A sum adds energies, is flat, keeps each term's params (a tuple, so reassigned params
    are seen), cutoff, images and name; a missing function evaluates to zero."""
    a = Potential(one_body=trap, pair=spring, params=np.array([2.0]), name="a", cutoff=1.5)
    b = Potential(
        one_body=field, pair=yukawa_like, params=(np.array([3.0]), 0.5), images="included"
    )
    c = Potential(one_body=trap, params=np.array([4.0]))
    total = (a + b) + c
    assert len(total.terms) == len((a + (b + c)).terms) == 3
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    assert [(t.cutoff, t.images, t.name) for t in total.terms[:2]] == [
        (1.5, "minimum", "a"),
        (INF, "included", None),
    ]
    dr = np.array([0.5, 1.5])
    assert call_one(total) == pytest.approx(call_one(a) + call_one(b) + call_one(c))
    assert call_pair(total, dr) == pytest.approx(call_pair(a, dr) + call_pair(b, dr))
    assert call_pair(c, dr) == 0.0
    assert not c.has_pair
    assert Potential().terms == ()
    assert len((Potential() + c).terms) == 1
    a.params = np.array([0.0])
    total.params = (a.params, total.params[1], total.params[2])
    assert call_one(total) == pytest.approx(call_one(b) + call_one(c))


def test_bad_arguments_raise():
    with pytest.raises(TypeError, match="not_njit"):
        Potential(one_body=not_njit)
    with pytest.raises(ValueError, match="images"):
        Potential(pair=spring, images="periodic")  # type: ignore[arg-type]  # deliberately invalid
    for cutoff in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="cutoff"):
            Potential(pair=spring, cutoff=cutoff)
    with pytest.raises(ValueError, match="cutoff"):  # a finite cutoff needs a minimum-image pair
        Potential(pair=spring, cutoff=1.0, images="included")
    with pytest.raises(ValueError, match="cutoff"):
        Potential(one_body=trap, cutoff=1.0)
    with pytest.raises(TypeError, match="not_njit"):
        CustomPotential(not_njit, trap)


def test_cutoff_gives_exact_zero_and_skips_user_function():
    pot = Potential(pair=counting_pair, params=np.array([7.0, 0.0]), cutoff=2.0)
    assert call_pair(pot, np.array([1.0, 1.0])) == 7.0
    assert call_pair(pot, np.array([2.0 - 1e-12, 0.0])) == 7.0  # just inside
    assert call_pair(pot, np.array([2.0, 0.0])) == 7.0  # on the boundary: inside
    assert pot.params[1] == 3.0
    assert call_pair(pot, np.array([2.0 + 1e-12, 0.0])) == 0.0  # just outside
    assert call_pair(pot, np.array([1.5, 1.5])) == 0.0
    assert pot.params[1] == 3.0  # the user function was not called outside r_c


def periodic(length=10.0, n=2):
    return System(n, translation=Translation(2, 1.0, PeriodicBox(length)))


def test_validate_against_the_system():
    open_system = System(2, translation=Translation(2, 1.0, OpenBoundary()))
    Potential(pair=spring).validate(open_system)
    with pytest.raises(ValueError, match="'lj'"):  # periodic: an unbounded minimum-image pair
        Potential(pair=spring, name="lj").validate(periodic())
    with pytest.raises(ValueError, match="cutoff"):
        (Potential(one_body=trap) + Potential(pair=spring)).validate(periodic())
    Potential(pair=spring, cutoff=4.9).validate(periodic(10.0))
    with pytest.raises(ValueError, match="cutoff"):  # beyond half the box
        Potential(pair=spring, cutoff=5.1).validate(periodic(10.0))
    Potential(pair=spring, images="included").validate(periodic())
    Potential(pair=spring).validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validate_calls_every_validator_and_propagates_errors():
    calls = []
    a = Potential(one_body=trap, validator=lambda s: calls.append("a"))
    b = Potential(pair=spring, cutoff=1.0, validator=lambda s: calls.append("b"))
    system = periodic()
    (a + b).validate(system)
    assert calls == ["a", "b"]

    def reject(system):
        raise ValueError("no rotation")

    with pytest.raises(ValueError, match="no rotation"):
        Potential(one_body=trap, validator=reject).validate(system)


@njit(nogil=True)
def inverse_square(dr, ui, uj, i, j, si, sj, params):
    return params[0] / np.sum(dr * dr)


def test_user_pair_division_by_zero_gives_inf_not_exception():
    """User Numba potentials use NumPy's floating-point error model so 1/r^2 at r = 0 evaluates
    to +inf rather than raising ZeroDivisionError: overlapping initial positions raise ValueError
    (non-finite initial energy), and recomputing after overlap yields +inf."""
    system = System(2, Translation(3, 0.5, OpenBoundary()))
    potential = Potential(pair=inverse_square, params=np.array([2.0]))
    with pytest.raises(ValueError, match="finite"):
        pigs.Simulation(
            system,
            potential,
            pigs.TrialWavefunction(),
            pigs.TimeGrid(1.0, 3),
            action=pigs.PrimitiveAction(),
            initial=(np.zeros((2, 3)), np.zeros((2, 0))),
            rng=1,
        )
    separated = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sim = pigs.Simulation(
        system,
        potential,
        pigs.TrialWavefunction(),
        pigs.TimeGrid(1.0, 3),
        action=pigs.PrimitiveAction(),
        initial=(separated, np.zeros((2, 0))),
        rng=1,
    )
    assert sim.path.v_slice[0] == pytest.approx(2.0)
    sim.path.x[0, 1] = 0.0
    sim.recompute_energies()
    assert sim.path.v_slice[0] == INF


# ------------------------------------------------------------------ built-in potentials

Z = np.array([0.0, 0.0, 1.0])


def _sys(n=2, ndim=2, rotation=True, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


def _slice_energy(pot, x, u=None, boundary=None):
    """Total slice energy of ``pot`` through public ``Simulation`` initialisation."""
    n, d = x.shape
    u_arr = np.zeros((n, 0)) if u is None else u
    sim = pigs.Simulation(
        _sys(n, d, u is not None, boundary),
        pot,
        pigs.TrialWavefunction(),
        pigs.TimeGrid(1.0, 3),
        action=pigs.PrimitiveAction(),
        initial=(x, u_arr),
        rng=1,
    )
    return float(sim.path.v_slice[0])


def _unit_rows(rng, n):
    u = rng.standard_normal((n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _dipole_sum(c, x, ui):
    total = 0.0
    for i, j in itertools.combinations(range(len(x)), 2):
        r = np.zeros(3)
        r[: x.shape[1]] = x[i] - x[j]
        d = np.linalg.norm(r)
        total += (ui[i] @ ui[j] - 3 * (ui[i] @ r) * (ui[j] @ r) / d**2) / d**3
    return c / (4 * np.pi) * total


def test_builtin_traps_and_field_energies(rng):
    x = rng.standard_normal((3, 2))
    assert _slice_energy(HarmonicTrap(3.0), x) == pytest.approx(1.5 * np.sum(x**2), rel=1e-12)
    centre = np.array([1.0, -1.0])
    assert _slice_energy(HarmonicTrap(2.0, center=centre), x) == pytest.approx(
        np.sum((x - centre) ** 2), rel=1e-12
    )
    x3 = rng.standard_normal((2, 3))
    assert _slice_energy(QuarticTrap(0.7), x3) == pytest.approx(0.7 * np.sum(x3**4), rel=1e-12)

    u = _unit_rows(rng, 3)
    assert _slice_energy(ExternalField(2.0), x, u) == pytest.approx(-2.0 * u[:, 2].sum(), rel=1e-12)
    axis = np.array([3.0, 0.0, 4.0]) / 5.0
    assert _slice_energy(ExternalField(2.0, axis=axis), x, u) == pytest.approx(
        -2.0 * (u @ axis).sum(), rel=1e-12
    )


def test_builtin_dipole_dipole_and_coupling_tensor_energies(rng):
    x, u = 2.0 * rng.standard_normal((3, 2)), _unit_rows(rng, 3)
    assert _slice_energy(DipoleDipole(5.0), x, u) == pytest.approx(
        _dipole_sum(5.0, x, u), rel=1e-12
    )
    line = np.array([[0.0], [2.0]])
    assert _slice_energy(DipoleDipole(4 * np.pi), line, np.array([Z, Z])) == pytest.approx(1 / 8)

    axis = np.array([1.0, 0.0, 2.0]) / np.sqrt(5.0)
    fixed = DipoleDipole(5.0, fixed_axis=axis)
    expected = _dipole_sum(5.0, x, np.tile(axis, (3, 1)))
    assert _slice_energy(fixed, x, _unit_rows(rng, 3)) == pytest.approx(expected, rel=1e-12)
    assert _slice_energy(fixed, x) == pytest.approx(expected, rel=1e-12)

    s = rng.standard_normal((3, 3, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2
    xp = rng.uniform(0.0, 5.0, (3, 2))
    want = sum(u[i] @ s[i, i] @ u[i] for i in range(3)) + sum(
        u[i] @ s[i, j] @ u[j] for i, j in itertools.combinations(range(3), 2)
    )
    pot = CouplingTensor(s)
    assert pot.terms[0].images == "included"
    assert _slice_energy(pot, xp, u) == pytest.approx(want, rel=1e-12)
    assert _slice_energy(pot, xp, u, PeriodicBox(10.0)) == pytest.approx(want, rel=1e-12)
    # Rotor-only (ndim = 0) works for CouplingTensor and ExternalField
    x0 = np.zeros((3, 0))
    assert _slice_energy(pot, x0, u) == pytest.approx(want, rel=1e-12)
    assert _slice_energy(ExternalField(2.0), x0, u) == pytest.approx(
        -2.0 * u[:, 2].sum(), rel=1e-12
    )


def test_builtin_constructors_and_validators(rng):
    for make in (HarmonicTrap, QuarticTrap, ExternalField, DipoleDipole):
        for bad in (np.nan, np.inf):
            with pytest.raises(ValueError, match="finite"):
                make(bad)
        with pytest.raises(TypeError):
            make("a")  # type: ignore[arg-type]  # deliberately wrong type
    with pytest.raises(ValueError, match="center"):
        HarmonicTrap(1.0, center=[np.nan])
    with pytest.raises(ValueError, match="fixed_axis"):
        DipoleDipole(1.0, fixed_axis=[0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match=r"S\[i, j\] == S\[j, i\]"):
        CouplingTensor(rng.standard_normal((2, 2, 3, 3)))
    for shape in ((2, 3, 3), (2, 3, 3, 3), (2, 2, 3, 2), (2, 2, 2, 2, 3, 3)):
        with pytest.raises(ValueError, match="shape"):
            CouplingTensor(np.zeros(shape))
    bad_t = np.zeros((2, 2, 3, 3))
    bad_t[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CouplingTensor(bad_t)

    t_only, r_only = _sys(rotation=False), _sys(ndim=0)
    for pot in (HarmonicTrap(1.0), QuarticTrap(1.0), DipoleDipole(1.0, fixed_axis=Z)):
        pot.validate(t_only)
        with pytest.raises(ValueError, match="translation"):
            pot.validate(r_only)
    for pot in (ExternalField(1.0), CouplingTensor(np.zeros((2, 2, 3, 3)))):
        pot.validate(r_only)
        with pytest.raises(ValueError, match="rotation"):
            pot.validate(t_only)
    with pytest.raises(ValueError, match="rotation"):
        DipoleDipole(1.0).validate(t_only)
    DipoleDipole(1.0).validate(_sys())

    # Dimension / particle-count / periodic-boundary mismatches
    with pytest.raises(ValueError, match="center"):
        HarmonicTrap(1.0, center=[0.0, 0.0, 0.0]).validate(_sys(ndim=2))
    with pytest.raises(ValueError, match="3 spatial dimensions"):
        DipoleDipole(1.0).validate(_sys(ndim=4))
    with pytest.raises(ValueError, match="particles"):
        CouplingTensor(np.zeros((2, 2, 3, 3))).validate(_sys(n=3))
    for pot in (DipoleDipole(1.0), DipoleDipole(1.0, fixed_axis=Z)):
        with pytest.raises(ValueError):
            pot.validate(_sys(boundary=PeriodicBox(10.0), rotation=(pot is not None)))
    for trap_pot in (HarmonicTrap(1.0), QuarticTrap(1.0)):
        for bnd in (PeriodicBox(10.0), PeriodicBox([10.0, math.inf])):
            with pytest.raises(ValueError, match="periodic"):
                trap_pot.validate(_sys(boundary=bnd))
        trap_pot.validate(_sys(boundary=OpenBoundary()))
