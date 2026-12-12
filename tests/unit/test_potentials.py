"""The potential containers: composition, argument checks, cutoff, system validation."""

import numpy as np
import pytest
from numba import njit

from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.potentials import CustomPotential, Potential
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
    assert call_pair(pot, np.array([2.0, 0.0])) == 7.0  # on the boundary: inside
    assert pot.params[1] == 2.0
    assert call_pair(pot, np.array([1.5, 1.5])) == 0.0
    assert pot.params[1] == 2.0  # the user function was not called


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
    import pigs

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
