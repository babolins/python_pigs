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


def test_terms_and_missing_functions_evaluate_to_zero():
    pot = Potential(one_body=trap, pair=spring, params=np.array([2.0]), name="both")
    (term,) = pot.terms
    assert (term.cutoff, term.images, term.name) == (INF, "minimum", "both")
    assert call_one(pot) == pytest.approx(0.25)
    assert call_pair(pot, X) == pytest.approx(0.25)
    one_only = Potential(one_body=trap, params=np.array([2.0]))
    assert not one_only.has_pair
    assert call_pair(one_only, X) == 0.0
    empty = Potential()
    assert empty.terms == ()
    assert call_one(empty) == call_pair(empty, X) == 0.0
    for total in (empty + one_only, one_only + empty):
        assert len(total.terms) == 1


def test_sum_adds_energies_with_tuple_params():
    a = Potential(one_body=trap, pair=spring, params=np.array([2.0]), name="a")
    b = Potential(one_body=field, pair=yukawa_like, params=(np.array([3.0]), 0.5), name="b")
    total = a + b
    assert isinstance(total.params, tuple)
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    dr = np.array([0.5, 1.5])
    assert call_one(total) == pytest.approx(call_one(a) + call_one(b))
    assert call_pair(total, dr) == pytest.approx(call_pair(a, dr) + call_pair(b, dr))


def test_sum_of_three_is_flat_and_same_function_keeps_its_own_params():
    a, b, c = (Potential(one_body=trap, pair=spring, params=np.array([w])) for w in (1.0, 2.0, 4.0))
    for total in ((a + b) + c, a + (b + c)):
        assert len(total.terms) == 3
        assert len(total.params) == 3
        assert call_one(total) == pytest.approx(7 * 0.125)
        assert call_pair(total, X) == pytest.approx(7 * 0.125)


def test_sum_keeps_each_terms_declaration():
    a = Potential(pair=spring, params=np.array([1.0]), cutoff=1.5, name="short")
    b = Potential(pair=spring, params=np.array([1.0]), images="included", name="long")
    total = a + b
    assert [(t.cutoff, t.images, t.name) for t in total.terms] == [
        (1.5, "minimum", "short"),
        (INF, "included", "long"),
    ]


def test_sum_uses_reassigned_params():
    a = Potential(one_body=trap, params=np.array([2.0]))
    b = Potential(one_body=trap, params=np.array([2.0]))
    a.params = np.array([4.0])
    total = a + b
    assert call_one(total) == pytest.approx(0.5 + 0.25)
    total.params = (np.array([0.0]), np.array([2.0]))
    assert call_one(total) == pytest.approx(0.25)


def test_bad_arguments_raise():
    with pytest.raises(TypeError, match="not_njit"):
        Potential(one_body=not_njit)
    with pytest.raises(TypeError, match="not_njit"):
        Potential(pair=not_njit)
    for images in ("periodic", "", None, "Minimum"):
        with pytest.raises(ValueError, match="images"):
            Potential(pair=spring, images=images)  # type: ignore[arg-type]  # deliberately invalid
    for cutoff in (-1.0, 0.0, float("nan"), -INF):
        with pytest.raises(ValueError, match="cutoff"):
            Potential(pair=spring, cutoff=cutoff)
    with pytest.raises(ValueError, match="cutoff"):  # a finite cutoff needs a minimum-image pair
        Potential(pair=spring, cutoff=1.0, images="included")
    with pytest.raises(ValueError, match="cutoff"):
        Potential(one_body=trap, cutoff=1.0)
    with pytest.raises(TypeError, match="not_njit"):
        CustomPotential(not_njit, trap)
    with pytest.raises(TypeError, match="not_njit"):
        CustomPotential(trap, not_njit)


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
    Potential(one_body=trap).validate(periodic())
    Potential(pair=spring, images="included").validate(periodic())
    Potential(pair=spring).validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validate_calls_every_validator_and_propagates_errors():
    calls = []
    a = Potential(one_body=trap, validator=lambda s: calls.append(("a", s)))
    b = Potential(pair=spring, cutoff=1.0, validator=lambda s: calls.append(("b", s)))
    system = periodic()
    (a + b).validate(system)
    assert calls == [("a", system), ("b", system)]

    def reject(system):
        raise ValueError("no rotation")

    with pytest.raises(ValueError, match="no rotation"):
        Potential(one_body=trap, validator=reject).validate(system)
