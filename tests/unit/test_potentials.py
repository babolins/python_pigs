"""Tests for the potential containers and composition."""

import numpy as np
import pytest
from numba import njit

from helpers.harness import no_new_compilation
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


def test_one_body_only():
    pot = Potential(one_body=trap, params=np.array([2.0]))
    assert pot.has_one_body
    assert not pot.has_pair
    assert call_one(pot) == pytest.approx(0.25)
    assert call_pair(pot, X) == 0.0


def test_pair_only():
    pot = Potential(pair=spring, params=np.array([2.0]))
    assert pot.has_pair
    assert not pot.has_one_body
    assert call_pair(pot, X) == pytest.approx(0.25)
    assert call_one(pot) == 0.0


def test_both_terms_and_terms_tuple():
    params = np.array([2.0])
    pot = Potential(one_body=trap, pair=spring, params=params, name="both")
    assert pot.has_one_body
    assert pot.has_pair
    assert pot.name == "both"
    assert pot.params is params
    (term,) = pot.terms
    assert term.one_body is trap
    assert term.pair is spring
    assert (term.cutoff, term.images, term.name) == (INF, "minimum", "both")
    assert call_one(pot) == pytest.approx(0.25)
    assert call_pair(pot, X) == pytest.approx(0.25)


def test_empty_potential_is_zero():
    pot = Potential()
    assert pot.terms == ()
    assert not pot.has_one_body
    assert not pot.has_pair
    assert pot.params is None
    assert call_one(pot) == 0.0
    assert call_pair(pot, X) == 0.0
    system = System(2, translation=Translation(2, 1.0, PeriodicBox(4.0)))
    pot.validate(system)


def test_empty_plus_potential_is_the_potential():
    a = Potential(one_body=trap, params=np.array([2.0]))
    for total in (Potential() + a, a + Potential()):
        assert len(total.terms) == 1
        assert call_one(total) == pytest.approx(0.25)


def test_sum_adds_energies_with_tuple_params():
    a = Potential(one_body=trap, pair=spring, params=np.array([2.0]), name="a")
    b = Potential(one_body=field, pair=yukawa_like, params=(np.array([3.0]), 0.5), name="b")
    total = a + b
    assert isinstance(total.params, tuple)
    assert len(total.params) == 2
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    dr = np.array([0.5, 1.5])
    assert call_one(total) == pytest.approx(call_one(a) + call_one(b))
    assert call_pair(total, dr) == pytest.approx(call_pair(a, dr) + call_pair(b, dr))
    assert total.has_one_body
    assert total.has_pair


def test_sum_where_terms_lack_functions():
    a = Potential(one_body=trap, params=np.array([2.0]))
    b = Potential(pair=spring, params=np.array([4.0]))
    total = a + b
    assert call_one(total) == pytest.approx(call_one(a))
    assert call_pair(total, X) == pytest.approx(call_pair(b, X))


def test_sum_of_three_is_flat_and_associative():
    a = Potential(one_body=trap, pair=spring, params=np.array([1.0]))
    b = Potential(one_body=trap, pair=spring, params=np.array([2.0]))
    c = Potential(one_body=trap, pair=spring, params=np.array([4.0]))
    left, right = (a + b) + c, a + (b + c)
    for total in (left, right):
        assert len(total.terms) == 3
        assert len(total.params) == 3
        assert call_one(total) == pytest.approx(7 * 0.125)
        assert call_pair(total, X) == pytest.approx(7 * 0.125)


def test_same_function_twice_gets_its_own_params():
    a = Potential(pair=spring, params=np.array([1.0]))
    total = a + Potential(pair=spring, params=np.array([10.0]))
    assert call_pair(total, X) == pytest.approx(11 * 0.125)


def test_sum_keeps_each_terms_declaration():
    a = Potential(pair=spring, params=np.array([1.0]), cutoff=1.5, name="short")
    b = Potential(pair=spring, params=np.array([1.0]), images="included", name="long")
    total = a + b
    assert [(t.cutoff, t.images, t.name) for t in total.terms] == [
        (1.5, "minimum", "short"),
        (INF, "included", "long"),
    ]
    assert total.name is None


def test_sum_uses_reassigned_params():
    a = Potential(one_body=trap, params=np.array([2.0]))
    b = Potential(one_body=trap, params=np.array([2.0]))
    a.params = np.array([4.0])
    assert call_one(a + b) == pytest.approx(0.5 + 0.25)
    total = a + b
    total.params = (np.array([0.0]), np.array([2.0]))
    assert call_one(total) == pytest.approx(0.25)
    # params rule changed: assigning to `total` copies into a's and b's own buffers, so a is now 0
    assert call_one(total + a) == pytest.approx(0.25 + 0.0)


def test_add_non_potential_raises():
    a = Potential(one_body=trap, params=np.array([2.0]))
    custom = CustomPotential(trap, trap)
    with pytest.raises(TypeError):
        a + custom  # type: ignore[operator]  # the error is the point
    with pytest.raises(TypeError):
        a + 1.0  # type: ignore[operator]  # the error is the point
    with pytest.raises(TypeError):
        custom + a  # type: ignore[operator]  # the error is the point


@pytest.mark.parametrize("kwargs", [{"one_body": not_njit}, {"pair": not_njit}])
def test_non_dispatcher_raises_naming_function(kwargs):
    with pytest.raises(TypeError, match="not_njit"):
        Potential(**kwargs)


@pytest.mark.parametrize("images", ["periodic", "", None, "Minimum"])
def test_bad_images_raises(images):
    with pytest.raises(ValueError, match="images"):
        Potential(pair=spring, images=images)


@pytest.mark.parametrize("cutoff", [-1.0, 0.0, float("nan"), -INF])
def test_bad_cutoff_raises(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        Potential(pair=spring, cutoff=cutoff)


def test_arguments_checked_without_functions():
    """Edge case: the argument checks also apply to a potential with no terms."""
    with pytest.raises(ValueError, match="cutoff"):
        Potential(cutoff=-1.0)
    with pytest.raises(ValueError, match="images"):
        Potential(images="bogus")  # type: ignore[arg-type]  # deliberately invalid


def test_finite_cutoff_needs_minimum_image_pair():
    with pytest.raises(ValueError, match="cutoff"):
        Potential(pair=spring, cutoff=1.0, images="included")
    with pytest.raises(ValueError, match="cutoff"):
        Potential(one_body=trap, cutoff=1.0)
    Potential(pair=spring, cutoff=1.0)


def test_params_change_without_recompile():
    pot = Potential(one_body=trap, pair=spring, params=np.array([2.0]))
    total = pot + Potential(pair=yukawa_like, params=(np.array([1.0]), 0.5), cutoff=3.0)
    for p in (pot, total):
        call_one(p)
        call_pair(p, X)
    with no_new_compilation(pot.one_body, pot.pair, total.one_body, total.pair):
        pot.params = np.array([5.0])
        assert call_one(pot) == pytest.approx(0.625)
        assert call_pair(pot, X) == pytest.approx(0.625)
        total.params = (np.array([1.0]), (np.array([2.0]), 0.0))
        assert call_pair(total, X) == pytest.approx(0.125 + 2.0 / 1.25)
        call_one(total)


def test_combined_kernels_callable_from_njit():
    pot = Potential(one_body=trap, pair=spring, params=np.array([2.0])) + Potential(
        one_body=field, params=np.array([1.0])
    )
    one_body, pair = pot.one_body, pot.pair

    @njit
    def total(x, u, params):
        return one_body(x, u, 0, 0, params) + pair(x, u, u, 0, 1, 0, 0, params)

    assert total(X, U, pot.params) == pytest.approx(0.25 - 0.8 + 0.25)


def test_cutoff_gives_exact_zero_and_skips_user_function():
    params = (np.array([7.0, 0.0]), np.array([1.0]))
    pot = Potential(pair=counting_pair, params=params[0], cutoff=2.0)
    inside = np.array([1.0, 1.0])
    on_boundary = np.array([2.0, 0.0])
    outside = np.array([1.5, 1.5])
    assert call_pair(pot, inside) == 7.0
    assert call_pair(pot, on_boundary) == 7.0
    assert pot.params[1] == 2.0
    assert call_pair(pot, outside) == 0.0
    assert call_pair(pot, np.array([-2.0, 0.1])) == 0.0
    assert pot.params[1] == 2.0

    total = pot + Potential(pair=spring, params=params[1])
    assert call_pair(total, outside) == pytest.approx(0.5 * 4.5)
    assert total.params[0][1] == 2.0
    assert call_pair(total, inside) == pytest.approx(7.0 + 1.0)
    assert total.params[0][1] == 3.0


def test_unbounded_term_is_never_cut():
    pot = Potential(pair=spring, params=np.array([2.0]))
    assert call_pair(pot, np.array([1e6])) == pytest.approx(1e12)


def periodic(length=10.0, n=2):
    return System(n, translation=Translation(2, 1.0, PeriodicBox(length)))


def test_validate_open_box_accepts_anything():
    system = System(2, translation=Translation(2, 1.0, OpenBoundary()))
    Potential(pair=spring).validate(system)
    Potential(pair=spring, cutoff=1e9).validate(system)
    Potential(pair=spring, images="included").validate(system)


def test_validate_periodic_rejects_unbounded_minimum_image_pair():
    with pytest.raises(ValueError, match="'lj'"):
        Potential(pair=spring, name="lj").validate(periodic())
    with pytest.raises(ValueError, match="cutoff"):
        (Potential(one_body=trap) + Potential(pair=spring)).validate(periodic())


def test_validate_periodic_cutoff_limit():
    system = periodic(10.0)
    Potential(pair=spring, cutoff=5.0).validate(system)
    Potential(pair=spring, cutoff=4.9).validate(system)
    with pytest.raises(ValueError, match="cutoff"):
        Potential(pair=spring, cutoff=5.1).validate(system)


def test_validate_periodic_ignores_one_body_and_included_images():
    system = periodic()
    Potential(one_body=trap).validate(system)
    Potential(pair=spring, images="included").validate(system)
    short = Potential(pair=spring, cutoff=2.0)
    short.validate(system)
    (short + Potential(pair=spring, images="included")).validate(system)


def test_validate_rotation_only_system_has_no_cutoff_limit():
    Potential(pair=spring).validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validate_calls_every_validator():
    calls = []
    a = Potential(one_body=trap, validator=lambda s: calls.append(("a", s)))
    b = Potential(pair=spring, cutoff=1.0, validator=lambda s: calls.append(("b", s)))
    system = periodic()
    (a + b).validate(system)
    assert calls == [("a", system), ("b", system)]


def test_validate_propagates_validator_error():
    def reject(system):
        raise ValueError("no rotation")

    with pytest.raises(ValueError, match="no rotation"):
        Potential(one_body=trap, validator=reject).validate(periodic())


def test_custom_potential_container():
    @njit
    def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):
        return 0.0

    @njit
    def slice_energy(x_s, u_s, species, params, e_out):
        return 0.0

    params = np.array([1.0])
    custom = CustomPotential(particle_energy, slice_energy, params=params, name="c")
    assert custom.particle_energy is particle_energy
    assert custom.slice_energy is slice_energy
    assert custom.params is params
    assert custom.name == "c"
    assert CustomPotential(particle_energy, slice_energy).params is None
    custom.validate(periodic())


def test_custom_potential_rejects_non_dispatchers():
    with pytest.raises(TypeError, match="not_njit"):
        CustomPotential(not_njit, trap)
    with pytest.raises(TypeError, match="not_njit"):
        CustomPotential(trap, not_njit)
