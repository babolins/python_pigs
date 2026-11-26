"""Per-term params ownership (spec B2 section 4).

Every potential / trial owns its params: ``None``, a float64 array of any shape, or a
tuple of such arrays. Assignment copies into the existing buffers (so a built
``Simulation`` and the exported plugins, which alias them, see every change), and
``+`` / ``*`` share the terms' buffers.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import SharedSimulation

# ------------------------------------------------------------------ dummy kernels
# Never called: only their type (numba dispatchers) matters for these constructors.


@njit
def _one_body(x, u, p, species_p, params):
    return 0.0


@njit
def _one_body_derivs(x, u, p, species_p, params, grad_x, grad_u):
    return 0.0, 0.0


@njit
def _particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):
    return 0.0


@njit
def _slice_energy(x_s, u_s, species, params, e_out):
    return 0.0


@njit
def _log_ratio(x_end, u_end, p, xp, up, species, params, work):
    return 0.0


@njit
def _kinetic_local(x_end, u_end, lam, b, species, params):
    return 0.0


def _potential(params: Any = None) -> Any:
    return pigs.Potential(one_body=_one_body, params=params)


def _trial(params: Any = None) -> Any:
    return pigs.TrialWavefunction(
        one_body=_one_body, one_body_derivs=_one_body_derivs, params=params
    )


def _custom_potential(params: Any = None) -> Any:
    return pigs.CustomPotential(_particle_energy, _slice_energy, params=params)


def _custom_trial(params: Any = None) -> Any:
    return pigs.CustomTrial(_log_ratio, _kinetic_local, params=params)


MAKERS: list[Callable[..., Any]] = [_potential, _trial, _custom_potential, _custom_trial]
ids = ["Potential", "TrialWavefunction", "CustomPotential", "CustomTrial"]
every_kind = pytest.mark.parametrize("make", MAKERS, ids=ids)
composable = pytest.mark.parametrize("make", MAKERS[:2], ids=ids[:2])


def _compose(a: Any, b: Any) -> Any:
    return a + b if isinstance(a, pigs.Potential) else a * b


# ------------------------------------------------------------------ accepted forms


@every_kind
def test_accepted_forms_are_converted_to_float64_arrays(make):
    assert make(None).params is None
    a = np.arange(6.0).reshape(2, 3)
    assert make(a).params is a  # no copy
    forms: list[Any] = [
        2.5,
        3,
        [1.0, 2.0],
        [[1, 2], [3, 4]],
        np.array([1, 2]),
        np.array([1.5], dtype=np.float32),
    ]
    for given in forms:
        p = make(given).params
        assert isinstance(p, np.ndarray) and p.dtype == np.float64
        np.testing.assert_array_equal(p, np.asarray(given, dtype=np.float64))
    t = np.array([1.0, 2.0])
    p = make((t, [3, 4, 5], 6)).params
    assert isinstance(p, tuple) and len(p) == 3
    assert p[0] is t
    assert all(isinstance(q, np.ndarray) and q.dtype == np.float64 for q in p)
    np.testing.assert_array_equal(p[1], [3.0, 4.0, 5.0])


@every_kind
def test_other_forms_raise_type_error_naming_the_accepted_forms(make):
    for bad in ({"k": 1.0}, ((1.0, 2.0), (3.0,)), (np.ones(2), (np.ones(2),)), "abc", 1j):
        with pytest.raises(TypeError, match=r"(?i)(?=.*None)(?=.*array)(?=.*tuple)"):
            make(bad)
    with pytest.raises(TypeError):
        make(np.ones(2)).params = {"k": 1.0}


# ------------------------------------------------------------------ params of sums


@composable
def test_composition_shares_buffers_and_assignment_copies_into_them(make):
    a, b = make(np.array([1.0, 2.0])), make((np.array([2.0]), np.array([3.0])))
    both = _compose(a, b)
    assert isinstance(both.params, tuple) and len(both.params) == 2
    assert both.params[0] is a.params
    assert both.params[1][0] is b.params[0]
    assert len(_compose(both, make(np.array([5.0]))).params) == 3
    a.params[0] = 7.0
    assert both.params[0][0] == 7.0
    both.params[0][1] = -4.0  # and the other way round
    assert a.params[1] == -4.0
    before = tuple(both.params)
    both.params = (np.array([10.0, 20.0]), (np.array([30.0]), np.array([40.0])))
    assert both.params[0] is before[0]
    np.testing.assert_array_equal(a.params, [10.0, 20.0])
    np.testing.assert_array_equal(b.params[1], [40.0])


# ------------------------------------------------------------------ assignment


@every_kind
def test_assignment_copies_in_place_and_converts_like_the_constructor(make):
    obj = make(np.zeros((2, 2)))
    buffer = obj.params
    new = np.array([[1.0, 2.0], [3.0, 4.0]])
    obj.params = new
    assert obj.params is buffer and buffer is not new
    np.testing.assert_array_equal(buffer, new)
    new[0, 0] = 99.0  # the source is not aliased
    assert buffer[0, 0] == 1.0
    obj.params = [[5, 6], [7, 8]]
    assert obj.params is buffer
    np.testing.assert_array_equal(buffer, [[5.0, 6.0], [7.0, 8.0]])
    tup = make((np.zeros(2), np.zeros(1)))
    before = tuple(tup.params)
    tup.params = (np.array([1.0, 2.0]), [3.0])
    assert all(x is y for x, y in zip(tup.params, before, strict=True))
    np.testing.assert_array_equal(before[1], [3.0])


@every_kind
def test_structure_change_raises_value_error_and_leaves_values(make):
    changes = [
        (np.zeros(2), np.zeros(3)),
        (np.zeros(2), (np.zeros(2),)),
        ((np.zeros(2), np.zeros(1)), (np.zeros(2),)),
        ((np.zeros(2), np.zeros(1)), (np.zeros(2), np.zeros(2))),
        (np.zeros(2), None),
        (None, np.zeros(2)),
    ]
    for initial, bad in changes:
        obj = make(initial)
        with pytest.raises(ValueError, match="new"):  # "build a new ... to change the shape"
            obj.params = bad
        if initial is None:
            assert obj.params is None
        else:
            np.testing.assert_array_equal(
                np.concatenate(obj.params) if isinstance(obj.params, tuple) else obj.params, 0.0
            )


# ------------------------------------------------------------------ a built Simulation

N, M = 2, 5
K0, ALPHA0 = 1.0, 0.5
LAM = 0.5


@functools.cache
def _shared() -> SharedSimulation:
    """One tiny 1D, two-particle, five-slice simulation (HarmonicTrap + GaussianTrial)."""
    system = pigs.System(N, translation=pigs.Translation(1, LAM))
    sim = pigs.Simulation(
        system,
        potential=pigs.HarmonicTrap(K0),
        trial=pigs.GaussianTrial(ALPHA0),
        grid=pigs.TimeGrid(2.0, M),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        observables=[pigs.MixedEnergy()],
        rng=7,
        initial=(np.zeros((N, 1)), np.zeros((N, 0))),
    )
    return SharedSimulation(sim)


def _fresh() -> Any:
    """The shared simulation, restored, with a fixed non-trivial path and consistent caches."""
    sim = _shared().fresh()
    sim.path.x[...] = np.random.default_rng(3).normal(size=sim.path.x.shape)
    sim.recompute_energies()
    return sim


def _v_slice_expected(sim: Any, k: float) -> np.ndarray:
    return 0.5 * k * (sim.path.x**2).sum(axis=(1, 2))


def _mixed_energy_expected(sim: Any, k: float, alpha: float) -> float:
    x = sim.path.x[:, :, 0]  # (slices, particles)
    v = _v_slice_expected(sim, k)
    # -lam * laplacian(Psi)/Psi for Psi = exp(-alpha x^2), summed over particles
    kinetic = lambda s: float(np.sum(-LAM * (4 * alpha**2 * x[s] ** 2 - 2 * alpha)))  # noqa: E731
    return 0.5 * (v[0] + kinetic(0) + v[-1] + kinetic(-1)) / N


def test_simulation_sees_params_assignments_and_in_place_changes():
    """The built engine reads the live params: the baseline matches the formulas; an
    assignment or an in-place change of the potential's or the trial's params is seen by
    the energies, the measurement and the next sweep."""
    sim = _fresh()
    np.testing.assert_allclose(sim.get_state()["v_slice"], _v_slice_expected(sim, K0))
    np.testing.assert_allclose(sim.measure()["energy"][2], _mixed_energy_expected(sim, K0, ALPHA0))
    sim.potential.params = {"k": 3.0, "center": np.zeros(3)}
    sim.recompute_energies()
    np.testing.assert_allclose(sim.get_state()["v_slice"], _v_slice_expected(sim, 3.0))
    sim.potential.params["k"] = 50.0
    sim.sweep()  # incremental updates use the new k; a stale k would be inconsistent
    assert sim.recompute_energies() < 1e-9
    np.testing.assert_allclose(sim.get_state()["v_slice"], _v_slice_expected(sim, 50.0))
    sim.trial.params = {"alpha": 0.9}
    np.testing.assert_allclose(
        sim.measure()["energy"][2], _mixed_energy_expected(sim, 50.0, 0.9), rtol=1e-12
    )
    sim.trial.params["alpha"] = 0.2
    np.testing.assert_allclose(
        sim.measure()["energy"][2], _mixed_energy_expected(sim, 50.0, 0.2), rtol=1e-12
    )
