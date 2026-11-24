"""Tests for checkpoint and restart (pigs.state, Simulation.get_state/set_state).

Every simulation here is a small two-particle, one-dimensional system with a pair
potential (so all three cache strategies are meaningful), ``SingleBead`` moves only and a
periodic check every ``CHECK`` sweeps. The simulations are built once and shared; each
test that moves one restores a state it took itself, so tests do not depend on order.
"""

import copy
import functools
import json
import pickle

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import SharedSimulation
from pigs.state import (
    CONFIG_KEYS,
    STATE_KEYS,
    STATE_VERSION,
    restore_rng_state,
    rng_state,
    validate_state,
)

M = 7
BETA = 2.0
MOVE_NAME = "SingleBead(translation)"
CHECK = 3  # periodic-check interval, in sweeps
N_SWEEPS = 10  # total chain length of the continuation test
K = 4  # snapshot after K sweeps: not a multiple of CHECK, checks (sweeps 6 and 9) follow it
EXTRA = 3  # sweeps run on after the snapshot before it is restored

BIT_GENERATORS = {
    "PCG64DXSM": (np.random.PCG64DXSM, "none"),
    "Philox": (np.random.Philox, "particle"),
    "SFC64": (np.random.SFC64, "pair"),
    "MT19937": (np.random.MT19937, "particle"),
}
ALL_BIT_GENERATORS = [np.random.PCG64, *(bg for bg, _ in BIT_GENERATORS.values())]


@njit(nogil=True)
def one_body(x, u, p, species_p, params):
    return 0.5 * params[0] * x[0] * x[0]


@njit(nogil=True)
def pair(dr, ui, uj, i, j, species_i, species_j, params):
    return params[1] * np.exp(-dr[0] * dr[0])


def build(kind: str, seed: int) -> pigs.Simulation:
    bit_generator, cache = BIT_GENERATORS[kind]
    system = pigs.System(2, translation=pigs.Translation(1, 0.5))
    return pigs.Simulation(
        system,
        potential=pigs.Potential(one_body=one_body, pair=pair, params=np.array([1.0, 0.5])),
        trial=pigs.GaussianTrial(0.5),
        grid=pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        observables=[pigs.MixedEnergy()],
        rng=pigs.default_rng(seed, bit_generator=bit_generator),
        initial=(np.array([[0.3], [-0.4]]), np.zeros((2, 0))),
        cache=cache,
        check_interval=CHECK,
    )


@functools.cache
def _built(kind: str) -> SharedSimulation:
    return SharedSimulation(build(kind, seed=11))


def sim_of(kind: str) -> pigs.Simulation:
    return _built(kind).sim


def initial_state(kind: str) -> dict:
    """The state of ``sim_of(kind)`` right after construction (tests share the simulation
    and advance it, so the reference chain must not start from wherever it is now)."""
    return _built(kind).initial_state


@functools.cache
def fresh_dxsm() -> pigs.Simulation:
    """A second, identically configured PCG64DXSM simulation (different seed)."""
    return build("PCG64DXSM", seed=99)


@functools.cache
def chain(kind: str) -> dict:
    """The reference run of ``sim_of(kind)`` from its initial state ``s0``: the state ``snap`` after
    K sweeps and the state ``final`` after N_SWEEPS, both obtained without any restore in
    between (the straight run)."""
    sim = sim_of(kind)
    s0 = initial_state(kind)
    sim.set_state(s0)
    for _ in range(N_SWEEPS):
        sim.sweep()
    final = sim.get_state()
    sim.set_state(s0)
    for _ in range(K):
        sim.sweep()
    snap = sim.get_state()
    return {"s0": s0, "snap": snap, "final": final}


def assert_states_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


# ------------------------------------------------------------- rng round trip


def draws(rng: np.random.Generator) -> tuple:
    return (
        rng.random(5),
        rng.integers(0, 10**9, size=5),
        rng.standard_normal(5),
        rng.exponential(2.0, size=3),
        rng.choice(100, size=4, replace=False),
        rng.uniform(-1.0, 1.0),
    )


@pytest.mark.parametrize("bit_generator", ALL_BIT_GENERATORS, ids=lambda b: b.__name__)
def test_rng_state_roundtrip(bit_generator):
    """After restoring, a generator of the same type (other seed, advanced differently)
    produces the same draws of every kind as the snapshotted one."""
    rng = np.random.Generator(bit_generator(123))
    rng.random(17)  # not a fresh state
    state = rng_state(rng)
    assert isinstance(state, str)
    json.loads(state)  # a JSON string
    expected = draws(rng)
    other = np.random.Generator(bit_generator(456))
    other.standard_normal(3)
    restore_rng_state(other, state)
    for got, want in zip(draws(other), expected, strict=True):
        assert np.array_equal(got, want)
    # Restoring into the original generator rewinds it.
    restore_rng_state(rng, state)
    for got, want in zip(draws(rng), expected, strict=True):
        assert np.array_equal(got, want)
    assert rng_state(other) == rng_state(rng)


def test_restore_rng_state_rejects_other_bit_generator():
    state = rng_state(np.random.Generator(np.random.PCG64(1)))
    target = np.random.Generator(np.random.Philox(1))
    before = rng_state(target)
    with pytest.raises(ValueError, match=r"(?s)PCG64.*Philox|Philox.*PCG64"):
        restore_rng_state(target, state)
    assert rng_state(target) == before


# ------------------------------------------------------------- validate_state


def fake_state() -> dict:
    state = {key: 0 for key in STATE_KEYS}
    state["version"] = STATE_VERSION
    return state


def test_validate_state_accepts_complete_state_and_0d_arrays():
    validate_state(fake_state())
    loaded = {key: np.asarray(value) for key, value in fake_state().items()}
    validate_state(loaded)  # as after np.load: 0-d arrays


def test_validate_state_names_missing_and_extra_keys():
    state = fake_state()
    del state["scales"]
    with pytest.raises(ValueError, match="scales"):
        validate_state(state)
    state = fake_state()
    state["surprise"] = 1
    with pytest.raises(ValueError, match="surprise"):
        validate_state(state)
    state = fake_state()
    del state["rng"]
    state["surprise"] = 1
    with pytest.raises(ValueError) as info:
        validate_state(state)
    assert "rng" in str(info.value) and "surprise" in str(info.value)


def test_validate_state_names_both_versions():
    state = fake_state()
    state["version"] = STATE_VERSION + 41
    with pytest.raises(ValueError) as info:
        validate_state(state)
    assert str(STATE_VERSION + 41) in str(info.value)
    assert str(STATE_VERSION) in str(info.value)
    state["version"] = np.asarray(STATE_VERSION + 41)
    with pytest.raises(ValueError):
        validate_state(state)


# -------------------------------------------------------------- state layout


def test_get_state_keys_and_plain_values():
    sim = sim_of("PCG64DXSM")
    state = sim.get_state()
    assert set(state) == set(STATE_KEYS) and len(state) == len(STATE_KEYS)
    for key, value in state.items():
        assert isinstance(value, (np.ndarray, int, float, str)), key
        assert not isinstance(value, np.generic), key  # plain int/float, not numpy scalars
    assert state["version"] == STATE_VERSION
    assert isinstance(state["rng"], str)
    assert state["n_particles"] == 2 and state["n_slices"] == M and state["ndim"] == 1
    assert state["cache"] == "none"
    assert state["moves"] == MOVE_NAME
    assert state["bit_generator"] == "PCG64DXSM"
    assert state["x"].shape == (M, 2, 1)
    assert state["counts"].dtype == np.int64
    assert state["scales"].dtype == np.float64
    assert set(CONFIG_KEYS) <= set(state)


def test_get_state_arrays_are_copies():
    sim = sim_of("Philox")
    for _ in range(3):
        sim.sweep()
    state = sim.get_state()
    taken = copy.deepcopy(state)
    for key in ("x", "u", "v_slice", "e_particle", "pair", "counts", "scales"):
        assert not np.shares_memory(state[key], getattr(sim.path, key, np.empty(0)))
    for _ in range(5):
        sim.sweep()
    assert_states_equal(state, taken)  # running on changed nothing in the taken state
    assert not np.array_equal(sim.get_state()["x"], taken["x"])
    state["x"][...] = 123.0  # writing to a taken state does not touch the simulation
    assert not np.any(sim.path.x == 123.0)


def test_state_survives_pickle():
    sim = sim_of("SFC64")
    sim.sweep()
    state = sim.get_state()
    assert_states_equal(pickle.loads(pickle.dumps(state)), state)


def test_state_roundtrips_through_npz_and_continues(tmp_path):
    """np.savez without pickle, np.load, set_state straight from the loaded mapping (0-d
    arrays for scalars and strings): the chain continues exactly."""
    sim = sim_of("Philox")
    ref = chain("Philox")
    path = tmp_path / "state.npz"
    np.savez(path, **ref["snap"])
    with np.load(path, allow_pickle=False) as data:
        sim.set_state(data)
    for _ in range(N_SWEEPS - K):
        sim.sweep()
    assert_states_equal(sim.get_state(), ref["final"])


# ------------------------------------------------------- exact continuation


@pytest.mark.parametrize("kind", list(BIT_GENERATORS))
def test_continuation_in_the_same_simulation_after_it_ran_on(kind):
    """n sweeps in one go equal K sweeps, a snapshot, EXTRA more sweeps (the simulation
    has moved on), set_state, then n - K sweeps. Bit for bit: path, caches, counters,
    scales and generator. A periodic check (sweeps 6 and 9 of the chain, i.e. 'sweeps since
    check' = 1 at the snapshot) falls after the snapshot."""
    sim = sim_of(kind)
    ref = chain(kind)
    assert ref["snap"]["sweeps_since_check"] == K % CHECK != 0
    assert ref["snap"]["bit_generator"] == kind
    for _ in range(EXTRA):
        sim.sweep()
    assert not np.array_equal(sim.get_state()["x"], ref["snap"]["x"])
    sim.set_state(ref["snap"])
    assert_states_equal(sim.get_state(), ref["snap"])
    for _ in range(N_SWEEPS - K):
        sim.sweep()
    assert_states_equal(sim.get_state(), ref["final"])


def test_continuation_in_a_new_simulation():
    """The same, restoring into a new, identically configured Simulation that has a
    different seed and has never run."""
    ref = chain("PCG64DXSM")
    new = fresh_dxsm()
    new.set_state(ref["snap"])
    for _ in range(N_SWEEPS - K):
        new.sweep()
    assert_states_equal(new.get_state(), ref["final"])


def test_production_restart_gives_the_same_second_block():
    """run(2, b) equals run(1, b), get_state, a new simulation, set_state, run(1, b): the
    second block's means, move statistics and index. b = 5 is not a multiple of CHECK."""
    b = 5
    sim = sim_of("PCG64DXSM")
    new = fresh_dxsm()
    s0 = chain("PCG64DXSM")["s0"]
    sim.set_state(s0)
    blocks = list(sim.run(2, b))
    sim.set_state(s0)
    first = list(sim.run(1, b))
    assert first[0].index == 0
    snap = sim.get_state()
    assert snap["blocks_done"] == 1
    new.set_state(snap)
    (second,) = list(new.run(1, b))
    assert second.index == blocks[1].index == 1
    assert second.n_sweeps == b
    assert second.means.keys() == blocks[1].means.keys()
    for name in second.means:
        assert np.array_equal(second.means[name], blocks[1].means[name])
    assert second.move_stats == blocks[1].move_stats
    assert second.energy_drift == blocks[1].energy_drift


# ----------------------------------------------------------------- scales


def test_scales_are_restored():
    sim = sim_of("MT19937")
    before = sim.get_state()
    try:
        state = sim.get_state()
        state["scales"] = state["scales"] * 2.5
        sim.set_state(state)
        assert sim.scales == {MOVE_NAME: pytest.approx(float(before["scales"][0]) * 2.5)}
        assert sim.get_state()["scales"][0] == before["scales"][0] * 2.5
        sim.set_state(before)
        assert sim.scales == {MOVE_NAME: float(before["scales"][0])}
    finally:
        sim.set_state(before)


# ------------------------------------------------------ incompatible states


def test_mismatched_particles_and_slices_name_every_differing_key():
    sim = sim_of("Philox")
    sim.sweep()
    state = sim.get_state()
    n, m = 5, 11
    state["n_particles"], state["n_slices"] = n, m
    state["x"] = np.zeros((m, n, 1))
    state["u"] = np.zeros((m, n, state["u"].shape[2]))
    state["v_slice"] = np.zeros(m)
    state["e_particle"] = np.zeros((m, n))
    before = sim.get_state()
    with pytest.raises(ValueError) as info:
        sim.set_state(state)
    message = str(info.value)
    for text in ("n_particles", "n_slices", str(n), str(m), "2", str(M)):
        assert text in message
    assert "ndim" not in message and "bit_generator" not in message  # equal keys not listed
    assert_states_equal(sim.get_state(), before)  # a failed set_state changes nothing


def test_mismatched_bit_generator_names_both_and_changes_nothing():
    sim = sim_of("Philox")
    for _ in range(2):
        sim.sweep()
    before = sim.get_state()
    dxsm_state = chain("PCG64DXSM")["snap"]
    with pytest.raises(ValueError) as info:
        sim.set_state(dxsm_state)
    message = str(info.value)
    assert "bit_generator" in message and "PCG64DXSM" in message and "Philox" in message
    assert_states_equal(sim.get_state(), before)
    # The simulation is still the same chain afterwards.
    twin_state = copy.deepcopy(before)
    sim.sweep()
    after_one = sim.get_state()
    sim.set_state(twin_state)
    sim.sweep()
    assert_states_equal(sim.get_state(), after_one)


def test_every_config_difference_is_listed_at_once():
    sim = sim_of("SFC64")
    state = chain("PCG64DXSM")["snap"]  # differs in cache, bit generator (moves are equal)
    before = sim.get_state()
    with pytest.raises(ValueError) as info:
        sim.set_state(state)
    message = str(info.value)
    for text in ("cache", "none", "pair", "bit_generator", "PCG64DXSM", "SFC64"):
        assert text in message
    assert_states_equal(sim.get_state(), before)


def test_invalid_states_are_rejected_without_changes():
    sim = sim_of("SFC64")
    before = sim.get_state()
    missing = sim.get_state()
    del missing["counts"]
    with pytest.raises(ValueError, match="counts"):
        sim.set_state(missing)
    wrong_version = sim.get_state()
    wrong_version["version"] = STATE_VERSION + 1
    with pytest.raises(ValueError, match="version"):
        sim.set_state(wrong_version)
    assert_states_equal(sim.get_state(), before)
