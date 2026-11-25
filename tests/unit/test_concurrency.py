"""Thread safety and independence of simulations.

Every simulation is a small system of trapped rotors in a field (``helpers.replica_worker``;
the rotor propagator tables depend on ``B``). A module-level cache keeps the live
simulations so each configuration is compiled once. ``Replica`` counts the sweeps a
simulation has run, so a test can compare it with a fresh run of the same length. Tests
that advance a simulation in lockstep with its twin say so.

Compile budget: 6 simulations (the two thread replicas, replica 1, the other-parameters
simulation B, and two that exist only for the shared-generator tests) plus two spawned
processes.
"""

import concurrent.futures
import functools
import gc
import multiprocessing
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import pigs
from helpers.replica_worker import (
    BETA,
    N_SLICES,
    SEED,
    build_sim,
    run_replica,
    snapshot,
)
from pigs.dof.rotor_propagator import RotorPropagatorTable

N_SWEEPS = 10
#: One shared generator for the "simulation B" configuration, so that the last test can
#: reuse it after B is gone.
GEN_B = pigs.default_rng(SEED, replica=5)


@dataclass
class Replica:
    """A simulation and the number of sweeps it has run."""

    sim: pigs.Simulation
    sweeps: int = 0

    def advance(self, n: int) -> None:
        for _ in range(n):
            self.sim.sweep()
        self.sweeps += n


def advance_in_thread(rep: Replica, n: int) -> None:
    rep.advance(n)


def build_replica(**kwargs: Any) -> Replica:
    """Build a simulation (not in a thread) with every ``UserWarning`` turned into an
    error: a simulation with its own generator must build without any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return Replica(build_sim(**kwargs))


def build_and_run(replica: int) -> Replica:
    rep = Replica(build_sim(replica=replica))
    rep.advance(N_SWEEPS)
    return rep


@functools.cache
def thread_pair() -> tuple[Replica, Replica]:
    """Two replica-0 simulations, each built and run for ``N_SWEEPS`` in its own thread
    (builds are concurrent, so compilation is too). They are twins: the tests below keep
    them in lockstep."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(build_and_run, 0) for _ in range(2)]
        a, b = (f.result() for f in futures)
    return a, b


@functools.cache
def replica_one() -> Replica:
    """Replica 1 of the same configuration; never touched by the tests that need the twins.
    The twins exist first, so this build also checks that a simulation with its own
    generator builds without any ``UserWarning`` while others are alive."""
    thread_pair()
    return build_replica(replica=1)


@functools.cache
def sim_b() -> Replica:
    """A simulation with other rotor constant, trap and field."""
    return build_replica(B=3.0, k=2.0, field=1.5, rng=GEN_B)


def assert_same(a: dict[str, Any], b: dict[str, Any]) -> None:
    np.testing.assert_array_equal(a["x"], b["x"])
    np.testing.assert_array_equal(a["u"], b["u"])
    assert a["stats"] == b["stats"]


def test_threads_same_seed_identical():
    """Two threads, each building and running a simulation from the same seed, give
    bit-identical paths and counters (concurrent compilation included). A shared global
    RNG or scratch buffer would make them differ (almost every element)."""
    a, b = thread_pair()
    sa, sb = snapshot(a.sim), snapshot(b.sim)
    assert_same(sa, sb)
    # The chain really moved, so equality is not trivial.
    assert any(s["attempts"] > 0 for s in sa["stats"].values())
    assert np.ptp(sa["x"]) > 0


def test_threads_different_replicas_differ():
    """Replica 1 differs from replica 0: another stream, another chain."""
    rep = replica_one()
    rep.advance(N_SWEEPS)
    a, _ = thread_pair()
    assert not np.array_equal(rep.sim.path.x, a.sim.path.x)
    assert not np.array_equal(rep.sim.path.u, a.sim.path.u)


def test_no_module_level_mutable_state():
    """Building and running simulation B (other rotor constant, trap and field) changes
    neither simulation A's chain nor the propagator tables: A continues exactly like its
    twin, which ran the same sweeps before B existed."""
    a, twin = thread_pair()
    taus = BETA / (N_SLICES - 1) * 2.0 ** np.arange(3)
    tables_before = RotorPropagatorTable(1.0, taus).table.copy()

    twin.advance(N_SWEEPS)  # the control: no B built meanwhile
    b = sim_b()
    b.advance(N_SWEEPS)
    a.advance(N_SWEEPS)

    assert_same(snapshot(a.sim), snapshot(twin.sim))
    np.testing.assert_array_equal(RotorPropagatorTable(1.0, taus).table, tables_before)
    assert not np.array_equal(b.sim.path.x, a.sim.path.x)


def timed_steps(reps: list[Replica], n: int) -> float:
    """Wall time for every replica to run ``n`` move attempts in one compiled call
    (``Simulation.step``), each in its own thread."""
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(reps)) as pool:
        for f in [pool.submit(rep.sim.step, n) for rep in reps]:
            f.result()
    return time.perf_counter() - t0


def test_kernels_release_gil():
    """Two threads running two simulations take clearly less than twice the time of one:
    the compiled kernels release the GIL. With the GIL held the ratio would be about 2
    (it must be < 1.6). Only compiled sampling is timed: one long ``step`` call per
    thread, because a single sweep of this small system takes ~20 us, comparable to the
    Python wrapper around it, which holds the GIL. ``step`` does not count sweeps, so the
    twins are restored afterwards: other tests replay them from their sweep counts."""
    a, b = thread_pair()
    saved = [a.sim.get_state(), b.sim.get_state()]
    n = 200_000  # move attempts per call: about 0.1-0.2 s of sampling
    ratios = []
    try:
        for _ in range(3):  # guessed: best of 3 attempts, the machine is shared
            single = timed_steps([a], n)
            double = timed_steps([a, b], n)
            ratios.append(double / single)
            if ratios[-1] < 1.6:  # guessed
                break
    finally:
        a.sim.set_state(saved[0])
        b.sim.set_state(saved[1])
    assert min(ratios) < 1.6, f"two-thread / one-thread time ratios: {ratios}"  # guessed


def test_spawned_processes_match_in_process():
    """Two replicas run by a spawn-context process pool equal the same replicas run in
    this process, bit for bit (nothing leaks through module state; the result pickles)."""
    reps = [thread_pair()[0], replica_one()]
    for rep in reps:
        rep.advance(3)
    # Replica 0 is a lockstep twin: keep its partner level.
    thread_pair()[1].advance(3)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        futures = [pool.submit(run_replica, k, rep.sweeps) for k, rep in enumerate(reps)]
        results = [f.result() for f in futures]
    for rep, result in zip(reps, results, strict=True):
        assert_same(snapshot(rep.sim), result)


def test_shared_generator_warns():
    """A second live simulation on the same Generator object warns."""
    live = replica_one()
    with pytest.warns(UserWarning, match=r"(?i)generator"):
        build_sim(rng=live.sim.rng)


def test_shared_bit_generator_warns():
    """Two different Generators on the same BitGenerator are just as shared."""
    live = replica_one()
    with pytest.warns(UserWarning, match=r"(?i)generator"):
        build_sim(rng=np.random.Generator(live.sim.rng.bit_generator))


def test_distinct_generators_do_not_warn():
    """Simulations with their own generators build without any UserWarning while others
    are alive: ``replica_one`` was built next to the twins with ``UserWarning`` as an
    error, and each simulation owns a distinct bit generator."""
    a, b = thread_pair()
    rep = replica_one()
    generators = {id(r.sim.rng.bit_generator) for r in (a, b, rep)}
    assert len(generators) == 3


def test_generator_reusable_after_first_simulation_is_gone():
    """The warning is about live simulations only: after ``del`` and a collection, the
    generator of the dead one can be passed again without warning."""
    sim_b()  # make sure it exists, then drop every reference to it
    sim_b.cache_clear()
    gc.collect()
    build_replica(rng=GEN_B)
