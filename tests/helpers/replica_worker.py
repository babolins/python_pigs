"""The small simulation shared by tests/unit/test_concurrency.py and its spawned workers.

Lives in a module (not in the test file) so that a ``spawn`` child process can import it.
"""

from typing import Any

import numpy as np

import pigs

SEED = 20240607
N_PARTICLES = 4
N_SLICES = 11
BETA = 1.0


def build_sim(
    *,
    B: float = 1.0,
    k: float = 1.0,
    field: float = 0.5,
    replica: int = 0,
    rng: np.random.Generator | None = None,
) -> pigs.Simulation:
    """Trapped rotors in a field (no interaction), single-bead moves: cheap to compile,
    and the rotor propagator tables depend on ``B``. Unless ``rng`` is given the
    generator is ``default_rng(SEED, replica=replica)``."""
    system = pigs.System(
        N_PARTICLES,
        translation=pigs.Translation(3, 0.5),
        rotation=pigs.LinearRotor(B),
    )
    return pigs.Simulation(
        system,
        potential=pigs.HarmonicTrap(k) + pigs.ExternalField(field),
        trial=pigs.GaussianTrial(0.5) * pigs.FieldAlignedRotorTrial(0.5),
        grid=pigs.TimeGrid(BETA, N_SLICES),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule(
            [(pigs.SingleBead("translation"), 1.0), (pigs.SingleBead("rotation"), 1.0)]
        ),
        rng=pigs.default_rng(SEED, replica=replica) if rng is None else rng,
    )


def snapshot(sim: pigs.Simulation) -> dict[str, Any]:
    """Plain copy of everything a run changes: path arrays and move counters."""
    return {"x": sim.path.x.copy(), "u": sim.path.u.copy(), "stats": sim.move_stats}


def run_replica(replica: int, n_sweeps: int) -> dict[str, Any]:
    """Build the replica's simulation, run ``n_sweeps`` sweeps and return its snapshot.
    Picklable, so it can be the target of a process pool."""
    sim = build_sim(replica=replica)
    for _ in range(n_sweeps):
        sim.sweep()
    return snapshot(sim)
