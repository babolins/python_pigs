"""Random number generator helpers.

The library does not implement a random number generator. Any
:class:`numpy.random.Generator` is accepted (built on any NumPy ``BitGenerator``); Numba
kernels draw from it directly. These helpers only choose a default and derive independent
per-replica streams from a seed. See ARCHITECTURE.md §8.

A :class:`~pigs.simulation.Simulation` takes ownership of its generator: never share one
generator between simulations running in different threads.
"""

from __future__ import annotations

import numpy as np

from pigs._validation import as_count

#: Default bit generator. PCG64DXSM is NumPy's recommendation for large-scale parallel
#: use: fast, statistically strong and with a small, cheaply checkpointed state.
DEFAULT_BIT_GENERATOR: type[np.random.BitGenerator] = np.random.PCG64DXSM


def default_rng(
    seed: int | np.integer | np.random.SeedSequence | None = None,
    *,
    replica: int | np.integer | None = None,
    bit_generator: type[np.random.BitGenerator] = DEFAULT_BIT_GENERATOR,
) -> np.random.Generator:
    """Create a generator for one simulation.

    Parameters
    ----------
    seed
        Root seed shared by all replicas of a study. ``None`` draws fresh OS entropy.
    replica
        Replica index. Streams for different replicas are independent by construction
        (``SeedSequence(seed, spawn_key=(replica,))``), unlike the legacy seeding (B1, B2).
    bit_generator
        Bit generator class to use.

    Raises
    ------
    TypeError
        If ``replica`` is not an integer.
    ValueError
        If ``replica`` is negative.
    """
    return _generator(_seed_sequence(seed, replica), bit_generator)


def spawn_rngs(
    seed: int | np.integer | np.random.SeedSequence | None,
    n: int,
    *,
    bit_generator: type[np.random.BitGenerator] = DEFAULT_BIT_GENERATOR,
) -> list[np.random.Generator]:
    """Return ``n`` independent generators derived from ``seed`` (one per replica).

    Generator ``k`` has the same stream as ``default_rng(seed, replica=k)``. With
    ``seed=None`` fresh entropy is drawn once and shared, so the generators are distinct
    replicas of one root rather than ``n`` unrelated seeds.
    """
    n = as_count(n, "n", 0)
    root = _seed_sequence(seed, None)
    return [_generator(_child(root, k), bit_generator) for k in range(n)]


def as_generator(
    rng: np.random.Generator | np.random.BitGenerator | int | np.integer | None,
) -> np.random.Generator:
    """Normalise user input to a ``Generator``.

    Accepts a ``Generator`` (used as-is, not copied), a ``BitGenerator`` (wrapped), an
    integer seed or ``None`` (passed to :func:`default_rng`).

    Raises
    ------
    TypeError
        For any other input, including ``bool`` and the legacy ``RandomState``.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, np.random.BitGenerator):
        return np.random.Generator(rng)
    if rng is None or (isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)):
        return default_rng(rng)
    raise TypeError(
        "rng must be a numpy.random.Generator, a BitGenerator, an integer seed or None, "
        f"not {type(rng).__name__}"
    )


def _seed_sequence(
    seed: int | np.integer | np.random.SeedSequence | None, replica: int | np.integer | None
) -> np.random.SeedSequence:
    """Root ``SeedSequence`` for ``seed``, extended by ``replica`` if one is given.

    The replica index is appended to the spawn key, so a ``SeedSequence`` seed keeps its
    own position in a larger spawn tree.
    """
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    if replica is None:
        return root
    return _child(root, as_count(replica, "replica", 0))


def _child(root: np.random.SeedSequence, k: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        root.entropy,
        spawn_key=(*root.spawn_key, k),
        pool_size=root.pool_size,
    )


def _generator(
    seed_seq: np.random.SeedSequence, bit_generator: type[np.random.BitGenerator]
) -> np.random.Generator:
    return np.random.Generator(bit_generator(seed_seq))
