"""Tests for pigs.rng (seeding, replicas) and the C++ draw adapter (``cpp/rng.h``).

The C++ draws consume the generator's own state (any ``numpy.random.Generator`` exposing the
``bitgen_t`` capsule), so they must equal NumPy's draws and leave the Python generator on
the same stream. Those checks are deterministic equalities, no statistics.
"""

import importlib

import numpy as np
import pytest

import pigs
from pigs.rng import DEFAULT_BIT_GENERATOR, as_generator, default_rng, spawn_rngs

BIT_GENERATORS = [np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937]
core = importlib.import_module("pigs._core").testing


def head(rng, n=8):
    """The first ``n`` raw 64-bit outputs of a generator's stream (consumes them)."""
    return rng.bit_generator.random_raw(n)


def test_default_bit_generator_and_exports():
    assert DEFAULT_BIT_GENERATOR is np.random.PCG64DXSM
    assert type(default_rng(1).bit_generator) is np.random.PCG64DXSM
    for bit_generator in BIT_GENERATORS:
        assert type(default_rng(1, replica=2, bit_generator=bit_generator).bit_generator) is (
            bit_generator
        )
    assert pigs.default_rng is default_rng and pigs.spawn_rngs is spawn_rngs
    assert pigs.as_generator is as_generator


def test_seeding_follows_seed_sequence_spawn_keys():
    """The documented derivation SeedSequence(seed, spawn_key=(k,)); a SeedSequence seed
    keeps its own spawn key and the replica is appended; seed 0 is an ordinary seed."""
    expected = np.random.PCG64DXSM(np.random.SeedSequence(2026, spawn_key=(3,)))
    assert np.array_equal(head(default_rng(2026, replica=3)), expected.random_raw(8))
    expected = np.random.PCG64DXSM(np.random.SeedSequence(2026))
    assert np.array_equal(head(default_rng(2026)), expected.random_raw(8))
    root = np.random.SeedSequence(7, spawn_key=(1,))
    expected = np.random.PCG64DXSM(np.random.SeedSequence(7, spawn_key=(1, 4)))
    assert np.array_equal(head(default_rng(root, replica=4)), expected.random_raw(8))
    assert not np.array_equal(head(default_rng(0)), head(default_rng(1)))
    assert np.array_equal(
        head(default_rng(1, replica=np.int64(3))), head(default_rng(1, replica=3))
    )


@pytest.mark.parametrize("bit_generator", BIT_GENERATORS, ids=lambda b: b.__name__)
def test_replicas_are_independent_reproducible_streams(bit_generator):
    """The same (seed, replica) reproduces; replicas (and no replica) differ; spawn_rngs
    gives the default_rng(seed, replica=k) streams."""

    def stream(**kwargs):
        return head(default_rng(2026, bit_generator=bit_generator, **kwargs))

    assert np.array_equal(stream(replica=5), stream(replica=5))
    streams = [stream()] + [stream(replica=k) for k in range(4)]
    for i in range(len(streams)):
        for j in range(i):
            assert not np.any(streams[i] == streams[j])
    for k, gen in enumerate(spawn_rngs(2026, 4, bit_generator=bit_generator)):
        assert type(gen.bit_generator) is bit_generator
        assert np.array_equal(head(gen), stream(replica=k))


def test_none_seed_draws_fresh_entropy_with_one_shared_root():
    assert not np.array_equal(head(default_rng()), head(default_rng()))
    seqs = [g.bit_generator.seed_seq for g in spawn_rngs(None, 3)]
    assert all(isinstance(seq, np.random.SeedSequence) for seq in seqs)
    assert [seq.spawn_key for seq in seqs if isinstance(seq, np.random.SeedSequence)] == [
        (0,),
        (1,),
        (2,),
    ]
    assert len({seq.entropy for seq in seqs if isinstance(seq, np.random.SeedSequence)}) == 1


def test_invalid_arguments_raise():
    for replica in (-1, -100):
        with pytest.raises(ValueError, match="replica"):
            default_rng(1, replica=replica)
    for replica in (1.0, "1", True, np.float64(2.0)):
        with pytest.raises(TypeError, match="replica"):
            default_rng(1, replica=replica)  # type: ignore[arg-type]  # deliberately wrong type
    assert spawn_rngs(1, 0) == []
    with pytest.raises(ValueError, match="n"):
        spawn_rngs(1, -1)
    with pytest.raises(TypeError, match="n"):
        spawn_rngs(1, 2.0)  # type: ignore[arg-type]  # deliberately wrong type
    for bad in (1.5, "seed", True, [1, 2], np.random.RandomState(1)):
        with pytest.raises(TypeError):
            as_generator(bad)  # type: ignore[arg-type]  # deliberately wrong type


def test_as_generator_accepts_generators_bit_generators_seeds_and_none():
    gen = np.random.Generator(np.random.Philox(3))
    assert as_generator(gen) is gen
    bit_generator = np.random.SFC64(4)
    assert as_generator(bit_generator).bit_generator is bit_generator
    assert np.array_equal(head(as_generator(11)), head(default_rng(11)))
    assert type(as_generator(None).bit_generator) is DEFAULT_BIT_GENERATOR


# ---------------------------------------------------------------------------- C++ draws


@pytest.fixture(params=BIT_GENERATORS[:2], ids=lambda bg: bg.__name__)
def make_generator(request):
    return lambda: np.random.Generator(request.param(20261125))


def test_cpp_draws_equal_numpys_and_advance_the_python_generator(make_generator):
    """uniform_n, normal_n and index_n (min(int(u * n_max), n_max - 1), one uniform each)
    equal NumPy's draws, and the Python generator continues the same stream after them."""
    g, ref = make_generator(), make_generator()
    assert core.uniform_n(g, 0).size == 0
    np.testing.assert_array_equal(core.uniform_n(g, 7), ref.random(7))
    np.testing.assert_array_equal(g.random(5), ref.random(5))
    np.testing.assert_array_equal(core.normal_n(g, 6), ref.standard_normal(6))
    np.testing.assert_array_equal(g.standard_normal(4), ref.standard_normal(4))
    for n_max in (1, 3, 1000, 2**40):
        idx = core.index_n(g, n_max, 50)
        expected = np.minimum((ref.random(50) * n_max).astype(np.int64), n_max - 1)
        np.testing.assert_array_equal(idx, expected)
    np.testing.assert_array_equal(g.random(3), ref.random(3))
    # Philox keeps arrays in its state dict, so compare element-wise (plain == is ambiguous).
    np.testing.assert_equal(g.bit_generator.state, ref.bit_generator.state)


def test_restoring_state_replays_the_cpp_draws(make_generator):
    g = make_generator()
    state = g.bit_generator.state
    first = core.uniform_n(g, 10)
    g.bit_generator.state = state
    np.testing.assert_array_equal(g.random(10), first)
