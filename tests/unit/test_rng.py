"""Tests for pigs.rng."""

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import no_new_compilation, signature_count
from pigs.rng import DEFAULT_BIT_GENERATOR, as_generator, default_rng, spawn_rngs

BIT_GENERATORS = [np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937]


def head(rng, n=8):
    """The first ``n`` raw 64-bit outputs of a generator's stream (consumes them)."""
    return rng.bit_generator.random_raw(n)


def test_default_bit_generator_is_pcg64dxsm():
    """default_rng() uses PCG64DXSM unless another bit generator is requested."""
    assert DEFAULT_BIT_GENERATOR is np.random.PCG64DXSM
    assert type(default_rng(1).bit_generator) is np.random.PCG64DXSM
    assert type(default_rng().bit_generator) is np.random.PCG64DXSM
    for bit_generator in BIT_GENERATORS:
        rng = default_rng(1, replica=2, bit_generator=bit_generator)
        assert type(rng.bit_generator) is bit_generator


def test_public_api_exports_rng_helpers():
    assert pigs.default_rng is default_rng
    assert pigs.spawn_rngs is spawn_rngs
    assert pigs.as_generator is as_generator


def test_seeding_follows_seed_sequence_spawn_keys():
    """The documented derivation (ARCHITECTURE.md §8): SeedSequence(seed, spawn_key=(k,))."""
    expected = np.random.PCG64DXSM(np.random.SeedSequence(2026, spawn_key=(3,)))
    assert np.array_equal(head(default_rng(2026, replica=3)), expected.random_raw(8))
    expected = np.random.PCG64DXSM(np.random.SeedSequence(2026))
    assert np.array_equal(head(default_rng(2026)), expected.random_raw(8))


@pytest.mark.parametrize("bit_generator", BIT_GENERATORS, ids=lambda b: b.__name__)
def test_replicas_are_independent_streams(bit_generator):
    """Replicas from one seed give different streams; the same (seed, replica) reproduces."""

    def stream(**kwargs):
        return head(default_rng(2026, bit_generator=bit_generator, **kwargs))

    assert np.array_equal(stream(replica=5), stream(replica=5))
    assert np.array_equal(stream(), stream())
    streams = [stream()] + [stream(replica=k) for k in range(4)]
    # Every pair differs, including replica 0 against no replica at all.
    for i in range(len(streams)):
        for j in range(i):
            assert not np.any(streams[i] == streams[j])


def test_seed_zero_is_a_valid_seed():
    """Edge case: 0 is an ordinary seed, not a sentinel for "unseeded" (legacy B2)."""
    assert np.array_equal(head(default_rng(0)), head(default_rng(0)))
    assert not np.array_equal(head(default_rng(0)), head(default_rng(1)))
    assert np.array_equal(head(default_rng(0, replica=0)), head(default_rng(0, replica=0)))


def test_seed_sequence_seed_is_extended_not_replaced():
    """A SeedSequence seed keeps its own spawn key; the replica is appended to it."""
    root = np.random.SeedSequence(7, spawn_key=(1,))
    expected = np.random.PCG64DXSM(np.random.SeedSequence(7, spawn_key=(1, 4)))
    assert np.array_equal(head(default_rng(root, replica=4)), expected.random_raw(8))
    assert np.array_equal(
        head(default_rng(root)),
        np.random.PCG64DXSM(np.random.SeedSequence(7, spawn_key=(1,))).random_raw(8),
    )


def test_none_seed_draws_fresh_entropy():
    """Edge case: None gives fresh entropy on each call, so two generators differ."""
    assert not np.array_equal(head(default_rng()), head(default_rng()))
    assert not np.array_equal(head(default_rng(replica=1)), head(default_rng(replica=1)))


@pytest.mark.parametrize("replica", [-1, -100])
def test_negative_replica_raises(replica):
    with pytest.raises(ValueError, match="replica"):
        default_rng(1, replica=replica)


@pytest.mark.parametrize("replica", [1.0, 1.5, "1", True, np.float64(2.0)])
def test_non_integer_replica_raises(replica):
    with pytest.raises(TypeError, match="replica"):
        default_rng(1, replica=replica)


def test_numpy_integer_replica_is_accepted():
    assert np.array_equal(
        head(default_rng(1, replica=np.int64(3))), head(default_rng(1, replica=3))
    )


@pytest.mark.parametrize("bit_generator", BIT_GENERATORS, ids=lambda b: b.__name__)
def test_spawn_rngs_matches_default_rng_replicas(bit_generator):
    """spawn_rngs(seed, n)[k] gives the same stream as default_rng(seed, replica=k)."""
    gens = spawn_rngs(2026, 5, bit_generator=bit_generator)
    assert len(gens) == 5
    for k, gen in enumerate(gens):
        assert type(gen.bit_generator) is bit_generator
        expected = default_rng(2026, replica=k, bit_generator=bit_generator)
        assert np.array_equal(head(gen), head(expected))


def test_spawn_rngs_from_none_shares_one_root():
    """With seed=None the n generators come from one fresh root, so they are distinct
    replicas of one study (not n unrelated seeds that could collide)."""
    gens = spawn_rngs(None, 3)
    seqs = [g.bit_generator.seed_seq for g in gens]
    assert all(isinstance(seq, np.random.SeedSequence) for seq in seqs)
    keys = [seq.spawn_key for seq in seqs if isinstance(seq, np.random.SeedSequence)]
    entropies = {seq.entropy for seq in seqs if isinstance(seq, np.random.SeedSequence)}
    assert keys == [(0,), (1,), (2,)]
    assert len(entropies) == 1
    streams = [head(g) for g in gens]
    assert not np.array_equal(streams[0], streams[1])


def test_spawn_rngs_edge_counts():
    assert spawn_rngs(1, 0) == []
    with pytest.raises(ValueError, match="n"):
        spawn_rngs(1, -1)
    with pytest.raises(TypeError, match="n"):
        spawn_rngs(1, 2.0)  # type: ignore[arg-type]  # deliberately wrong type


def test_as_generator_accepts_all_input_kinds():
    """Generator (kept as-is), BitGenerator, int seed and None are accepted."""
    gen = np.random.Generator(np.random.Philox(3))
    assert as_generator(gen) is gen  # identity, not a copy

    bit_generator = np.random.SFC64(4)
    wrapped = as_generator(bit_generator)
    assert isinstance(wrapped, np.random.Generator)
    assert wrapped.bit_generator is bit_generator

    seeded = as_generator(11)
    assert type(seeded.bit_generator) is DEFAULT_BIT_GENERATOR
    assert np.array_equal(head(seeded), head(default_rng(11)))
    assert np.array_equal(head(as_generator(np.int64(11))), head(default_rng(11)))
    assert np.array_equal(head(as_generator(0)), head(default_rng(0)))

    fresh = as_generator(None)
    assert type(fresh.bit_generator) is DEFAULT_BIT_GENERATOR


@pytest.mark.parametrize("bad", [1.5, "seed", True, [1, 2], np.random.RandomState(1)])
def test_as_generator_rejects_other_inputs(bad):
    with pytest.raises(TypeError):
        as_generator(bad)


@njit(nogil=True)
def _draw(rng, n, high):
    out = np.empty((n, 3))
    for i in range(n):
        out[i, 0] = rng.random()
        out[i, 1] = rng.standard_normal()
        out[i, 2] = rng.integers(0, high)
    return out


@pytest.mark.parametrize("bit_generator", BIT_GENERATORS, ids=lambda b: b.__name__)
def test_user_bit_generators_work_in_numba(bit_generator):
    """PCG64DXSM, Philox, SFC64 and MT19937 generators can be drawn from inside an njit
    kernel, which consumes the caller's own bit stream."""
    n, high = 20_000, 7
    draws = _draw(np.random.Generator(bit_generator(12345)), n, high)
    uniform, normal, ints = draws.T

    # Ranges: random() is half-open [0, 1) (ARCHITECTURE.md §8); integers() excludes high.
    assert np.all((uniform >= 0.0) & (uniform < 1.0))
    assert np.all(np.isfinite(normal))
    assert np.array_equal(ints, np.round(ints))
    assert set(np.unique(ints).astype(int)) == set(range(high))
    # Coarse sanity of the moments (|z| < 3.9 at the sample sizes used).
    assert abs(uniform.mean() - 0.5) < 3.9 * np.sqrt(1 / 12 / n)
    assert abs(normal.mean()) < 3.9 / np.sqrt(n)
    assert abs(normal.var() - 1.0) < 3.9 * np.sqrt(2 / n)

    # The same seed reproduces the stream.
    again = _draw(np.random.Generator(bit_generator(12345)), n, high)
    assert np.array_equal(draws, again)


@pytest.mark.parametrize("bit_generator", BIT_GENERATORS, ids=lambda b: b.__name__)
def test_numba_draws_advance_the_callers_generator(bit_generator):
    """The kernel draws from the user's bit generator, not a Numba-internal one: the
    Python-side state advances, and random() reproduces NumPy's uniform stream."""

    @njit(nogil=True)
    def uniforms(rng, n):
        out = np.empty(n)
        for i in range(n):
            out[i] = rng.random()
        return out

    expected = np.random.Generator(bit_generator(99)).random(100)
    assert np.array_equal(uniforms(np.random.Generator(bit_generator(99)), 100), expected)

    # Continuing in Python after the kernel picks up where the kernel stopped.
    mixed = np.random.Generator(bit_generator(99))
    head = uniforms(mixed, 40)
    tail = mixed.random(60)
    assert np.array_equal(np.concatenate([head, tail]), expected)


def test_one_compilation_serves_every_bit_generator():
    """Generators over different bit generators share one compiled signature, so swapping
    the bit generator does not recompile the specialised kernels."""
    _draw(np.random.Generator(BIT_GENERATORS[0](0)), 1, 2)
    with no_new_compilation(_draw):
        for bit_generator in BIT_GENERATORS:
            _draw(np.random.Generator(bit_generator(0)), 1, 2)
    assert signature_count(_draw) == 1
