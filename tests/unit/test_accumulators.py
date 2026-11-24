"""Tests for pigs.accumulators (no kernels are compiled: observables are fakes)."""

import pickle
from typing import Any

import numpy as np
import pytest

from pigs.accumulators import BlockAccumulator


class Fake:
    """Minimal observable: only ``name`` and ``shape`` are used by the accumulator."""

    def __init__(self, name: str, shape: tuple[int, ...] = ()) -> None:
        self.name = name
        self.shape = shape

    def measure(self, view: Any) -> np.ndarray:
        raise NotImplementedError


def put(acc: BlockAccumulator, sample: dict[str, Any]) -> None:
    """``acc.add`` with scalars and Python numbers allowed (typed loosely)."""
    acc.add(sample)


def make() -> BlockAccumulator:
    return BlockAccumulator([Fake("e"), Fake("g", (3,)), Fake("h", (2, 2))])


def draw(rng: np.random.Generator) -> dict[str, Any]:
    return {"e": rng.normal(size=()), "g": rng.normal(size=3), "h": rng.normal(size=(2, 2))}


def test_block_means_equal_numpy_mean():
    """Scalar and multi-dimensional means equal numpy.mean; n_samples counts adds."""
    rng = np.random.default_rng(1)
    samples = [draw(rng) for _ in range(50)]
    acc = make()
    for s in samples:
        put(acc, s)
    assert acc.n_samples == 50
    means = acc.means()
    assert set(means) == {"e", "g", "h"}
    for name in means:
        expected = np.mean([s[name] for s in samples], axis=0)
        assert means[name].shape == expected.shape
        np.testing.assert_allclose(means[name], expected, rtol=1e-12)


def test_reset_starts_new_block():
    """After reset there are no samples, means raise, and a new block is independent."""
    rng = np.random.default_rng(2)
    acc = make()
    put(acc, draw(rng))
    acc.reset()
    assert acc.n_samples == 0
    with pytest.raises(RuntimeError):
        acc.means()
    s = draw(rng)
    put(acc, s)
    for name, value in acc.means().items():
        np.testing.assert_allclose(value, s[name], rtol=1e-12)


def test_empty_block_means_raises():
    """A fresh accumulator has no means to report."""
    with pytest.raises(RuntimeError) as info:
        make().means()
    # NotImplementedError is a RuntimeError: don't let the stub satisfy this test
    assert not isinstance(info.value, NotImplementedError)


def test_mixed_dtypes_converted_to_float64():
    """int, float32, Python numbers and 0-d arrays are all accepted as float64."""
    acc = BlockAccumulator([Fake("a"), Fake("b"), Fake("c"), Fake("d", (2,))])
    put(acc, {"a": 1, "b": np.float32(0.1), "c": np.array(2.5), "d": np.array([1, 2])})
    put(acc, {"a": 2.0, "b": np.float32(0.3), "c": 3, "d": np.array([3, 4], np.int8)})
    means = acc.means()
    assert all(m.dtype == np.float64 for m in means.values())
    assert means["a"] == 1.5
    assert means["b"] == pytest.approx((float(np.float32(0.1)) + float(np.float32(0.3))) / 2)
    assert means["c"] == 2.75
    np.testing.assert_array_equal(means["d"], [2.0, 3.0])


def test_means_returns_copies():
    """Modifying a returned mean affects neither later calls nor later samples."""
    acc = make()
    put(acc, {"e": 1.0, "g": np.ones(3), "h": np.ones((2, 2))})
    first = acc.means()
    for value in first.values():
        value += 100.0
    for value in acc.means().values():
        np.testing.assert_array_equal(value, 1.0)


def test_add_copies_samples():
    """The accumulator does not keep a reference to the array it was given."""
    acc = BlockAccumulator([Fake("g", (3,))])
    sample = np.ones(3)
    put(acc, {"g": sample})
    sample[:] = 50.0
    put(acc, {"g": np.ones(3)})
    np.testing.assert_array_equal(acc.means()["g"], 1.0)


def test_duplicate_names_raise():
    with pytest.raises(ValueError, match="dup"):
        BlockAccumulator([Fake("dup"), Fake("dup", (2,))])


@pytest.mark.parametrize(
    "bad",
    [
        {"e": 1.0, "g": np.ones(4), "h": np.ones((2, 2))},  # wrong shape
        {"e": np.ones(1), "g": np.ones(3), "h": np.ones((2, 2))},  # () vs (1,)
        {"e": 1.0, "g": np.ones(3)},  # missing key
        {"e": 1.0, "g": np.ones(3), "h": np.ones((2, 2)), "x": 1.0},  # extra key
    ],
    ids=["shape", "scalar-vs-vector", "missing", "extra"],
)
def test_bad_sample_raises_and_adds_nothing(bad: dict[str, Any]):
    """A wrong shape or key set raises ValueError and leaves the block untouched."""
    rng = np.random.default_rng(3)
    good = draw(rng)
    acc = make()
    put(acc, good)
    with pytest.raises(ValueError):
        put(acc, bad)
    assert acc.n_samples == 1
    for name, value in acc.means().items():
        np.testing.assert_allclose(value, good[name], rtol=1e-12)


def test_shape_error_names_observable_and_shapes():
    with pytest.raises(ValueError, match=r"g.*\(4,\).*\(3,\)|g.*\(3,\).*\(4,\)"):
        put(make(), {"e": 1.0, "g": np.ones(4), "h": np.ones((2, 2))})


def test_state_roundtrip_mid_block():
    """Restoring a mid-block state into a fresh accumulator and continuing equals an
    uninterrupted block."""
    rng = np.random.default_rng(4)
    samples = [draw(rng) for _ in range(20)]
    full = make()
    for s in samples:
        put(full, s)
    first = make()
    for s in samples[:7]:
        put(first, s)
    state = first.get_state()
    resumed = make()
    resumed.set_state(state)
    assert resumed.n_samples == 7
    for s in samples[7:]:
        put(resumed, s)
    assert resumed.n_samples == 20
    for name, value in full.means().items():
        np.testing.assert_allclose(resumed.means()[name], value, rtol=1e-12)


def test_state_is_plain_data_and_copied():
    """The state has the documented layout, pickles, and is independent of the
    accumulator (both ways)."""
    acc = make()
    put(acc, {"e": 1.0, "g": np.ones(3), "h": np.ones((2, 2))})
    state = acc.get_state()
    assert set(state) == {"n_samples", "sums"}
    assert state["n_samples"] == 1
    assert set(state["sums"]) == {"e", "g", "h"}
    assert all(a.dtype == np.float64 for a in state["sums"].values())

    put(acc, {"e": 1.0, "g": np.ones(3), "h": np.ones((2, 2))})
    np.testing.assert_array_equal(state["sums"]["g"], 1.0)  # get_state returned copies

    restored = pickle.loads(pickle.dumps(state))
    other = make()
    other.set_state(restored)
    restored["sums"]["g"] += 10.0  # set_state copied
    np.testing.assert_array_equal(other.means()["g"], 1.0)


def test_mismatched_state_raises():
    """Different names or shapes are rejected."""
    state = make().get_state()
    with pytest.raises(ValueError):
        BlockAccumulator([Fake("e"), Fake("g", (3,))]).set_state(state)  # name missing
    with pytest.raises(ValueError):
        BlockAccumulator([Fake("e"), Fake("g", (4,)), Fake("h", (2, 2))]).set_state(state)
    with pytest.raises(ValueError):
        BlockAccumulator([Fake("e"), Fake("x", (3,)), Fake("h", (2, 2))]).set_state(state)
