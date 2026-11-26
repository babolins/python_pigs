"""``pigs.accumulators.BlockAccumulator`` (observables are fakes)."""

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


def make() -> BlockAccumulator:
    return BlockAccumulator([Fake("e"), Fake("g", (3,)), Fake("h", (2, 2))])


def draw(rng: np.random.Generator) -> dict[str, Any]:
    return {"e": rng.normal(size=()), "g": rng.normal(size=3), "h": rng.normal(size=(2, 2))}


def test_block_means_equal_numpy_mean_and_reset_starts_a_new_block():
    rng = np.random.default_rng(1)
    samples = [draw(rng) for _ in range(50)]
    acc = make()
    with pytest.raises(RuntimeError):
        acc.means()  # nothing to report yet
    for s in samples:
        acc.add(s)
    assert acc.n_samples == 50
    for name, mean in acc.means().items():
        np.testing.assert_allclose(mean, np.mean([s[name] for s in samples], axis=0), rtol=1e-12)
    acc.reset()
    assert acc.n_samples == 0
    acc.add(samples[0])
    for name, mean in acc.means().items():
        np.testing.assert_allclose(mean, samples[0][name], rtol=1e-12)


def test_mixed_dtypes_are_float64_and_samples_and_means_are_copies():
    acc = BlockAccumulator([Fake("a"), Fake("b"), Fake("d", (2,))])
    d = np.array([1, 2])
    acc.add({"a": 1, "b": np.float32(0.5), "d": d})
    d[:] = 50  # the accumulator keeps no reference
    acc.add({"a": 2.0, "b": np.array(1.5), "d": np.array([3, 4], np.int8)})
    means = acc.means()
    assert all(m.dtype == np.float64 for m in means.values())
    assert means["a"] == 1.5 and means["b"] == 1.0
    np.testing.assert_array_equal(means["d"], [2.0, 3.0])
    means["d"] += 100.0  # nor do the means
    np.testing.assert_array_equal(acc.means()["d"], [2.0, 3.0])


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
    good = draw(np.random.default_rng(3))
    acc = make()
    acc.add(good)
    with pytest.raises(ValueError):
        acc.add(bad)
    assert acc.n_samples == 1
    for name, value in acc.means().items():
        np.testing.assert_allclose(value, good[name], rtol=1e-12)
    with pytest.raises(ValueError, match="dup"):
        BlockAccumulator([Fake("dup"), Fake("dup", (2,))])


def test_state_roundtrip_mid_block_is_plain_and_copied():
    rng = np.random.default_rng(4)
    samples = [draw(rng) for _ in range(20)]
    full, first = make(), make()
    for s in samples:
        full.add(s)
    for s in samples[:7]:
        first.add(s)
    state = first.get_state()
    assert set(state) == {"n_samples", "sums"}
    first.add(samples[7])
    resumed = make()
    resumed.set_state(state)
    assert resumed.n_samples == 7  # get_state returned copies
    for s in samples[7:]:
        resumed.add(s)
    for name, value in full.means().items():
        np.testing.assert_allclose(resumed.means()[name], value, rtol=1e-12)
    state["sums"]["g"] += 10.0  # set_state copied
    np.testing.assert_allclose(resumed.means()["g"], full.means()["g"], rtol=1e-12)
    for other in (
        [Fake("e"), Fake("g", (3,))],  # name missing
        [Fake("e"), Fake("g", (4,)), Fake("h", (2, 2))],  # shape
    ):
        with pytest.raises(ValueError):
            BlockAccumulator(other).set_state(state)
