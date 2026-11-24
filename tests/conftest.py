import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic generator for tests (independent of pigs.rng, which is under test)."""
    return np.random.Generator(np.random.PCG64DXSM(20261122))
