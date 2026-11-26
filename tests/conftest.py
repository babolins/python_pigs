from collections.abc import Iterator

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic generator for tests (independent of pigs.rng, which is under test)."""
    return np.random.Generator(np.random.PCG64DXSM(20261122))


@pytest.fixture(scope="session", autouse=True)
def _pigs_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Runtime-compiled C++ terms are cached in a temporary directory, never in the user's."""
    patch = pytest.MonkeyPatch()
    patch.setenv("PIGS_CACHE_DIR", str(tmp_path_factory.mktemp("pigs-cache")))
    yield
    patch.undo()
