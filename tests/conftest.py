import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Reference results produced by ``validation/legacy/run_legacy.py`` (step 11.3), one JSON
#: file per comparison case.
LEGACY_REFERENCE_DIR = REPO_ROOT / "validation" / "legacy" / "reference"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-legacy",
        action="store_true",
        default=False,
        help="run the cross-validation tests against the legacy Fortran code (marker "
        "'legacy'); tests that need reference data still skip if it is missing",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-legacy"):
        return
    skip = pytest.mark.skip(reason="legacy cross-validation: pass --run-legacy to run")
    for item in items:
        if item.get_closest_marker("legacy") is not None:
            item.add_marker(skip)


@pytest.fixture
def legacy_reference():
    """Loader for legacy reference data: ``legacy_reference(case) -> dict``.

    Skips the test if ``validation/legacy/reference/<case>.json`` does not exist, so legacy
    tests run only when both ``--run-legacy`` is given and the data has been generated.
    """

    def load(case: str) -> dict:
        path = LEGACY_REFERENCE_DIR / f"{case}.json"
        if not path.is_file():
            pytest.skip(f"legacy reference data missing: {path.relative_to(REPO_ROOT)}")
        return json.loads(path.read_text())

    return load


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic generator for tests (independent of pigs.rng, which is under test)."""
    return np.random.Generator(np.random.PCG64DXSM(20261122))
