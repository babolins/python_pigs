"""Tests for the test-suite configuration itself: the ``legacy`` marker gate."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).with_name("conftest.py").read_text()

LEGACY_TESTS = """
import pytest

@pytest.mark.legacy
def test_gated():
    pass

@pytest.mark.legacy
def test_needs_reference(legacy_reference):
    legacy_reference("no_such_case")

def test_ordinary():
    pass
"""


@pytest.fixture
def suite(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.makeconftest(CONFTEST)
    pytester.makeini("[pytest]\naddopts = --strict-markers\nmarkers =\n    legacy: legacy tests\n")
    pytester.makepyfile(test_legacy_gate=LEGACY_TESTS)
    return pytester


def test_legacy_tests_skip_by_default(suite):
    result = suite.runpytest("-rs")
    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(["*pass --run-legacy to run*"])


def test_run_legacy_runs_them_but_missing_reference_skips(suite):
    result = suite.runpytest("--run-legacy", "-rs")
    result.assert_outcomes(passed=2, skipped=1)
    result.stdout.fnmatch_lines(["*legacy reference data missing*no_such_case.json*"])
