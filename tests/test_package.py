"""Smoke tests for the package: everything in the public API imports, and the C++ extension
(pigs._core) loads and ships its headers."""

import importlib
import importlib.resources

import pytest

import pigs

SUBMODULES = [
    "pigs.accumulators",
    "pigs.action",
    "pigs.analysis",
    "pigs.boundary",
    "pigs.dof",
    "pigs.moves",
    "pigs.observables",
    "pigs.path",
    "pigs.potentials",
    "pigs.potentials.kernels",
    "pigs.rng",
    "pigs.simulation",
    "pigs.state",
    "pigs.system",
    "pigs.testing",
    "pigs.trial",
    "pigs._kernels.geometry",
]


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_imports(name):
    importlib.import_module(name)


def test_public_api_resolves():
    missing = [name for name in pigs.__all__ if not hasattr(pigs, name)]
    assert missing == []


def test_core_extension_and_headers():
    core = importlib.import_module("pigs._core")
    assert isinstance(core.ABI_VERSION, int) and core.ABI_VERSION >= 1
    info = core.build_info()
    assert {"compiler", "cxx_flags", "native", "build_type"} <= set(info)
    header = importlib.resources.files("pigs") / "include" / "pigs" / "version.h"
    assert "PIGS_ABI_VERSION" in header.read_text()
