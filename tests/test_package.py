"""Smoke tests for the package skeleton: everything in the public API imports."""

import importlib

import pytest

import pigs

SUBMODULES = [
    "pigs.accumulators",
    "pigs.action",
    "pigs.analysis",
    "pigs.boundary",
    "pigs.dof",
    "pigs.dof.rotor_propagator",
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
