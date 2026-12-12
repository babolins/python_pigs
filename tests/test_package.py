"""Smoke tests for the ``pigs`` package: public exports resolve and shipped headers exist."""

import importlib.resources

import pigs


def test_public_api_resolves():
    missing = [name for name in pigs.__all__ if not hasattr(pigs, name)]
    assert missing == []


def test_shipped_headers_present():
    header = importlib.resources.files("pigs") / "include" / "pigs" / "version.h"
    assert "PIGS_ABI_VERSION" in header.read_text()
