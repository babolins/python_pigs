"""Tests for the C++ extension build (pigs._core): import, build info, shipped headers."""

import importlib
import importlib.resources
from types import ModuleType


def core() -> ModuleType:
    return importlib.import_module("pigs._core")


def test_core_imports_with_abi_version() -> None:
    abi = core().ABI_VERSION
    assert isinstance(abi, int)
    assert abi >= 1


def test_build_info_keys_and_types() -> None:
    info = core().build_info()
    assert isinstance(info, dict)
    for key in ("compiler", "cxx_flags", "native", "build_type"):
        assert key in info
    assert isinstance(info["native"], bool)
    assert isinstance(info["build_type"], str)


def test_package_ships_cpp_headers() -> None:
    header = importlib.resources.files("pigs") / "include" / "pigs" / "version.h"
    assert header.is_file()
    assert "PIGS_ABI_VERSION" in header.read_text()
