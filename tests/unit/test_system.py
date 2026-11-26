"""Tests for pigs.system.System and the DOF configuration."""

from typing import Any

import numpy as np
import pytest

from helpers.harness import rotation_of, translation_of
from pigs import LinearRotor, PeriodicBox, System, Translation


def test_per_particle_arrays_are_fresh_float64_copies():
    """Scalar lam and B broadcast, per-particle values keep their order, absent DOFs give
    zeros; every call returns a new array, and the constructor copies its input."""
    both = System(4, translation=Translation(ndim=3, lam=0.5), rotation=LinearRotor(B=2.0))
    for out, want in [(both.lam_array(), 0.5), (both.B_array(), 2.0)]:
        np.testing.assert_array_equal(out, np.full(4, want))
        assert out.dtype == np.float64 and out.flags.c_contiguous
    mixed = System(
        3,
        translation=Translation(ndim=2, lam=[0.5, 0.25, 1.0]),
        rotation=LinearRotor(B=np.array([1.0, 2.0, 3.0])),
    )
    np.testing.assert_array_equal(translation_of(mixed).lam_array(3), [0.5, 0.25, 1.0])
    np.testing.assert_array_equal(rotation_of(mixed).B_array(3), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(System(3, rotation=LinearRotor(B=2.0)).lam_array(), np.zeros(3))
    np.testing.assert_array_equal(
        System(2, translation=Translation(ndim=1, lam=0.5)).B_array(), np.zeros(2)
    )
    lam = np.array([0.5, 0.25])
    dof = Translation(ndim=1, lam=lam)
    lam[0] = 99.0
    out = dof.lam_array(2)
    out[1] = 7.0
    np.testing.assert_array_equal(dof.lam_array(2), [0.5, 0.25])


def test_species_default_and_copies():
    """species_array() defaults to zeros, with dtype int64, and is a copy."""
    system = System(3, translation=Translation(ndim=1, lam=1.0))
    np.testing.assert_array_equal(system.species_array(), [0, 0, 0])
    labelled = System(3, translation=Translation(ndim=1, lam=1.0), species=[0, 2, 1])
    out = labelled.species_array()
    assert out.dtype == np.int64
    out[0] = 5
    np.testing.assert_array_equal(labelled.species_array(), [0, 2, 1])
    assert not np.asarray(labelled.species).flags.writeable


def test_ndim_and_orientation_width():
    """ndim and orientation_width are 0 when the corresponding DOF is absent."""
    both = System(2, translation=Translation(ndim=3, lam=0.5), rotation=LinearRotor(B=1.0))
    assert (both.ndim, both.orientation_width) == (3, 3)
    assert System(2, translation=Translation(ndim=2, lam=0.5)).orientation_width == 0
    assert System(2, rotation=LinearRotor(B=1.0)).ndim == 0


# Untyped aliases: these tests pass deliberately invalid arguments.
S: Any = System
T: Any = Translation
R: Any = LinearRotor


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: S(2), ValueError, "degree of freedom"),
        (lambda: S(3, translation=T(ndim=1, lam=[1.0, 2.0])), ValueError, "lam"),
        (lambda: S(3, rotation=R(B=[1.0, 2.0, 3.0, 4.0])), ValueError, "B"),
        (lambda: S(3, rotation=R(B=1.0), species=np.zeros(2, dtype=int)), ValueError, "species"),
        (
            lambda: S(2, rotation=R(B=1.0), species=np.array([0.0, 1.0])),
            (ValueError, TypeError),
            "species",
        ),
        (lambda: T(ndim=1, lam=[[1.0, 2.0]]), ValueError, "lam"),
        (lambda: T(ndim=1, lam=[1.0, -0.5]), ValueError, "lam"),
        (lambda: T(ndim=1, lam=np.nan), ValueError, "lam"),
        (lambda: R(B=-1.0), ValueError, "B"),
        (lambda: R(B=np.inf), ValueError, "B"),
        (lambda: R(B=1.0, n_table_bins=1), ValueError, "n_table_bins"),
        (lambda: R(B=1.0, n_table_bins=2.5), TypeError, "n_table_bins"),
        (lambda: S(0, rotation=R(B=1.0)), ValueError, "n_particles"),
        (lambda: S(2.0, rotation=R(B=1.0)), TypeError, "n_particles"),
        (lambda: T(ndim=0, lam=1.0), ValueError, "ndim"),
        (lambda: T(ndim=2.5, lam=1.0), TypeError, "ndim"),
        (lambda: T(ndim=3, lam=1.0, boundary=PeriodicBox([1.0, 2.0])), ValueError, "ndim"),
        (lambda: T(ndim=3, lam=1.0, boundary="periodic"), TypeError, "boundary"),
        (lambda: S(2, translation=R(B=1.0)), TypeError, "translation"),
        (lambda: S(2, rotation=T(ndim=3, lam=1.0)), TypeError, "rotation"),
    ],
)
def test_invalid_configuration_raises(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_zero_parameters_and_single_particle_are_allowed():
    """lam = 0 and B = 0 (frozen-mass limits) and N = 1 are valid; a translation move on a
    frozen particle is rejected later, at schedule validation."""
    system = System(2, translation=Translation(ndim=1, lam=0.0), rotation=LinearRotor(B=[0.0, 1.0]))
    np.testing.assert_array_equal(translation_of(system).lam_array(2), [0.0, 0.0])
    assert System(1, rotation=LinearRotor(B=1.0)).n_particles == 1
    with pytest.raises(AttributeError):
        system.n_particles = 3  # type: ignore[misc]  # deliberately assigning a frozen field
