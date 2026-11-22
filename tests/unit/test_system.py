"""Tests for pigs.system.System and the DOF configuration (IMPLEMENTATION_PLAN step 1.5)."""

import numpy as np
import pytest

from helpers.harness import rotation_of, translation_of
from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, Translation


def test_scalar_parameters_broadcast():
    """Scalar lam and B broadcast to per-particle float64 arrays."""
    system = System(4, translation=Translation(ndim=3, lam=0.5), rotation=LinearRotor(B=2.0))
    lam = translation_of(system).lam_array(4)
    b = rotation_of(system).B_array(4)
    np.testing.assert_array_equal(lam, np.full(4, 0.5))
    np.testing.assert_array_equal(b, np.full(4, 2.0))
    assert lam.dtype == np.float64 and b.dtype == np.float64
    assert lam.flags.c_contiguous and b.flags.c_contiguous


def test_per_particle_parameters_are_accepted():
    """Arrays of length N give per-particle values: mixtures (legacy A6)."""
    system = System(
        3,
        translation=Translation(ndim=2, lam=[0.5, 0.25, 1.0]),
        rotation=LinearRotor(B=np.array([1.0, 2.0, 3.0])),
    )
    np.testing.assert_array_equal(translation_of(system).lam_array(3), [0.5, 0.25, 1.0])
    np.testing.assert_array_equal(rotation_of(system).B_array(3), [1.0, 2.0, 3.0])


def test_parameter_arrays_are_copies():
    lam = np.array([0.5, 0.25])
    dof = Translation(ndim=1, lam=lam)
    lam[0] = 99.0
    out = dof.lam_array(2)
    np.testing.assert_array_equal(out, [0.5, 0.25])
    out[1] = 7.0
    np.testing.assert_array_equal(dof.lam_array(2), [0.5, 0.25])


def test_species_default_and_dtype():
    """species_array() defaults to zeros, with dtype int64."""
    system = System(3, translation=Translation(ndim=1, lam=1.0))
    species = system.species_array()
    np.testing.assert_array_equal(species, [0, 0, 0])
    assert species.dtype == np.int64 and species.flags.c_contiguous

    labelled = System(3, translation=Translation(ndim=1, lam=1.0), species=[0, 2, 1])
    out = labelled.species_array()
    np.testing.assert_array_equal(out, [0, 2, 1])
    assert out.dtype == np.int64
    out[0] = 5  # a copy: the system is unaffected
    np.testing.assert_array_equal(labelled.species_array(), [0, 2, 1])


@pytest.mark.parametrize("species", [[0.0, 1.0], [0, -1], [[0, 1]], [0, 1, 2], [True, False]])
def test_bad_species_raise(species):
    with pytest.raises((ValueError, TypeError), match="species"):
        System(2, translation=Translation(ndim=1, lam=1.0), species=np.array(species))


def test_ndim_and_orientation_width():
    """ndim and orientation_width are 0 when the corresponding DOF is absent."""
    both = System(2, translation=Translation(ndim=3, lam=0.5), rotation=LinearRotor(B=1.0))
    assert (both.ndim, both.orientation_width) == (3, 3)
    translation_only = System(2, translation=Translation(ndim=2, lam=0.5))
    assert (translation_only.ndim, translation_only.orientation_width) == (2, 0)
    rotation_only = System(2, rotation=LinearRotor(B=1.0))
    assert (rotation_only.ndim, rotation_only.orientation_width) == (0, 3)


def test_dof_widths():
    assert Translation(ndim=2, lam=1.0).width == 2
    assert Translation(ndim=2, lam=1.0).rigid_transform_size == 2
    assert LinearRotor(B=1.0).width == 3
    assert LinearRotor(B=1.0).rigid_transform_size == 9


def test_no_dof_raises():
    """Edge case: a system with no degree of freedom at all raises."""
    with pytest.raises(ValueError, match="degree of freedom"):
        System(2)


def test_wrong_length_arrays_raise():
    """Edge case: per-particle arrays whose length is not N raise."""
    with pytest.raises(ValueError, match="lam"):
        System(3, translation=Translation(ndim=1, lam=[1.0, 2.0]))
    with pytest.raises(ValueError, match="B"):
        System(3, rotation=LinearRotor(B=[1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="species"):
        System(3, rotation=LinearRotor(B=1.0), species=np.zeros(2, dtype=int))
    with pytest.raises(ValueError, match="lam"):
        Translation(ndim=1, lam=[[1.0, 2.0]])


@pytest.mark.parametrize("value", [-1.0, [1.0, -0.5], np.nan, np.inf])
def test_negative_or_non_finite_parameters_raise(value):
    """Edge case: negative lam or B raises (and so do NaN and inf)."""
    with pytest.raises(ValueError, match="lam"):
        Translation(ndim=1, lam=value)
    with pytest.raises(ValueError, match="B"):
        LinearRotor(B=value)


def test_zero_parameters_are_allowed():
    """Edge case: lam = 0 is the frozen-mass limit and is allowed here; a translation move on
    it is rejected later, at schedule validation (step 7.5). Likewise for B = 0."""
    system = System(2, translation=Translation(ndim=1, lam=0.0), rotation=LinearRotor(B=[0.0, 1.0]))
    np.testing.assert_array_equal(translation_of(system).lam_array(2), [0.0, 0.0])


def test_single_particle_is_allowed():
    """Edge case: N = 1."""
    system = System(1, rotation=LinearRotor(B=1.0))
    assert system.n_particles == 1
    np.testing.assert_array_equal(system.species_array(), [0])


@pytest.mark.parametrize(
    ("n", "error"), [(0, ValueError), (-2, ValueError), (2.0, TypeError), (True, TypeError)]
)
def test_bad_particle_count_raises(n, error):
    with pytest.raises(error, match="n_particles"):
        System(n, rotation=LinearRotor(B=1.0))


@pytest.mark.parametrize(("ndim", "error"), [(0, ValueError), (-1, ValueError), (2.5, TypeError)])
def test_bad_translation_ndim_raises(ndim, error):
    with pytest.raises(error, match="ndim"):
        Translation(ndim=ndim, lam=1.0)


def test_translation_checks_its_boundary():
    """A boundary that cannot describe ``ndim`` dimensions is rejected up front."""
    with pytest.raises(ValueError, match="ndim"):
        Translation(ndim=3, lam=1.0, boundary=PeriodicBox([1.0, 2.0]))
    with pytest.raises(TypeError, match="boundary"):
        Translation(ndim=3, lam=1.0, boundary="periodic")  # type: ignore[arg-type]  # deliberately wrong
    assert isinstance(Translation(ndim=2, lam=1.0).boundary, OpenBoundary)


def test_dofs_must_be_the_right_kind():
    with pytest.raises(TypeError, match="translation"):
        System(2, translation=LinearRotor(B=1.0))  # type: ignore[arg-type]  # deliberately wrong
    with pytest.raises(TypeError, match="rotation"):
        System(2, rotation=Translation(ndim=3, lam=1.0))  # type: ignore[arg-type]  # deliberately wrong


@pytest.mark.parametrize("bins", [1, 0, 2.5])
def test_bad_table_bins_raise(bins):
    with pytest.raises((ValueError, TypeError), match="n_table_bins"):
        LinearRotor(B=1.0, n_table_bins=bins)


def test_validate_can_be_called_again():
    system = System(2, rotation=LinearRotor(B=1.0))
    system.validate()


def test_system_is_immutable():
    system = System(2, rotation=LinearRotor(B=1.0))
    with pytest.raises(AttributeError):
        system.n_particles = 3  # type: ignore[misc]  # deliberately assigning a frozen field
    species = System(2, rotation=LinearRotor(B=1.0), species=[1, 0]).species
    assert isinstance(species, np.ndarray) and species.dtype == np.int64  # stored normalised
    with pytest.raises(ValueError):
        species[0] = 3


def test_system_lam_array_and_B_array_broadcast_scalars():
    """lam_array() / B_array() broadcast scalar lam and B to float64 arrays of length N."""
    system = System(4, translation=Translation(ndim=3, lam=0.5), rotation=LinearRotor(B=2.0))
    lam, b = system.lam_array(), system.B_array()
    np.testing.assert_array_equal(lam, np.full(4, 0.5))
    np.testing.assert_array_equal(b, np.full(4, 2.0))
    assert lam.dtype == np.float64 and b.dtype == np.float64
    assert lam.shape == (4,) and b.shape == (4,)


def test_system_lam_array_and_B_array_per_particle():
    """Per-particle lam and B come back unchanged, in order."""
    system = System(
        3,
        translation=Translation(ndim=2, lam=[0.5, 0.25, 1.0]),
        rotation=LinearRotor(B=np.array([1.0, 2.0, 3.0])),
    )
    np.testing.assert_array_equal(system.lam_array(), [0.5, 0.25, 1.0])
    np.testing.assert_array_equal(system.B_array(), [1.0, 2.0, 3.0])


def test_system_lam_array_and_B_array_are_zeros_for_absent_dof():
    """Without translation lam_array() is zeros(N); without rotation B_array() is zeros(N)."""
    rotation_only = System(3, rotation=LinearRotor(B=2.0))
    translation_only = System(2, translation=Translation(ndim=1, lam=0.5))
    for out, n in [(rotation_only.lam_array(), 3), (translation_only.B_array(), 2)]:
        np.testing.assert_array_equal(out, np.zeros(n))
        assert out.dtype == np.float64 and out.shape == (n,)


def test_system_lam_array_and_B_array_return_new_arrays():
    """Every call returns a fresh C-contiguous array: mutating one does not affect the
    system or later calls."""
    system = System(2, translation=Translation(ndim=1, lam=0.5), rotation=LinearRotor(B=2.0))
    lam, b = system.lam_array(), system.B_array()
    assert lam.flags.c_contiguous and b.flags.c_contiguous
    lam[0], b[1] = 99.0, 99.0
    assert system.lam_array() is not lam and system.B_array() is not b
    np.testing.assert_array_equal(system.lam_array(), [0.5, 0.5])
    np.testing.assert_array_equal(system.B_array(), [2.0, 2.0])
    empty = System(2, rotation=LinearRotor(B=1.0))
    zeros = empty.lam_array()
    zeros[:] = 5.0
    np.testing.assert_array_equal(empty.lam_array(), [0.0, 0.0])
