"""``pigs.testing.check_potential``: built-ins pass, one positive control per kind of mistake."""

import numpy as np
import pytest
from numba import njit

from pigs import LinearRotor, PeriodicBox, System, Translation
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)
from pigs.testing import check_potential


def make_system(n=3, ndim=2, rotation=True, boundary=None):
    return System(
        n,
        translation=Translation(ndim, 1.0, boundary) if ndim else None,
        rotation=LinearRotor(1.0) if rotation else None,
    )


def test_passes_for_every_builtin_and_a_single_particle(rng):
    s = rng.standard_normal((3, 3, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2
    cases = [
        (HarmonicTrap(1.0), make_system(rotation=False)),
        # A centred trap, open boundary (traps reject periodic boxes).
        (HarmonicTrap(1.0, [0.5, 0.0]), make_system()),
        (QuarticTrap(0.3), make_system(ndim=3, rotation=False)),
        (ExternalField(1.0, axis=[1.0, 1.0, 0.0]), make_system(ndim=0)),
        (DipoleDipole(1.0), make_system()),
        (DipoleDipole(1.0, fixed_axis=[0.0, 1.0, 1.0]), make_system(ndim=3, rotation=False)),
        (CouplingTensor(s), make_system(boundary=PeriodicBox(3.0))),
        (CouplingTensor(s), make_system(ndim=0)),
        (HarmonicTrap(1.0) + ExternalField(2.0) + DipoleDipole(1.0), make_system()),
        (Potential(), make_system()),
    ]
    for potential, system in cases:
        check_potential(potential, system, rng, n_trials=30)
    check_potential(HarmonicTrap(1.0), make_system(n=1, rotation=False), rng, n_trials=5)


def test_validation_errors_propagate(rng):
    with pytest.raises(ValueError, match="rotation"):
        check_potential(ExternalField(1.0), make_system(rotation=False), rng)


@njit(nogil=True)
def pair_depends_on_i(dr, ui, uj, i, j, species_i, species_j, params):
    return params[0] * i


@njit(nogil=True)
def pair_symmetric(dr, ui, uj, i, j, species_i, species_j, params):
    return params[0] * (i + j)


@njit(nogil=True)
def pair_nan_in_half_space(dr, ui, uj, i, j, species_i, species_j, params):
    return np.nan if dr[0] > 0.0 else 1.0


@njit(nogil=True)
def one_body_nan_in_half_space(x, u, p, species_p, params):
    return np.nan if x[0] > 0.0 else 0.0


def test_raises_for_an_asymmetric_pair_term(rng):
    params = np.array([1.0])
    check_potential(Potential(pair=pair_symmetric, params=params), make_system(), rng)
    with pytest.raises(AssertionError, match="symmetric"):
        check_potential(Potential(pair=pair_depends_on_i, params=params), make_system(), rng)


def test_raises_for_nan_in_part_of_configuration_space(rng):
    params = np.array([1.0])
    with pytest.raises(AssertionError, match="finite"):
        check_potential(Potential(pair=pair_nan_in_half_space, params=params), make_system(), rng)
    with pytest.raises(AssertionError, match="one_body"):
        check_potential(
            Potential(one_body=one_body_nan_in_half_space, params=params), make_system(), rng
        )


# --------------------------------------------------------------------- CustomPotential


@njit(nogil=True)
def slice_energy(x_s, u_s, species, params, e_out):
    n = x_s.shape[0]
    total = 0.0
    for p in range(n):
        e_out[p] = params[0] * x_s[p, 0] ** 2
        total += e_out[p]
    return total


@njit(nogil=True)
def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):
    return params[0] * xp[0] ** 2


@njit(nogil=True)
def particle_energy_wrong(x_s, u_s, p, xp, up, species, params, pair_out):
    return 2.0 * params[0] * xp[0] ** 2


@njit(nogil=True)
def slice_energy_nan(x_s, u_s, species, params, e_out):
    for p in range(x_s.shape[0]):
        e_out[p] = np.nan if x_s[p, 0] > 0.0 else 0.0
    return 0.0


def test_custom_potential_kernels_must_be_consistent_and_finite(rng):
    params = np.array([1.0])
    system = make_system(rotation=False)
    check_potential(CustomPotential(particle_energy, slice_energy, params=params), system, rng)
    wrong = CustomPotential(particle_energy_wrong, slice_energy, params=params)
    with pytest.raises(AssertionError, match="particle_energy"):
        check_potential(wrong, system, rng)
    with pytest.raises(AssertionError, match="finite"):
        check_potential(
            CustomPotential(particle_energy, slice_energy_nan, params=params), system, rng
        )
