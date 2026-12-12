"""High-precision Python-side checks of the free linear-rotor propagator: 2D spherical
convolution (composition law across the series/integral hand-over) and linear-interpolation
error bound.

Unit tests for ``required_lmax``, invalid arguments, series-vs-integral agreement,
normalisation, Legendre moments, monotonicity, and ``interpolate`` edge cases live in CTest
(``cpp/tests/test_rotor_propagator.cpp``).
"""

import importlib
import math
from typing import Any

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

pigs_core: Any = importlib.import_module("pigs._core")
core: Any = pigs_core.testing


def density(cos_gamma, B_tau):
    return np.exp(core.log_density(np.asarray(cos_gamma, dtype=float), B_tau))


@pytest.mark.parametrize("B_tau", [0.005, 0.05])
def test_composition(B_tau):
    """rho(2 tau) is rho(tau) convolved with rho(tau) on the sphere. At B tau = 0.005 the
    tails come from the integral form and the peak from the series, so the check also
    covers the hand-over between them."""
    x, wx = leggauss(240)
    theta = 0.5 * np.pi * (x + 1)
    w_theta = 0.5 * np.pi * wx * np.sin(theta)
    n_phi = 240
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    w = np.stack([st * np.cos(phi), st * np.sin(phi), np.broadcast_to(ct, (theta.size, n_phi))], -1)
    weights = w_theta[:, None] * (2 * np.pi / n_phi)
    rho_z = density(w[..., 2], B_tau)
    for gamma in [0.0, 0.3, 0.7, 1.2]:
        v = np.array([math.sin(gamma), 0.0, math.cos(gamma)])
        convolved = np.sum(weights * rho_z * density(w @ v, B_tau))
        expected = density(np.array([math.cos(gamma)]), 2 * B_tau)[0]
        assert convolved == pytest.approx(expected, rel=1e-8), gamma


def test_interpolation_obeys_second_derivative_error_bound(rng):
    """Linear interpolation error on the propagator table stays within h^2 / 8 max |f''| away
    from the antipode."""
    n_bins, B_tau = 500, 0.01
    y = pigs_core.rotor_propagator_table(np.array([B_tau]), n_bins)[0]
    h = 2.0 / (n_bins - 1)
    points = rng.uniform(-0.9, 1.0, 400)
    got = np.array([core.interpolate(y, p) for p in points])
    second = np.abs(np.diff(y, 2)) / h**2
    bins = np.clip(((points + 1) / h).astype(int), 1, n_bins - 3)
    bound = h**2 / 8 * np.maximum(second[bins - 1], second[np.minimum(bins, n_bins - 3)]) * 1.5
    assert np.all(np.abs(got - core.log_density(points, B_tau)) <= bound + 1e-12)
