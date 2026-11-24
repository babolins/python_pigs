"""Physics regression: 3D isotropic harmonic oscillator, N = 4 non-interacting particles.

System: ``lam = 1/2`` (hbar = m = 1), ``HarmonicTrap(1.0)``, so ``omega = 1`` and
``E_0 = 3 omega / 2 = 3/2`` per particle (6 in total). The particles do not interact and
the trap is isotropic, so every reference factorises over the ``N d`` coordinates.

Configurations (each built and sampled once per module):

A. ``GaussianTrial(0.4)`` (not the exact 0.5) with the primitive action at ``beta = 4``.
   Exact at finite ``tau`` through ``GaussianPath``: all three energy components and the
   radial density of the centre slice, which is isotropic Gaussian, so ``r`` is a scaled
   chi-3 variable. The centre density is also compared (deterministically) with
   ``|psi_0|^2``.
B. ``ExponentialTrial(alpha)`` with the (default) extrapolated action: ``E_mix`` against
   ``E_0``. No finite-``tau`` reference exists, so the systematic errors are bounded:

   * ``beta``: ``0 <= E_mix(beta) - E_0 <= exp(-beta Delta) (<H>_T - E_0) / |c0|^2``
     with ``Delta = 2 omega`` (the trial is spherically symmetric, so it only overlaps
     s states: gap 2 omega to the first excited one). For ``exp(-alpha r)`` in 3D,
     ``<T> = lam alpha^2``, ``<r^2> = 3 / alpha^2`` and ``c0`` is a radial quadrature.
     The N-particle trial is a product, so ``<H>_T - E_0`` is N times the single-particle
     excess and ``|c0|^2 = c0_1^(2N)``.
   * ``tau``: an order-of-magnitude estimate, not a bound: the change of the 1D
     oscillator's ``E_mix`` (exact transfer matrix, extrapolated action, Gaussian trial) from
     ``tau`` to ``tau / 2``, times the number of coordinates (6th-order action: the
     change is the error at ``tau`` to within a few percent).
C. Mixture ``lam = (1/2, 1/2, 1/4, 1/4)``, ``GaussianTrial(0.4)``, primitive action:
   total energy from ``GaussianPath`` with per-coordinate ``lam``, and per-species mixed
   local energies computed analytically from the end slices by a test-local observable.
D. Smallest valid ``M = 3`` with the primitive action (the default schedule: one
   bisection level), exact through ``GaussianPath``.

A-C use 2-level bisection plus rigid moves: at ``tau = 0.125`` the default 3-level
bisection is accepted only ~0.15 of the time in 3D (at its natural widths), which slows the
chain too much for these statistics.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy import integrate, stats

import pigs
from helpers.physics import collect
from helpers.reference import EXTRAPOLATED, GaussianPath, TransferMatrix
from helpers.stats import DEFAULT_ALPHA, assert_mean_close, binning_analysis

pytestmark = pytest.mark.slow

N = 4
NDIM = 3
LAM = 0.5
K = 1.0
OMEGA = float(np.sqrt(2 * LAM * K))
E0_PER_PARTICLE = 0.5 * NDIM * OMEGA
E0 = N * E0_PER_PARTICLE
EXACT_ALPHA = float(np.sqrt(K / (8 * LAM)))  # 0.5
Z_WRONG = 3.9  # a wrong reference must be rejected at least this strongly

N_TUNE = 2000
N_BURN = 4000
N_BLOCKS = 400

# A: Gaussian trial off the exact value, primitive action.
A_ALPHA = 0.4
A_BETA = 4.0
A_M = 33
A_SWEEPS_PER_BLOCK = 1000  # 400k sweeps
R_MAX = 3.0
N_BINS = 12

# B: exponential trial, extrapolated action.
B_ALPHA = 0.8
B_BETA = 5.0
B_M = 41  # tau = 0.125 (extrapolated action needs (M - 1) % 8 == 0)
B_SWEEPS_PER_BLOCK = 2500  # 1M sweeps
B_N_BURN = 10_000
B_SE_TARGET = 1e-3 * E0  # 6e-3 on the total energy

# C: mixture of two masses.
C_LAM = np.array([0.5, 0.5, 0.25, 0.25])
C_SWEEPS_PER_BLOCK = 1000  # 400k sweeps

# D: smallest valid M.
D_BETA = 2.0  # tau = 1: coarse, so that M = 3 differs visibly from M = 5
D_M = 3
D_SWEEPS_PER_BLOCK = 1000
D_N_BURN = 5000


# --------------------------------------------------------------------- builders


def _system(lam) -> pigs.System:
    return pigs.System(N, translation=pigs.Translation(NDIM, lam))


def _empty_orientations() -> np.ndarray:
    return np.zeros((N, 0))


def _simulate(
    lam,
    trial: pigs.TrialWavefunction,
    beta: float,
    n_slices: int,
    action: pigs.PrimitiveAction | pigs.ExtrapolatedAction,
    moves: pigs.MoveSchedule | None,
    observables: list,
    seed: int,
    initial=None,
    n_burn: int = N_BURN,
    tune: bool = True,
) -> pigs.Simulation:
    sim = pigs.Simulation(
        _system(lam),
        pigs.HarmonicTrap(K),
        trial,
        pigs.TimeGrid(beta, n_slices),
        action=action,
        moves=moves,
        observables=observables,
        rng=seed,
        initial=initial,
    )
    if tune:
        sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(n_burn)
    return sim


def _moves(levels: int) -> pigs.MoveSchedule:
    """Bisection with ``levels`` plus rigid moves (configurations A-C)."""
    return pigs.MoveSchedule(
        [
            (pigs.Bisection("translation", levels=levels), 1.0),
            (pigs.RigidMove("translation"), 0.1),
        ]
    )


# ------------------------------------------------------------------ configuration A


@functools.cache
def _samples_a() -> dict[str, np.ndarray]:
    sim = _simulate(
        LAM,
        pigs.GaussianTrial(A_ALPHA),
        A_BETA,
        A_M,
        pigs.PrimitiveAction(),
        _moves(2),
        [pigs.MixedEnergy(), pigs.RadialDensity(R_MAX, N_BINS)],
        seed=1001,
    )
    return collect(sim, N_BLOCKS, A_SWEEPS_PER_BLOCK)


def _path_a(**changes) -> GaussianPath:
    args = {"beta": A_BETA, "n_slices": A_M, "lam": LAM, "k": K, "trial_alpha": A_ALPHA}
    args.update(changes)
    return GaussianPath(**args)


def _expected_energy(path: GaussianPath) -> np.ndarray:
    """``(V_c, T, E_mix)`` per particle for ``N`` identical particles of ``path`` (which is
    the one-coordinate path, repeated ``N d`` times)."""
    return np.array(path.energy()) * (N * NDIM) / N


def test_energy_components_gaussian_trial():
    """All three per-particle energies (V_c, T, E_mix) match the exact finite-tau path
    distribution for a non-exact Gaussian trial; the reference with ``lam`` 5% too large
    is rejected by the same samples."""
    energy = _samples_a()["energy"]
    assert_mean_close(energy, _expected_energy(_path_a()), alpha=DEFAULT_ALPHA / 2)
    assert _max_abs_z(energy, _expected_energy(_path_a(lam=1.05 * LAM))) > Z_WRONG


def _max_abs_z(series: np.ndarray, expected: np.ndarray | float) -> float:
    flat = series.reshape(len(series), -1)
    z = [
        (flat[:, c].mean() - e) / binning_analysis(flat[:, c]).error
        for c, e in enumerate(np.ravel(expected))
    ]
    return float(np.max(np.abs(z)))


def _radial_bin_probabilities(variance: float) -> np.ndarray:
    """Probability of each ``RadialDensity`` bin for an isotropic Gaussian with per-
    coordinate ``variance`` (``r`` is chi-3 distributed, scaled by ``sqrt(variance)``)."""
    edges = np.linspace(0.0, R_MAX, N_BINS + 1)
    cdf = stats.chi(NDIM, scale=np.sqrt(variance)).cdf(edges)
    return np.diff(cdf)


def _shell_volumes() -> np.ndarray:
    edges = np.linspace(0.0, R_MAX, N_BINS + 1)
    return 4.0 * np.pi / 3.0 * np.diff(edges**3)


def test_radial_density_matches_exact_centre_marginal():
    """The centre-slice radial density of the Gaussian-trial run equals ``N P(bin) / shell``
    for the exact centre marginal (Holm across the bins, one call)."""
    density = _samples_a()["radial_density"]
    path = _path_a()
    center = path.slice_covariance(path.center)[0, 0]  # per-coordinate variance
    expected = N * _radial_bin_probabilities(center) / _shell_volumes()
    assert_mean_close(density, expected, alpha=DEFAULT_ALPHA / 2)
    wrong_path = _path_a(lam=1.05 * LAM)
    wrong_var = wrong_path.slice_covariance(wrong_path.center)[0, 0]
    wrong = N * _radial_bin_probabilities(wrong_var) / _shell_volumes()
    assert _max_abs_z(density, wrong) > Z_WRONG


# Deterministic: how close is the exact finite-tau centre density to |psi_0|^2?
GS_VARIANCE = 1.0 / (4.0 * EXACT_ALPHA)  # |psi_0|^2 = exp(-2 alpha r^2): variance 1/(4 alpha)


def test_centre_density_close_to_ground_state():
    """The plan's "radial density against |psi_0|^2": the sampled centre density matches
    the exact finite-tau centre marginal (above), which is a Gaussian whose per-coordinate
    variance is within 0.5% of the ground state's 1/2 (it is +0.22%: +0.40% from the
    finite beta with the non-exact trial, -0.19% from the finite tau)."""
    path = _path_a()
    variance = path.slice_covariance(path.center)[0, 0]
    assert abs(variance / GS_VARIANCE - 1.0) < 5e-3


# ------------------------------------------------------------------ configuration B


def _exponential_overlap() -> float:
    """``c0^2`` for one particle: ``exp(-alpha r)`` against the oscillator ground state
    ``exp(-alpha_0 r^2)``, both normalised (radial quadrature, measure ``r^2 dr``)."""

    def inner(f, g):
        return integrate.quad(lambda r: r * r * f(r) * g(r), 0.0, np.inf)[0]

    def trial(r):
        return np.exp(-B_ALPHA * r)

    def ground(r):
        return np.exp(-EXACT_ALPHA * r * r)

    return inner(trial, ground) ** 2 / (inner(trial, trial) * inner(ground, ground))


def _beta_bound() -> float:
    """Upper bound on ``E_mix(beta) - E_0`` (total energy) for configuration B."""
    t = LAM * B_ALPHA**2  # <T> of exp(-alpha r) in 3D
    v = 0.5 * K * 3.0 / B_ALPHA**2  # K <r^2> / 2
    excess = N * (t + v - E0_PER_PARTICLE)
    c0_sq = _exponential_overlap() ** N
    return float(np.exp(-B_BETA * 2.0 * OMEGA) * excess / c0_sq)


def _tau_estimate() -> float:
    """Order-of-magnitude estimate of the tau error of E_mix (total): the 1D oscillator with
    the extrapolated action and a Gaussian trial, ``E_mix(tau) - E_mix(tau / 2)`` at the
    same beta, times the number of coordinates."""

    def e_mix(n_slices: int) -> float:
        a = A_ALPHA
        tm = TransferMatrix.translation_1d(
            lam=LAM,
            potential=lambda x: 0.5 * K * x**2,
            log_psi=lambda x: -a * x**2,
            local_energy=lambda x: LAM * (2 * a - 4 * a**2 * x**2) + 0.5 * K * x**2,
            beta=B_BETA,
            n_slices=n_slices,
            action=EXTRAPOLATED,
        )
        return tm.energy()[2]

    return abs(e_mix(B_M) - e_mix(2 * B_M - 1)) * N * NDIM


def _initial_b() -> tuple[np.ndarray, np.ndarray]:
    """Positions off the origin (``ExponentialTrial.kinetic_local`` is +inf there)."""
    x = np.random.default_rng(1002).normal(size=(N, NDIM))
    return x, _empty_orientations()


@functools.cache
def _samples_b() -> dict[str, np.ndarray]:
    sim = _simulate(
        LAM,
        pigs.ExponentialTrial(B_ALPHA),
        B_BETA,
        B_M,
        pigs.ExtrapolatedAction(),
        _moves(2),
        [pigs.MixedEnergy()],
        seed=1003,
        initial=_initial_b(),
        n_burn=B_N_BURN,
    )
    return collect(sim, N_BLOCKS, B_SWEEPS_PER_BLOCK)


def test_exponential_trial_energy():
    """``E_mix`` of the exponential trial with the extrapolated action agrees with
    ``E_0 = 3/2`` per particle, with the systematic beta error bounded rigorously and the
    tau error estimated, both below 0.2 x the statistical error."""
    energy = _samples_b()["energy"][:, 2]
    beta_bound = _beta_bound()
    tau_error = _tau_estimate()
    result = assert_mean_close(energy, E0_PER_PARTICLE, alpha=DEFAULT_ALPHA / 2)
    se_total = N * float(result.error)
    assert se_total <= B_SE_TARGET
    # The beta error is one-sided (E_mix >= E_0) and below its bound.
    assert beta_bound < 0.2 * se_total, (beta_bound, se_total)
    assert tau_error < 0.2 * se_total, (tau_error, se_total)


def test_exponential_trial_rejects_wrong_energy():
    """The same samples are inconsistent with E_0 shifted by 2% (a plausible mistake such as
    a wrong ``lam`` or trap constant)."""
    energy = _samples_b()["energy"][:, 2]
    assert _max_abs_z(energy, 1.02 * E0_PER_PARTICLE) > Z_WRONG


# ------------------------------------------------------------------ configuration C


class SpeciesMixedEnergy:
    """Mixed local energy of each species, per particle of the species, from the two ends:
    ``E_L,i = lam_i (2 alpha d - 4 alpha^2 |x_i|^2) + K |x_i|^2 / 2`` for the Gaussian trial
    ``exp(-alpha |x|^2)`` in the trap ``K``. Species ``s`` is ``species == s``."""

    name = "species_energy"

    def __init__(self, lam: np.ndarray, species: np.ndarray, alpha: float) -> None:
        self.lam = np.asarray(lam, dtype=float)
        self.species = np.asarray(species)
        self.alpha = alpha
        self.shape = (int(self.species.max()) + 1,)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x = np.asarray(view.x)
        r2 = 0.5 * (np.sum(x[0] ** 2, axis=-1) + np.sum(x[-1] ** 2, axis=-1))  # (N,)
        a = self.alpha
        # E_L is linear in |x|^2, so averaging |x|^2 over the ends averages E_L.
        e_l = self.lam * (2 * a * x.shape[-1] - 4 * a * a * r2) + 0.5 * K * r2
        return np.array([e_l[self.species == s].mean() for s in range(self.shape[0])])


C_SPECIES = np.array([0, 0, 1, 1])


@functools.cache
def _samples_c() -> dict[str, np.ndarray]:
    sim = _simulate(
        C_LAM,
        pigs.GaussianTrial(A_ALPHA),
        A_BETA,
        A_M,
        pigs.PrimitiveAction(),
        _moves(2),
        [pigs.MixedEnergy(), SpeciesMixedEnergy(C_LAM, C_SPECIES, A_ALPHA)],
        seed=1004,
    )
    return collect(sim, N_BLOCKS, C_SWEEPS_PER_BLOCK)


def _path_c(lam: np.ndarray) -> GaussianPath:
    return GaussianPath(A_BETA, A_M, lam=np.repeat(lam, NDIM), k=K, trial_alpha=A_ALPHA)


def _species_energy(path: GaussianPath, lam: np.ndarray) -> np.ndarray:
    """Mixed local energy per particle of each species from ``path``'s per-coordinate
    variances at the two ends."""
    lam_c = np.repeat(lam, NDIM)
    var = 0.5 * (np.diag(path.slice_covariance(0)) + np.diag(path.slice_covariance(A_M - 1)))
    e_coord = lam_c * (2 * A_ALPHA - 4 * A_ALPHA**2 * var) + 0.5 * K * var
    per_particle = e_coord.reshape(N, NDIM).sum(axis=1)
    return np.array([per_particle[C_SPECIES == s].mean() for s in (0, 1)])


def test_mixture_total_energy():
    """The three per-particle energies of a two-mass mixture match ``GaussianPath`` with
    per-coordinate ``lam``; the reference for equal masses (the mean ``lam``) is rejected."""
    energy = _samples_c()["energy"]
    path = _path_c(C_LAM)
    expected = np.array(path.energy()) / N
    assert_mean_close(energy, expected, alpha=DEFAULT_ALPHA / 2)
    # (swapping the masses between particles leaves the total unchanged: all particles feel
    # the same trap, so compare with a mixture-blind reference at the mean lam.)
    mean_lam = np.array(_path_c(np.full(N, C_LAM.mean())).energy()) / N
    assert _max_abs_z(energy, mean_lam) > Z_WRONG


def test_mixture_per_species_energy():
    """Each species' mixed local energy matches the exact per-coordinate values; the
    swapped-species reference is rejected."""
    series = _samples_c()["species_energy"]
    assert_mean_close(series, _species_energy(_path_c(C_LAM), C_LAM), alpha=DEFAULT_ALPHA / 2)
    wrong = _species_energy(_path_c(C_LAM[::-1]), C_LAM[::-1])
    assert _max_abs_z(series, wrong) > Z_WRONG


# ------------------------------------------------------------------ configuration D


@functools.cache
def _samples_d() -> dict[str, np.ndarray]:
    sim = _simulate(
        LAM,
        pigs.GaussianTrial(A_ALPHA),
        D_BETA,
        D_M,
        pigs.PrimitiveAction(),
        None,  # the default schedule: one bisection level at M = 3
        [pigs.MixedEnergy()],
        seed=1005,
        # Not tuned: at tau = 1 the bisection is accepted ~3%, so tuning (rightly) warns
        # "use fewer levels"; exactness does not depend on the efficiency.
        tune=False,
        n_burn=D_N_BURN,
    )
    return collect(sim, N_BLOCKS, D_SWEEPS_PER_BLOCK)


def test_smallest_valid_m():
    """With M = 3 (one free bead between the two ends, centre = the middle bead) the energy
    components match the exact path distribution at tau = beta / 2."""
    path = GaussianPath(D_BETA, D_M, lam=LAM, k=K, trial_alpha=A_ALPHA)
    expected = np.array(path.energy()) * NDIM
    energy = _samples_d()["energy"]
    assert_mean_close(energy, expected, alpha=DEFAULT_ALPHA / 2)
    wrong = np.array(GaussianPath(D_BETA, 5, lam=LAM, k=K, trial_alpha=A_ALPHA).energy()) * NDIM
    assert _max_abs_z(energy, wrong) > Z_WRONG
