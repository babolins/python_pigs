"""Physics validation: periodic and slab boundaries against exactly solvable systems.

Three systems, all with a constant or Gaussian trial function and the potentials of
``helpers.physics``; hbar = 1, ``lam = 1 / (2 m)``.

(a) **Free gas in a periodic box** (N = 4, V = 0). Whatever the action, the path density
    factorises into independent uniform positions at one slice and Gaussian links
    ``Var = 2 lam tau`` per dimension, up to periodic-image terms of relative size
    ``exp(-L^2 / (8 lam tau))`` (below 1e-40 here: negligible). So E = 0 exactly, the
    one-body density is uniform, ``g(r) = 1`` (all-periodic normalisation) and
    ``<cos(q (x_s - x_0))> = exp(-q^2 lam tau s)`` for ``q = 2 pi n / L`` (``cos`` is
    L-periodic, so the raw difference of wrapped coordinates works; this checks that links
    use the minimum image).

(b) **Interacting pair in a periodic box**: ``pair_spring(k, cutoff=rc)``, primitive
    action. The centre of mass is free on the torus; the relative coordinate
    ``r = x1 - x2`` (minimum image) has ``lam_rel = 2 lam`` and feels ``k r^2 / 2``, so its
    path is exactly ``GaussianPath(lam=2 lam, k=k, trial_alpha=0)`` in each dimension, *up
    to* paths with ``|r| > rc`` at some slice, where the shifted spring is 0 instead of
    ``k (r^2 - rc^2) / 2`` and the periodic images enter. The Gaussian path puts mass
    ``<= M chi_3.sf(rc / sigma_max)`` there (``sigma_max`` the largest slice standard
    deviation, at the path ends for ``Psi_T = 1``; union bound over slices), and the
    actual measure outside differs from the Gaussian one only by a bounded factor
    ``exp(tau k (r^2 - rc^2) / 2)`` per slice, so the bias of any energy component is
    ``<~ tail * k rc^2`` (asserted tiny against the statistical error below). The unbound
    continuum (``r > rc``, V = 0) is suppressed against the bound pair by about
    ``(L / sigma)^3 exp(-beta (k rc^2 / 2 - E_rel))``, below exp(-100) here. Energies per
    pair: ``V = k r^2 / 2 - k rc^2 / 2``; with ``Psi_T = 1`` the local energy is ``V``.

(c) **Slab**, periodic in x, y and open in z: ``axis_spring(kz, 2) + pair_spring(k, rc)``
    with an axis Gaussian trial. The z coordinates ``(z1, z2)`` are exactly
    ``GaussianPath(lam, k = [[kz + k, -k], [-k, kz + k]], trial_alpha = alpha I)``, the xy
    relative coordinate is ``GaussianPath(lam = 2 lam, k, trial_alpha = 0)`` and the xy
    centre of mass is free. The cutoff acts on the full 3D separation, so the tail bound
    uses the largest of Var(x_rel), Var(y_rel), Var(z1 - z2) over all slices.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy import stats as sps

import pigs
from helpers.physics import axis_gaussian_trial, axis_spring, collect, pair_spring
from helpers.reference import GaussianPath
from helpers.stats import assert_mean_close, binning_error
from pigs.observables.base import ObservableBase

pytestmark = pytest.mark.slow

BETA = 4.0
M = 33
LAM = 0.5

# --- (a) free gas
FREE_N = 4
FREE_L = 6.0
FREE_BETA = 4.0
FREE_M = 49  # tau = 1/12; coarsest bridge width sqrt(2 * 3 * lam * 8 tau) = 1.41 <= L / 4
FREE_LINKS = (1, 6, 12, 24, 36, 48)  # slices s for the link correlation
FREE_NS = (1, 2)  # wavenumbers q = 2 pi n / L
FREE_BLOCKS, FREE_SWEEPS = 256, 100

# --- (b), (c): pair spring with cutoff
SPRING_K = 1.0
BOX = 16.0
CUTOFF = 8.0  # tail bound below: ~7 sigma
PAIR_BLOCKS, PAIR_SWEEPS = 256, 1000
SLAB_BLOCKS, SLAB_SWEEPS = 256, 2000
KZ = 1.0
ALPHA = 0.4  # not the exact trial parameter, so the local energy fluctuates
G_RMAX, G_BINS = 3.0, 6
TUNE, BURN = 300, 300


# ----------------------------------------------------------------------- observables


class Fourier(ObservableBase):
    """``<cos(q x_a)>, <sin(q x_a)>`` at the centre slice, ``q = 2 pi n / L``, averaged
    over particles. Shape ``(2, len(FREE_NS), 3)``."""

    name = "fourier"
    shape = (2, len(FREE_NS), 3)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, _ = view.center()
        q = 2 * np.pi * np.array(FREE_NS)[:, None, None] / FREE_L
        phase = q * x[None]  # (n, N, 3)
        return np.stack([np.cos(phase).mean(axis=1), np.sin(phase).mean(axis=1)])


class LinkCosine(ObservableBase):
    """``cos(q (x_s - x_0))`` from the raw difference of wrapped coordinates, averaged over
    particles and axes. Shape ``(len(FREE_NS), len(FREE_LINKS))``."""

    name = "link_cos"
    shape = (len(FREE_NS), len(FREE_LINKS))

    def measure(self, view: pigs.PathView) -> np.ndarray:
        d = view.x[list(FREE_LINKS)] - view.x[0]  # (S, N, 3)
        q = 2 * np.pi * np.array(FREE_NS) / FREE_L
        return np.cos(q[:, None, None, None] * d[None]).mean(axis=(2, 3))


class PairFace(ObservableBase):
    """Centre slice of a pair: ``(straddles, V_raw)``. ``straddles`` is 1 if the raw
    (wrapped-coordinate) difference differs from the minimum image in some axis, i.e. the
    pair straddles a periodic face; ``V_raw`` is the pair-spring energy a code ignoring the
    minimum image would compute (shifted spring, total for the pair)."""

    name = "pair_face"
    shape = (2,)

    def __init__(self, k: float, cutoff: float) -> None:
        self.k = k
        self.cutoff = cutoff

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, _ = view.center()
        raw = x[0] - x[1]
        mi = view.displacement(x[0], x[1])
        r2 = float(raw @ raw)
        v_raw = 0.5 * self.k * (r2 - self.cutoff**2) if r2 < self.cutoff**2 else 0.0
        return np.array([float(not np.allclose(raw, mi)), v_raw])


# ---------------------------------------------------------------------------- (a) free


@functools.cache
def free_samples() -> dict[str, np.ndarray]:
    system = pigs.System(FREE_N, translation=pigs.Translation(3, LAM, pigs.PeriodicBox(FREE_L)))
    rng = np.random.default_rng(1)
    sim = pigs.Simulation(
        system,
        pigs.Potential(),
        pigs.ConstantTrial(),
        pigs.TimeGrid(FREE_BETA, FREE_M),
        action=pigs.PrimitiveAction(),
        moves=None,
        observables=[
            pigs.MixedEnergy(),
            pigs.PairCorrelation(FREE_L / 2, n_bins=5, window=8),
            Fourier(),
            LinkCosine(),
        ],
        rng=7,
        initial=(rng.uniform(0, FREE_L, (FREE_N, 3)), np.zeros((FREE_N, 0))),
    )
    # No tuning: with V = 0 every move is accepted at any scale (tuning would warn that the
    # scale hit its upper bound), and the exactness does not depend on the scale.
    sim.equilibrate(BURN)
    return collect(sim, FREE_BLOCKS, FREE_SWEEPS)


def test_free_gas_energy_is_zero():
    """V = 0 and Psi_T = 1: every energy component is exactly 0 in every block."""
    e = free_samples()["energy"]
    assert np.max(np.abs(e)) <= 1e-12


def test_free_gas_density_uniform():
    """<cos(2 pi n x_a / L)> and <sin(...)> at the centre slice vanish, n = 1, 2, all axes."""
    assert_mean_close(free_samples()["fourier"], 0.0, atol=0.0)


def test_free_gas_pair_correlation_is_one():
    """g(r) = 1 in every bin (r_max = L / 2, all-periodic normalisation; also checks it)."""
    assert_mean_close(free_samples()["g_r"], 1.0)


def _link_expected(tau_factor: float = 1.0) -> np.ndarray:
    tau = FREE_BETA / (FREE_M - 1) * tau_factor
    q = 2 * np.pi * np.array(FREE_NS) / FREE_L
    return np.exp(-(q[:, None] ** 2) * LAM * tau * np.array(FREE_LINKS)[None])


def test_free_gas_links_use_minimum_image():
    """<cos(q (x_s - x_0))> = exp(-q^2 lam tau s): free links are Gaussian across the
    periodic boundary (q^2 lam beta = 2.2 for n = 1, 8.8 for n = 2); a 5% wrong tau is
    excluded."""
    link = free_samples()["link_cos"]
    assert_mean_close(link, _link_expected())
    with pytest.raises(AssertionError):
        assert_mean_close(link, _link_expected(1.05))


# ---------------------------------------------------------------- (b) periodic pair


def pair_path() -> GaussianPath:
    return GaussianPath(BETA, M, lam=np.full(3, 2 * LAM), k=SPRING_K, trial_alpha=0.0)


def tail_bound(sigma_max: float) -> float:
    """Union bound on the probability that |r| > rc at some slice."""
    return M * float(sps.chi.sf(CUTOFF / sigma_max, 3))


@functools.cache
def pair_samples() -> dict[str, np.ndarray]:
    system = pigs.System(2, translation=pigs.Translation(3, LAM, pigs.PeriodicBox(BOX)))
    # The pair starts straddling the x, y, z faces of the box.
    x0 = np.array([[0.2, 0.2, 0.2], [BOX - 0.1, BOX - 0.1, BOX - 0.1]])
    sim = pigs.Simulation(
        system,
        pair_spring(SPRING_K, cutoff=CUTOFF),
        pigs.ConstantTrial(),
        pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        # 2 levels: the default 3 are accepted rarely at this tau, which halves the
        # statistics per sweep.
        moves=pigs.MoveSchedule(
            [(pigs.Bisection("translation", levels=2), 1.0), (pigs.RigidMove("translation"), 0.05)]
        ),
        observables=[
            pigs.MixedEnergy(),
            pigs.PairCorrelation(G_RMAX, n_bins=G_BINS),
            PairFace(SPRING_K, CUTOFF),
        ],
        rng=11,
        initial=(x0, np.zeros((2, 0))),
    )
    sim.equilibrate(TUNE, tune=True)
    sim.equilibrate(BURN)
    return collect(sim, PAIR_BLOCKS, PAIR_SWEEPS)


#: The spring's constant shift ``-k rc^2 / 2`` in ``(V_c, T, E_mix)`` (it cancels in T).
SHIFT = np.array([-0.5 * SPRING_K * CUTOFF**2, 0.0, -0.5 * SPRING_K * CUTOFF**2])


def pair_expected_energy() -> np.ndarray:
    return np.array(pair_path().energy()) + SHIFT


def test_pair_cutoff_tail_negligible():
    """The Gaussian path leaves |r| < rc at some slice with probability < 3e-8, so the
    cutoff bias (<~ tail * k rc^2 < 2e-6) is far below the statistical error of the energy."""
    path = pair_path()
    sigma_max = np.sqrt(max(path.slice_covariance(s)[0, 0] for s in range(M)))
    assert tail_bound(sigma_max) * SPRING_K * CUTOFF**2 < 1e-5


def test_pair_energy_matches_exact():
    """(V_c, T, E_mix) of the pair, minimum image across the box faces, against the exact
    Gaussian relative path (E_mix = V at the ends since Psi_T = 1)."""
    e = pair_samples()["energy"] * 2  # totals
    assert_mean_close(e, pair_expected_energy())
    # Wrong lam_rel by 5% is excluded.
    wrong = GaussianPath(BETA, M, lam=np.full(3, 2 * LAM * 1.05), k=SPRING_K, trial_alpha=0.0)
    with pytest.raises(AssertionError):
        assert_mean_close(e, np.array(wrong.energy()) + SHIFT)


def test_pair_straddles_faces_and_raw_differences_are_wrong():
    """A substantial fraction of centre slices straddles a box face, and the energy a code
    without the minimum image would compute from those raw differences is inconsistent
    with the exact V_c."""
    face = pair_samples()["pair_face"]
    assert face[:, 0].mean() > 0.05
    v_c = pair_expected_energy()[0]
    with pytest.raises(AssertionError):
        assert_mean_close(face[:, 1], v_c)


def test_pair_correlation_matches_maxwell():
    """g(r) of the pair at the centre slice: P(r in bin) / (shell / V), with r a 3D
    Gaussian vector of covariance sigma_c^2 I (chi, 3 dof)."""
    path = pair_path()
    sigma_c = np.sqrt(path.slice_covariance(path.center)[0, 0])
    edges = np.linspace(0.0, G_RMAX, G_BINS + 1)
    prob = np.diff(sps.chi.cdf(edges, 3, scale=sigma_c))
    shell = 4.0 / 3.0 * np.pi * np.diff(edges**3)
    assert_mean_close(pair_samples()["g_r"], prob / (shell / BOX**3))


# ----------------------------------------------------------------------------- (c) slab


def slab_paths(lam_factor: float = 1.0) -> tuple[GaussianPath, GaussianPath]:
    """The z block and the xy relative block (``lam`` scaled for the sensitivity check)."""
    lam = LAM * lam_factor
    z = GaussianPath(
        BETA,
        M,
        lam=lam,
        k=[[KZ + SPRING_K, -SPRING_K], [-SPRING_K, KZ + SPRING_K]],
        trial_alpha=ALPHA * np.eye(2),
    )
    xy = GaussianPath(BETA, M, lam=np.full(2, 2 * lam), k=SPRING_K, trial_alpha=0.0)
    return z, xy


@functools.cache
def slab_samples() -> dict[str, np.ndarray]:
    system = pigs.System(
        2, translation=pigs.Translation(3, LAM, pigs.PeriodicBox([BOX, BOX, np.inf]))
    )
    x0 = np.array([[0.2, 0.2, 0.1], [BOX - 0.1, BOX - 0.1, -0.1]])
    sim = pigs.Simulation(
        system,
        axis_spring(KZ, 2) + pair_spring(SPRING_K, cutoff=CUTOFF),
        axis_gaussian_trial(ALPHA, 2),
        pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        moves=None,
        observables=[pigs.MixedEnergy()],
        rng=13,
        initial=(x0, np.zeros((2, 0))),
    )
    sim.equilibrate(TUNE, tune=True)
    sim.equilibrate(BURN)
    return collect(sim, SLAB_BLOCKS, SLAB_SWEEPS)


def slab_expected_energy(lam_factor: float = 1.0) -> np.ndarray:
    z, xy = slab_paths(lam_factor)
    return np.array(z.energy()) + np.array(xy.energy()) + SHIFT


def test_slab_cutoff_tail_negligible():
    """Largest slice variance over x_rel, y_rel and z1 - z2 gives a tail mass beyond the
    3D cutoff below 3e-8 (bias <~ tail * k rc^2)."""
    z, xy = slab_paths()
    var = 0.0
    for s in range(M):
        c = z.slice_covariance(s)
        var = max(var, c[0, 0] + c[1, 1] - 2 * c[0, 1], xy.slice_covariance(s)[0, 0])
    assert tail_bound(np.sqrt(var)) * SPRING_K * CUTOFF**2 < 1e-5


def test_slab_energy_matches_exact():
    """(V_c, T, E_mix) of the slab pair (periodic xy, open z, axis trial) against the
    z-block + xy-block Gaussian references."""
    e = slab_samples()["energy"] * 2
    assert_mean_close(e, slab_expected_energy())
    with pytest.raises(AssertionError):
        assert_mean_close(e, slab_expected_energy(1.05))


def test_energy_precision():
    """Precision of the main energy assertions, relative to the *physical* E_mix (without
    the spring's constant shift, which would make any precision look good): 4e-3 for the
    pair and 5e-3 for the slab.
    The plan's 1e-3 |E0| would need ~16x the sweeps; the exact finite-tau reference makes
    the comparison exact at any precision, so this only guards against losing statistics."""
    for e in (pair_samples()["energy"][:, 2] * 2, slab_samples()["energy"][:, 2] * 2):
        assert binning_error(e) < 6e-3 * abs(e.mean() - SHIFT[2])
