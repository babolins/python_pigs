"""Layer-3 golden-master tests: end-to-end physical observables vs. Fortran reference means.

Each test runs ``pigs.Simulation`` with a fixed seed and compares autocorrelation-corrected
block means against the stored Fortran reference means and binning error bars in
``tests/golden/data/*.npz`` using a combined two-sample z-test:

    |mean_py - mean_fortran| / sqrt(err_py^2 + err_fortran^2) < 4.0

Intentional algorithmic differences from ``legacy/polarpigs`` (PCG64 vs. MT19937, Rayleigh
vs. half-normal rotational proposals, interior-anchor Stage-0 bisection, wrapped-Gaussian
periodic image sums, Poisson-resummed rotor propagator tail) do not change the target path
distribution, so every physical observable must agree within statistical error.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from golden.test_golden_snapshots import build_simulation_for, load_golden

import pigs
from helpers.stats import binning_error

pytestmark = pytest.mark.slow

Z_LIMIT = 4.0


def _run_golden_simulation(
    name: str, *, seed: int, n_equil: int, n_blocks: int, sweeps_per_block: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run ``pigs`` on a golden system and return block-mean series ``(energy, pol)``."""
    data, meta = load_golden(name)
    sim_template, _ = build_simulation_for(name)
    p = meta["params"]
    has_rot = not p["t_only"]
    observables: list[pigs.Observable] = [pigs.MixedEnergy()]
    if has_rot:
        observables.append(pigs.Polarization())

    # Start from the first equilibrated snapshot so burn-in is minimal and deterministic.
    init_x = data["snap_x"][0] if not p["r_only"] else np.zeros((p["nslice"], p["np"], 0))
    init_u = data["snap_u"][0] if has_rot else np.zeros((p["nslice"], p["np"], 0))
    sim = pigs.Simulation(
        sim_template.system,
        sim_template.potential,
        sim_template.trial,
        sim_template.grid,
        action=sim_template.action,
        observables=observables,
        initial=(init_x, init_u),
        rng=seed,
    )
    sim.equilibrate(n_equil, tune=(name != "free_particle_1d_periodic"))
    energies = []
    pols = []
    with warnings.catch_warnings():
        if name.startswith("dipolar_chain_1d_"):
            # At tau=0.25 with C_dd=4*pi on N=5 dipoles, ~1% of accepted blocks cross
            # tau*(a-c) > ln 64; both codes evaluate the exact same 6th-order action here.
            warnings.filterwarnings(
                "ignore", message=".*coarse-dominated.*", category=RuntimeWarning
            )
        for block in sim.run(n_blocks=n_blocks, sweeps_per_block=sweeps_per_block):
            energies.append(block.means["energy"])
            if has_rot:
                pols.append(block.means["polarization"])
    return np.stack(energies), (np.stack(pols) if has_rot else None)


@pytest.mark.parametrize(
    ("name", "seed", "n_equil", "n_blocks", "sweeps_per_block"),
    [
        ("free_particle_1d_periodic", 9101, 50, 64, 10),
        ("ho_3d_primitive", 9102, 200, 256, 80),
        ("ho_3d_extrapolated", 9103, 200, 256, 80),
        ("periodic_potential_1d", 9104, 200, 256, 60),
        ("single_dipole", 9105, 200, 256, 80),
        ("dipolar_chain_1d_field", 9106, 200, 256, 80),
        ("dipolar_chain_1d_zero_field", 9107, 200, 512, 160),
    ],
)
def test_golden_observables_match_fortran(
    name: str, seed: int, n_equil: int, n_blocks: int, sweeps_per_block: int
) -> None:
    """End-to-end ``(V_c, T, E_mix)`` (and ``<u_z>`` for rotors) match Fortran within z < 4."""
    data, meta = load_golden(name)
    energies, pols = _run_golden_simulation(
        name, seed=seed, n_equil=n_equil, n_blocks=n_blocks, sweeps_per_block=sweeps_per_block
    )

    if name == "free_particle_1d_periodic":
        # Exact zero energy in both codes; assert tight numerical zero rather than 0/0 z-score.
        np.testing.assert_allclose(energies, 0.0, atol=1e-14)
        np.testing.assert_allclose(data["obs_energy_mean"], 0.0, atol=1e-14)
        return

    mean_py = energies.mean(axis=0)
    err_py = np.array([binning_error(energies[:, c]) for c in range(energies.shape[1])])
    mean_f = data["obs_energy_mean"]
    err_f = data["obs_energy_err"]
    combined_err = np.hypot(err_py, err_f)
    z_scores = np.abs(mean_py - mean_f) / combined_err
    assert np.all(z_scores < Z_LIMIT), (
        f"{name} energy mismatch vs Fortran: py={mean_py} +/- {err_py}, "
        f"fortran={mean_f} +/- {err_f}, z={z_scores}"
    )

    if pols is not None and not meta["params"]["t_only"]:
        p_mean_py = pols.mean(axis=0)
        p_err_py = np.array([binning_error(pols[:, c]) for c in range(pols.shape[1])])
        p_mean_f = data["obs_pol_mean"]
        p_err_f = data["obs_pol_err"]
        p_z = np.abs(p_mean_py - p_mean_f) / np.hypot(p_err_py, p_err_f)
        assert np.all(p_z < Z_LIMIT), (
            f"{name} polarization mismatch vs Fortran: py={p_mean_py} +/- {p_err_py}, "
            f"fortran={p_mean_f} +/- {p_err_f}, z={p_z}"
        )
