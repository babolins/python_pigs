"""Layer-1 golden-master tests: deterministic Fortran snapshots vs. ``pigs``.

Each ``.npz`` file in ``tests/golden/data/`` stores 8 equilibrated configurations produced by
``legacy/polarpigs`` together with full-precision evaluations of physical quantities that are
pure functions of a path configuration:

- per-slice potential energy ``V_s``;
- per-particle mixed energy ``(V_c, T, E_mix)`` via :class:`pigs.MixedEnergy`;
- minimum-image pair displacements (including worldlines crossing periodic boundaries);
- free translational and free rotational link log-ratios;
- 2nd-order primitive and 6th-order extrapolated potential action log-ratios across full paths
  and sub-ranges straddling 4-slice block boundaries.

All comparisons use ``rtol=1e-11`` (with ``atol=1e-12`` for values near zero) to allow only
float64 rounding differences between Fortran and C++/Python.
"""

from __future__ import annotations

import functools
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs

DATA_DIR = Path(__file__).resolve().parent / "data"
ALL_SYSTEMS = (
    "free_particle_1d_periodic",
    "ho_3d_primitive",
    "ho_3d_extrapolated",
    "periodic_potential_1d",
    "single_dipole",
    "dipolar_chain_1d_field",
    "dipolar_chain_1d_zero_field",
)

# Tolerance: float64 rounding between Fortran and C++ over O(10) terms (~1e-15 observed).
RTOL = 1e-11
ATOL = 1e-12


@njit(nogil=True)
def _periodic_cos2_v(x, u, p, species_p, params):
    """``V(x) = v_0 cos^2(freq * x_0)`` matching ``legacy/polarpigs/periodic_potential.f90``."""
    c = math.cos(x[0] * params[1])
    return params[0] * c * c


@njit(nogil=True)
def _periodic_trial_val(x, u, p, species_p, params):
    """``ln Psi_T(x) = ln(1 + a_wf sin^2(freq * x_0))``."""
    s = math.sin(x[0] * params[1])
    return math.log(1.0 + params[0] * s * s)


@njit(nogil=True)
def _periodic_trial_derivs(x, u, p, species_p, params, grad_x, grad_u):
    """First and second derivatives of ``ln(1 + a_wf sin^2(freq * x_0))``."""
    a, freq = params[0], params[1]
    s = math.sin(x[0] * freq)
    denom = 1.0 + a * s * s
    g = a * freq * math.sin(2.0 * freq * x[0]) / denom
    grad_x[0] += g
    # d^2(ln f)/dx^2 = f''/f - (f'/f)^2 = 2 a freq^2 cos(2 freq x) / f - g^2
    lap = 2.0 * a * freq * freq * math.cos(2.0 * freq * x[0]) / denom - g * g
    return lap, 0.0


def load_golden(name: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    raw = np.load(DATA_DIR / f"{name}.npz")
    data = {k: raw[k] for k in raw.files}
    meta = json.loads(str(data["metadata_json"]))
    return data, meta


@functools.cache
def build_simulation_for(name: str) -> tuple[pigs.Simulation, pigs.MixedEnergy]:
    """Construct the matching ``pigs.Simulation`` and bound ``MixedEnergy`` for a golden system."""
    _, meta = load_golden(name)
    p = meta["params"]
    pv = meta["probvars"]
    m_slices = int(p["nslice"])
    n_part = int(p["np"])
    grid = pigs.TimeGrid(float(p["beta"]), m_slices)
    action = (
        pigs.PrimitiveAction() if meta["action"] == "primitive_2nd" else pigs.ExtrapolatedAction()
    )

    if name in ("ho_3d_primitive", "ho_3d_extrapolated"):
        system = pigs.System(n_part, translation=pigs.Translation(3, float(p["lambda"])))
        potential: Any = pigs.HarmonicTrap(float(pv["mass"]) * float(pv["omega"]) ** 2)
        trial: Any = pigs.ExponentialTrial(float(pv["a_wf"]))
    elif name in ("free_particle_1d_periodic", "periodic_potential_1d"):
        length = float(p["side"][0])
        freq = int(pv["sites"]) * math.pi / length
        system = pigs.System(
            n_part,
            translation=pigs.Translation(1, float(p["lambda"]), boundary=pigs.PeriodicBox(length)),
        )
        if float(pv["v_0"]) == 0.0:
            potential = pigs.Potential()
        else:
            potential = pigs.Potential(
                one_body=_periodic_cos2_v, params=np.array([float(pv["v_0"]), freq])
            )
        if float(pv["a_wf"]) == 0.0:
            trial = pigs.TrialWavefunction()
        else:
            trial = pigs.TrialWavefunction(
                one_body=_periodic_trial_val,
                one_body_derivs=_periodic_trial_derivs,
                params=np.array([float(pv["a_wf"]), freq]),
            )
    elif name == "single_dipole":
        system = pigs.System(n_part, rotation=pigs.LinearRotor(float(p["brot"])))
        potential = pigs.ExternalField(float(pv["u_mf"]))
        trial = pigs.FieldAlignedRotorTrial(float(pv["a_wf"]))
    elif name in ("dipolar_chain_1d_field", "dipolar_chain_1d_zero_field"):
        length = float(p["side"][0])
        pos = np.arange(n_part, dtype=np.float64) * (length / n_part)
        tensor = np.zeros((n_part, n_part, 3, 3), dtype=np.float64)
        for i in range(n_part):
            for j in range(n_part):
                if i == j:
                    continue
                r = pos[i] - pos[j]
                r -= length * round(r / length)
                tensor[i, j] = (float(pv["c_dd"]) / (4.0 * math.pi * abs(r) ** 3)) * np.diag(
                    [-2.0, 1.0, 1.0]
                )
        system = pigs.System(n_part, rotation=pigs.LinearRotor(float(p["brot"])))
        potential = (
            pigs.CouplingTensor(tensor) + pigs.ExternalField(float(pv["u_mf"]))
            if float(pv["u_mf"]) != 0.0
            else pigs.CouplingTensor(tensor)
        )
        trial = (
            pigs.FieldAlignedRotorTrial(float(pv["a_wf"]))
            if float(pv["a_wf"]) != 0.0
            else pigs.TrialWavefunction()
        )
    else:
        raise ValueError(f"Unknown golden system: {name}")

    energy_obs = pigs.MixedEnergy()
    sim = pigs.Simulation(
        system, potential, trial, grid, action=action, observables=[energy_obs], rng=0
    )
    energy_obs.bind(sim, system, grid)
    return sim, energy_obs


@pytest.mark.parametrize("name", ALL_SYSTEMS)
def test_golden_slice_potentials_and_mixed_energy_match_fortran(name: str) -> None:
    """Slice energies ``V_s`` and per-particle ``MixedEnergy`` match Fortran on every snapshot."""
    data, meta = load_golden(name)
    sim, energy_obs = build_simulation_for(name)
    n_part = int(meta["params"]["np"])
    p = meta["params"]

    for i in range(data["snap_x"].shape[0]):
        if not p["r_only"]:
            sim.path.x[:] = data["snap_x"][i]
        if not p["t_only"]:
            sim.path.u[:] = data["snap_u"][i]
        sim.recompute_energies()

        np.testing.assert_allclose(sim.path.v_slice, data["snap_v_slice"][i], rtol=RTOL, atol=ATOL)
        got_e = energy_obs.measure(sim.path.view())
        want_e = data["snap_elocal"][i] / n_part
        np.testing.assert_allclose(got_e, want_e, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", ALL_SYSTEMS)
def test_golden_minimum_image_pair_displacements_match_fortran(name: str) -> None:
    """Minimum-image pair displacements match Fortran (including periodic boundary crossings)."""
    data, meta = load_golden(name)
    p = meta["params"]
    if p["np"] < 2:
        return
    boundary = pigs.PeriodicBox(p["side"]) if p["periodic"] else pigs.OpenBoundary()
    cslice = int(data["snap_center_slice"])

    for i in range(data["snap_x"].shape[0]):
        xc = data["snap_x"][i, cslice]  # (N, d)
        pairs = data["snap_pair_indices"][i]  # (n_pairs, 2)
        got_dr = boundary.displacement(xc[pairs[:, 0]], xc[pairs[:, 1]])
        np.testing.assert_allclose(got_dr, data["snap_pair_dr"][i], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", ("free_particle_1d_periodic", "periodic_potential_1d"))
def test_golden_periodic_snapshots_cross_box_boundaries(name: str) -> None:
    """Guard: periodic golden snapshots actually include worldlines straddling the box edge."""
    data, meta = load_golden(name)
    length = float(meta["params"]["side"][0])
    raw_jumps = np.abs(np.diff(data["snap_x"], axis=1))
    assert int(np.sum(raw_jumps > length / 2.0)) > 0


@pytest.mark.parametrize("name", ALL_SYSTEMS)
def test_golden_potential_and_kinetic_actions_match_fortran(name: str) -> None:
    """2nd-order, 6th-order, free translational, and free rotational actions match Fortran."""
    data, meta = load_golden(name)
    p = meta["params"]
    m_slices = int(p["nslice"])
    tau = float(p["beta"]) / (m_slices - 1)
    lam = float(p["lambda"])
    brot = float(p["brot"])

    core: Any = importlib.import_module("pigs._core")
    prim = core.PrimitiveAction(tau, m_slices)
    ext = core.ExtrapolatedAction(tau, m_slices, False) if "snap_gfn_pot_6th_val" in data else None
    rot_tbl = (
        core.rotor_propagator_table(np.array([brot * tau, 2.0 * brot * tau]), 2000)
        if not p["t_only"]
        else None
    )
    boundary = pigs.PeriodicBox(p["side"]) if p["periodic"] else pigs.OpenBoundary()

    for i in range(data["snap_x"].shape[0]):
        v_old = data["snap_v_slice"][i]
        v_new = data["snap_v_pert"][i]

        # 2nd-order potential action (full stride-1, full stride-2, 0..4, 4..8)
        got_p2 = np.array(
            [
                prim.log_ratio_coarse(v_old, v_new, 0, m_slices - 1, 0),
                prim.log_ratio_coarse(v_old, v_new, 0, m_slices - 1, 1),
                prim.log_ratio_coarse(v_old, v_new, 0, min(4, m_slices - 1), 0),
                prim.log_ratio_coarse(v_old, v_new, min(4, m_slices - 1), min(8, m_slices - 1), 0),
            ]
        )
        np.testing.assert_allclose(got_p2, data["snap_gfn_pot_2nd"][i], rtol=RTOL, atol=ATOL)

        # 6th-order extrapolated action across full path and sub-ranges crossing block boundaries
        if ext is not None:
            for r_idx, (s0, s1) in enumerate(data["snap_gfn_pot_6th_ranges"][i]):
                val, ok = ext.log_ratio_full(v_old, v_new, int(s0), int(s1))
                assert ok == (not bool(data["snap_gfn_pot_6th_neg"][i, r_idx]))
                if ok:
                    np.testing.assert_allclose(
                        val, float(data["snap_gfn_pot_6th_val"][i, r_idx]), rtol=RTOL, atol=ATOL
                    )

        # Free translational links (particle 0, stride 1 and stride 2)
        if not p["r_only"]:
            x0 = data["snap_x"][i, :, 0, :]
            xt0 = data["snap_xt"][i, :, 0, :]
            for k_idx, (ds, dt) in enumerate(((1, tau), (2, 2.0 * tau))):
                dr_old = boundary.displacement(x0[:-ds:ds], x0[ds::ds])
                dr_new = boundary.displacement(xt0[:-ds:ds], xt0[ds::ds])
                got_ft = float((np.sum(dr_old**2) - np.sum(dr_new**2)) / (4.0 * lam * dt))
                np.testing.assert_allclose(
                    got_ft, float(data["snap_gfn_free_trans"][i, k_idx]), rtol=RTOL, atol=ATOL
                )

        # Free rotational links (particle 0, stride 1 and stride 2; B*tau >= 0.25)
        if rot_tbl is not None:
            u0 = data["snap_u"][i, :, 0, :]
            ut0 = data["snap_ut"][i, :, 0, :]
            for k_idx, ds in enumerate((1, 2)):
                c_old = np.sum(u0[:-ds:ds] * u0[ds::ds], axis=-1)
                c_new = np.sum(ut0[:-ds:ds] * ut0[ds::ds], axis=-1)
                got_fr = sum(
                    core.testing.interpolate(rot_tbl[k_idx], float(cn))
                    - core.testing.interpolate(rot_tbl[k_idx], float(co))
                    for cn, co in zip(c_new, c_old, strict=True)
                )
                np.testing.assert_allclose(
                    got_fr, float(data["snap_gfn_free_rot"][i, k_idx]), rtol=RTOL, atol=ATOL
                )
