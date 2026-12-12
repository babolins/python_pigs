"""Convert Fortran ``GOLDEN_DUMP`` text outputs into Python-convention ``.npz`` files.

Conventions converted (Fortran -> Python):
- Coordinates: Fortran ``x(ndims, np, nslice)`` / ``xrot(3, np, nslice)`` are dumped
  slice-outermost, particle-middle, dim-innermost, matching Python's ``(M, N, d)`` and
  ``(M, N, 3)`` row-major layout.
- Indices: 1-based Fortran indices (``cslice``, pair indices ``(p1, p2)``, 6th-order
  sub-ranges ``(sla, slb)``) are converted to 0-based Python indices.
- Reference observables: autocorrelation-corrected error bars are computed from the
  outer-block series via :func:`pigs.analysis.statistics.binning_analysis` and
  :func:`pigs.analysis.statistics.integrated_autocorrelation_time`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pigs.analysis.statistics import binning_analysis, integrated_autocorrelation_time


def parse_snapshots(path: Path) -> dict[str, np.ndarray]:
    """Parse a ``*.golden_snapshots.txt`` file into batched Python-layout NumPy arrays."""
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    idx = 0
    n_lines = len(lines)

    xs: list[np.ndarray] = []
    xrots: list[np.ndarray] = []
    v_slices: list[np.ndarray] = []
    ln_trials: list[np.ndarray] = []
    elocals: list[np.ndarray] = []
    pair_indices_list: list[np.ndarray] = []
    pair_vs: list[np.ndarray] = []
    pair_drs: list[np.ndarray] = []
    xts: list[np.ndarray] = []
    xtrots: list[np.ndarray] = []
    v_perts: list[np.ndarray] = []
    gfn_free_trans: list[np.ndarray] = []
    gfn_free_rot: list[np.ndarray] = []
    gfn_pot_2nd: list[np.ndarray] = []
    pot6_ranges_list: list[np.ndarray] = []
    pot6_neg_list: list[np.ndarray] = []
    pot6_vals_list: list[np.ndarray] = []
    cslice_0: int | None = None

    while idx < n_lines:
        parts = lines[idx].split()
        if parts[0] != "SNAPSHOT":
            raise ValueError(f"Expected SNAPSHOT at line {idx}, got {lines[idx]!r}")
        _, _snap_id, ndims_s, np_s, nslice_s, cslice_s = parts
        ndims, n_part, n_slice, cslice = int(ndims_s), int(np_s), int(nslice_s), int(cslice_s)
        cslice_0 = cslice - 1
        idx += 1

        def read_block(expected_tag: str, n_rows: int) -> np.ndarray:
            nonlocal idx
            if lines[idx] != expected_tag:
                raise ValueError(f"Expected {expected_tag} at line {idx}, got {lines[idx]!r}")
            idx += 1
            rows = [[float(v) for v in lines[idx + k].split()] for k in range(n_rows)]
            idx += n_rows
            return np.array(rows, dtype=np.float64)

        x = read_block("X", n_slice * n_part).reshape(n_slice, n_part, ndims)
        xrot = read_block("XROT", n_slice * n_part).reshape(n_slice, n_part, 3)
        v_sl = read_block("V_SLICE", n_slice).reshape(n_slice)
        ln_t = read_block("LN_TRIAL", n_part).reshape(n_part, 2)  # (N, 2) for ends (0, M-1)

        el_parts = lines[idx].split()
        if el_parts[0] != "ELOCAL":
            raise ValueError(f"Expected ELOCAL at line {idx}, got {lines[idx]!r}")
        elocal = np.array([float(v) for v in el_parts[1:4]], dtype=np.float64)
        idx += 1

        p_hdr = lines[idx].split()
        if p_hdr[0] != "PAIRS":
            raise ValueError(f"Expected PAIRS at line {idx}, got {lines[idx]!r}")
        n_pairs = int(p_hdr[1])
        idx += 1
        p_idx = np.empty((n_pairs, 2), dtype=np.int64)
        p_v = np.empty(n_pairs, dtype=np.float64)
        p_dr = np.empty((n_pairs, ndims), dtype=np.float64)
        for k in range(n_pairs):
            toks = lines[idx + k].split()
            p_idx[k, 0] = int(toks[0]) - 1  # 1-based -> 0-based
            p_idx[k, 1] = int(toks[1]) - 1
            p_v[k] = float(toks[2])
            p_dr[k] = [float(v) for v in toks[3 : 3 + ndims]]
        idx += n_pairs

        xt = read_block("XT", n_slice * n_part).reshape(n_slice, n_part, ndims)
        xtrot = read_block("XTROT", n_slice * n_part).reshape(n_slice, n_part, 3)
        v_pert = read_block("V_PERT", n_slice).reshape(n_slice)

        def read_vec(expected_tag: str, count: int) -> np.ndarray:
            nonlocal idx
            toks = lines[idx].split()
            if toks[0] != expected_tag:
                raise ValueError(f"Expected {expected_tag} at line {idx}, got {lines[idx]!r}")
            idx += 1
            return np.array([float(v) for v in toks[1 : 1 + count]], dtype=np.float64)

        ft = read_vec("GFN_FREE_TRANS", 2)
        fr = read_vec("GFN_FREE_ROT", 2)
        p2 = read_vec("GFN_POT_2ND", 4)

        if idx < n_lines and lines[idx] == "GFN_POT_6TH":
            idx += 1
            r_list, neg_list, val_list = [], [], []
            while idx < n_lines and not lines[idx].startswith("SNAPSHOT"):
                toks = lines[idx].split()
                r_list.append([int(toks[0]) - 1, int(toks[1]) - 1])
                neg_list.append(int(toks[2]) != 0)
                val_list.append(float(toks[3]))
                idx += 1
            pot6_ranges_list.append(np.array(r_list, dtype=np.int64))
            pot6_neg_list.append(np.array(neg_list, dtype=bool))
            pot6_vals_list.append(np.array(val_list, dtype=np.float64))

        xs.append(x)
        xrots.append(xrot)
        v_slices.append(v_sl)
        ln_trials.append(ln_t)
        elocals.append(elocal)
        pair_indices_list.append(p_idx)
        pair_vs.append(p_v)
        pair_drs.append(p_dr)
        xts.append(xt)
        xtrots.append(xtrot)
        v_perts.append(v_pert)
        gfn_free_trans.append(ft)
        gfn_free_rot.append(fr)
        gfn_pot_2nd.append(p2)

    assert cslice_0 is not None, f"No snapshots found in {path}"
    out: dict[str, np.ndarray] = {
        "snap_center_slice": np.array(cslice_0, dtype=np.int64),
        "snap_x": np.stack(xs),
        "snap_u": np.stack(xrots),
        "snap_v_slice": np.stack(v_slices),
        "snap_ln_trial_ends": np.stack(ln_trials),
        "snap_elocal": np.stack(elocals),
        "snap_pair_indices": np.stack(pair_indices_list),
        "snap_pair_v": np.stack(pair_vs),
        "snap_pair_dr": np.stack(pair_drs),
        "snap_xt": np.stack(xts),
        "snap_ut": np.stack(xtrots),
        "snap_v_pert": np.stack(v_perts),
        "snap_gfn_free_trans": np.stack(gfn_free_trans),
        "snap_gfn_free_rot": np.stack(gfn_free_rot),
        "snap_gfn_pot_2nd": np.stack(gfn_pot_2nd),
    }
    if pot6_vals_list:
        out["snap_gfn_pot_6th_ranges"] = np.stack(pot6_ranges_list)
        out["snap_gfn_pot_6th_neg"] = np.stack(pot6_neg_list)
        out["snap_gfn_pot_6th_val"] = np.stack(pot6_vals_list)
    return out


def parse_series_and_summarize(path: Path, min_bins: int = 32) -> dict[str, np.ndarray]:
    """Parse ``*.golden_series.txt`` and compute autocorrelation-corrected means & errors."""
    raw = np.loadtxt(path, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[None, :]
    # Columns: block_idx, V_c/N, T/N, E_mix/N, pol_x, pol_y, pol_z
    energy = raw[:, 1:4]
    pol = raw[:, 4:7]

    e_mean = energy.mean(axis=0)
    e_sizes, e_bin_errs = binning_analysis(energy, min_bins=min_bins)
    e_tau = integrated_autocorrelation_time(energy)
    # Conservative autocorrelation-corrected stderr: max across binning levels (plateau)
    e_err = np.max(e_bin_errs, axis=0)

    p_mean = pol.mean(axis=0)
    p_sizes, p_bin_errs = binning_analysis(pol, min_bins=min_bins)
    p_tau = integrated_autocorrelation_time(pol)
    p_err = np.max(p_bin_errs, axis=0)

    return {
        "obs_n_blocks": np.array(raw.shape[0], dtype=np.int64),
        "obs_energy_mean": e_mean,
        "obs_energy_err": e_err,
        "obs_energy_tau_int": e_tau,
        "obs_energy_bin_sizes": e_sizes,
        "obs_energy_bin_errs": e_bin_errs,
        "obs_pol_mean": p_mean,
        "obs_pol_err": p_err,
        "obs_pol_tau_int": p_tau,
        "obs_pol_bin_sizes": p_sizes,
        "obs_pol_bin_errs": p_bin_errs,
    }


def convert_run(
    snapshots_path: Path,
    series_path: Path,
    output_npz: Path,
    metadata: dict[str, Any],
) -> None:
    """Convert one Fortran run's text dumps into a compressed ``.npz`` with metadata."""
    data = parse_snapshots(snapshots_path)
    data.update(parse_series_and_summarize(series_path))
    data["metadata_json"] = np.array(json.dumps(metadata, indent=2, sort_keys=True))
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **data)  # type: ignore[arg-type]
