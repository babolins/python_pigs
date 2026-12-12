"""Build legacy Fortran ``polarpigs``, verify non-invasiveness, and generate golden ``.npz`` data.

Single-command regeneration (see ``tests/golden/README.md`` for Fortran prerequisites):

    uv run python tests/golden/tools/generate.py [--fortran-dir /path/to/polarpigs]

Builds both uninstrumented and ``-DWITH_GOLDEN_DUMP=ON`` executables in a temporary directory,
verifies bit-for-bit identical HDF5 datasets and acceptance-ratio files on every system,
runs the reference systems, converts outputs to Python-layout ``.npz`` files in
``tests/golden/data/``, and sanity-checks the Fortran oracle against exact physics.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import filecmp
import hashlib
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
FORTRAN_SRC = REPO_ROOT / "legacy" / "polarpigs"
OUT_DIR = REPO_ROOT / "tests" / "golden" / "data"

# Allow importing sibling convert.py and tests/helpers/reference.py when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from convert import convert_run  # noqa: E402 (path setup above)

from helpers.reference import EXTRAPOLATED, TransferMatrix  # noqa: E402 (path setup)


@dataclass(frozen=True)
class SystemSpec:
    name: str
    problem_file: str
    second_order: bool
    params: dict[str, Any]
    probvars: dict[str, Any]
    description: str


SYSTEMS: tuple[SystemSpec, ...] = (
    SystemSpec(
        name="free_particle_1d_periodic",
        problem_file="periodic_potential.f90",
        second_order=False,
        params=dict(
            beta=2.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=1,
            nequi=200,
            nmoves=10,
            nouter=1024,
            np=2,
            nslice=17,
            periodic=True,
            prot_move=0.0,
            rank=0,
            r_fac=1.0,
            r_only=False,
            seed=1001,
            side=[4.0],
            t_fac=1.0,
            t_only=True,
        ),
        probvars=dict(a_wf=0.0, nbins=50, sites=1, v_0=0.0),
        description="1D periodic free particle (N=2, M=17, beta=2, L=4, V=0, Psi_T=1).",
    ),
    SystemSpec(
        name="ho_3d_primitive",
        problem_file="iso_harmonic_oscillator.f90",
        second_order=True,
        params=dict(
            beta=4.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=3,
            nequi=300,
            nmoves=10,
            nouter=2048,
            np=2,
            nslice=17,
            periodic=False,
            prot_move=0.0,
            rank=0,
            r_fac=1.0,
            r_only=False,
            seed=2001,
            side=[10.0, 10.0, 10.0],
            t_fac=1.0,
            t_only=True,
        ),
        probvars=dict(a_wf=1.0, mass=1.0, nbins=50, omega=1.0),
        description="3D isotropic HO, 2nd-order primitive action, exp trial (N=2, M=17, beta=4).",
    ),
    SystemSpec(
        name="ho_3d_extrapolated",
        problem_file="iso_harmonic_oscillator.f90",
        second_order=False,
        params=dict(
            beta=4.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=3,
            nequi=300,
            nmoves=10,
            nouter=2048,
            np=2,
            nslice=17,
            periodic=False,
            prot_move=0.0,
            rank=0,
            r_fac=1.0,
            r_only=False,
            seed=2002,
            side=[10.0, 10.0, 10.0],
            t_fac=1.0,
            t_only=True,
        ),
        probvars=dict(a_wf=1.0, mass=1.0, nbins=50, omega=1.0),
        description="3D isotropic HO, 6th-order extrapolated, exp trial (N=2, M=17, beta=4).",
    ),
    SystemSpec(
        name="periodic_potential_1d",
        problem_file="periodic_potential.f90",
        second_order=False,
        params=dict(
            beta=2.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=1,
            nequi=300,
            nmoves=10,
            nouter=2048,
            np=2,
            nslice=17,
            periodic=True,
            prot_move=0.0,
            rank=0,
            r_fac=1.0,
            r_only=False,
            seed=3001,
            side=[4.0],
            t_fac=1.0,
            t_only=True,
        ),
        probvars=dict(a_wf=0.5, nbins=50, sites=2, v_0=2.0),
        description="1D periodic cos^2 potential (N=2, M=17, beta=2, L=4, V0=2, a_wf=0.5).",
    ),
    SystemSpec(
        name="single_dipole",
        problem_file="single_dipole.f90",
        second_order=False,
        params=dict(
            beta=4.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=3,
            nequi=300,
            nmoves=10,
            nouter=2048,
            np=1,
            nslice=17,
            periodic=False,
            prot_move=1.0,
            rank=0,
            r_fac=1.0,
            r_only=True,
            seed=4001,
            side=[10.0, 10.0, 10.0],
            t_fac=1.0,
            t_only=False,
        ),
        probvars=dict(a_wf=0.5, nbins=50, u_mf=2.0),
        description="Single linear rotor in external field (B=1, u=2, a_wf=0.5, M=17, beta=4).",
    ),
    SystemSpec(
        name="dipolar_chain_1d_field",
        problem_file="lattice_model_1d.f90",
        second_order=False,
        params=dict(
            beta=4.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=1,
            nequi=400,
            nmoves=10,
            nouter=2048,
            np=5,
            nslice=17,
            periodic=True,
            prot_move=1.0,
            rank=0,
            r_fac=1.0,
            r_only=True,
            seed=5001,
            side=[5.0],
            t_fac=1.0,
            t_only=False,
        ),
        probvars=dict(a_wf=0.5, c_dd=4.0 * math.pi, u_mf=2.0),
        description="5 fixed rotating dipoles on 1D periodic ring (L=5, B=1, Cdd=4pi, u=2).",
    ),
    SystemSpec(
        name="dipolar_chain_1d_zero_field",
        problem_file="lattice_model_1d.f90",
        second_order=False,
        params=dict(
            beta=4.0,
            bilevel=2,
            brot=1.0,
            check_freq=500,
            conf_file="none",
            diagnostics=False,
            lambda_=0.5,
            ndims=1,
            nequi=400,
            nmoves=10,
            nouter=2048,
            np=5,
            nslice=17,
            periodic=True,
            prot_move=1.0,
            rank=0,
            r_fac=1.0,
            r_only=True,
            seed=5002,
            side=[5.0],
            t_fac=1.0,
            t_only=False,
        ),
        probvars=dict(a_wf=0.0, c_dd=4.0 * math.pi, u_mf=0.0),
        description="5 fixed rotating dipoles on 1D periodic ring, zero field (L=5, B=1, Cdd=4pi).",
    ),
)


def detect_hdf5() -> tuple[Path, list[str]]:
    """Locate serial HDF5 Fortran headers and libraries; return ``(libhdf5_so, cmake_args)``."""
    inc_candidates = [
        Path("/usr/include/hdf5/serial"),
        Path("/usr/local/include"),
        Path("/usr/include"),
    ]
    lib_candidates = [
        Path("/usr/lib/x86_64-linux-gnu/hdf5/serial"),
        Path("/usr/lib/aarch64-linux-gnu/hdf5/serial"),
        Path("/usr/local/lib"),
        Path("/usr/lib"),
    ]
    inc = next((p for p in inc_candidates if (p / "hdf5.mod").is_file()), None)
    lib = next((p for p in lib_candidates if (p / "libhdf5_fortran.so").exists()), None)
    if inc is None or lib is None:
        raise RuntimeError("Could not find hdf5.mod and libhdf5_fortran.so; install libhdf5-dev.")
    cmake_args = [
        f"-DHDF5_INCLUDE_DIRS={inc}",
        f"-DHDF5_FORTRAN={lib / 'libhdf5_fortran.so'}",
        f"-DHDF5HL_FORTRAN={lib / 'libhdf5hl_fortran.so'}",
        f"-DHDF5_HL={lib / 'libhdf5_hl.so'}",
        f"-DHDF5={lib / 'libhdf5.so'}",
    ]
    return lib / "libhdf5.so", cmake_args


def read_h5_dataset(libhdf5_so: Path, h5_path: Path, dataset: str) -> np.ndarray:
    """Read a float64 HDF5 dataset using ``libhdf5.so`` via ctypes (zero extra Python deps)."""
    h5 = ctypes.CDLL(str(libhdf5_so))
    h5.H5Fopen.restype = ctypes.c_int64
    h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    h5.H5Fclose.restype = ctypes.c_int
    h5.H5Fclose.argtypes = [ctypes.c_int64]
    h5.H5Dopen2.restype = ctypes.c_int64
    h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    h5.H5Dclose.restype = ctypes.c_int
    h5.H5Dclose.argtypes = [ctypes.c_int64]
    h5.H5Dget_space.restype = ctypes.c_int64
    h5.H5Dget_space.argtypes = [ctypes.c_int64]
    h5.H5Sclose.restype = ctypes.c_int
    h5.H5Sclose.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_npoints.restype = ctypes.c_int64
    h5.H5Sget_simple_extent_npoints.argtypes = [ctypes.c_int64]
    h5.H5Dget_type.restype = ctypes.c_int64
    h5.H5Dget_type.argtypes = [ctypes.c_int64]
    h5.H5Tclose.restype = ctypes.c_int
    h5.H5Tclose.argtypes = [ctypes.c_int64]
    h5.H5Dread.restype = ctypes.c_int
    h5.H5Dread.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]

    fid = h5.H5Fopen(str(h5_path).encode(), 0, 0)
    if fid < 0:
        raise RuntimeError(f"Failed to open HDF5 file {h5_path}")
    try:
        did = h5.H5Dopen2(fid, dataset.encode(), 0)
        if did < 0:
            raise RuntimeError(f"Failed to open dataset {dataset!r} in {h5_path}")
        try:
            sid = h5.H5Dget_space(did)
            tid = h5.H5Dget_type(did)
            try:
                n = h5.H5Sget_simple_extent_npoints(sid)
                arr = np.empty(n, dtype=np.float64)
                rc = h5.H5Dread(did, tid, 0, 0, 0, arr.ctypes.data)
                if rc < 0:
                    raise RuntimeError(f"H5Dread failed for {dataset!r} in {h5_path}")
                return arr
            finally:
                h5.H5Tclose(tid)
                h5.H5Sclose(sid)
        finally:
            h5.H5Dclose(did)
    finally:
        h5.H5Fclose(fid)


def format_fortran_val(val: Any) -> str:
    if isinstance(val, bool):
        return ".true." if val else ".false."
    if isinstance(val, str):
        return f'"{val}"'
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.17e}".replace("e", "d")
    if isinstance(val, (list, tuple)):
        return ", ".join(format_fortran_val(v) for v in val)
    raise TypeError(f"Unsupported namelist value: {val!r}")


def write_namelist(path: Path, name: str, params: dict[str, Any], probvars: dict[str, Any]) -> None:
    lines = ["&params", f'  name = "{name}",']
    for k, v in params.items():
        key = "lambda" if k == "lambda_" else k
        lines.append(f"  {key} = {format_fortran_val(v)},")
    lines.append("/")
    lines.append("&probvars")
    for k, v in probvars.items():
        lines.append(f"  {k} = {format_fortran_val(v)},")
    lines.append("/")
    path.write_text("\n".join(lines) + "\n")


def build_binary(
    fortran_src: Path,
    build_dir: Path,
    problem_file: str,
    second_order: bool,
    golden_dump: bool,
    hdf5_args: list[str],
) -> tuple[Path, list[str]]:
    build_dir.mkdir(parents=True, exist_ok=True)
    fflags = "-O2 -march=native -DNDEBUG"
    cmake_cmd = [
        "cmake",
        "-S",
        str(fortran_src),
        "-B",
        str(build_dir),
        f"-DPROBLEM={problem_file}",
        f"-DWITH_2ND_ORDER={'ON' if second_order else 'OFF'}",
        f"-DWITH_GOLDEN_DUMP={'ON' if golden_dump else 'OFF'}",
        f"-DFFLAGS={fflags}",
        *hdf5_args,
    ]
    subprocess.run(cmake_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(
        ["cmake", "--build", str(build_dir), "-j4"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    flags = ["-cpp", "-fimplicit-none", fflags]
    if second_order:
        flags.append("-DSECOND_ORDER")
    if golden_dump:
        flags.append("-DGOLDEN_DUMP")
    return build_dir / "polarpigs", flags


def verify_non_invasive(
    bin_default: Path,
    bin_golden: Path,
    spec: SystemSpec,
    work_dir: Path,
    libhdf5_so: Path,
) -> None:
    """Verify default and GOLDEN_DUMP binaries produce bit-for-bit identical results."""
    work_dir.mkdir(parents=True, exist_ok=True)
    short_params = dict(spec.params, nequi=20, nmoves=5, nouter=16)
    nml = work_dir / f"{spec.name}_check.nml"
    write_namelist(nml, spec.name, short_params, spec.probvars)
    out_def = work_dir / f"{spec.name}_def"
    out_gld = work_dir / f"{spec.name}_gld"
    out_def.mkdir()
    out_gld.mkdir()
    subprocess.run(
        [str(bin_default), str(nml), str(out_def), "0"], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(
        [str(bin_golden), str(nml), str(out_gld), "0"], check=True, stdout=subprocess.DEVNULL
    )
    stem = f"{spec.name}_0000000000.000"
    if not filecmp.cmp(out_def / f"{stem}.accr.txt", out_gld / f"{stem}.accr.txt", shallow=False):
        raise RuntimeError(f"Non-invasiveness FAILED (accr.txt differs) for {spec.name}")
    h5_def = out_def / f"{stem}.h5"
    h5_gld = out_gld / f"{stem}.h5"
    for dset in ("energy_per_particle", "trans_path", "rot_path", "trans_confs", "rot_confs"):
        a = read_h5_dataset(libhdf5_so, h5_def, dset)
        b = read_h5_dataset(libhdf5_so, h5_gld, dset)
        if not np.array_equal(a, b):
            raise RuntimeError(f"Non-invasiveness FAILED (HDF5 {dset!r} differs) for {spec.name}")


def sanity_check_oracle(results: dict[str, Path]) -> None:
    """Verify Fortran reproduces exact known physics within statistical error bars."""
    print("\n=== Oracle Sanity Checks ===")

    # 1. Free particle: E = 0 exactly
    d = np.load(results["free_particle_1d_periodic"])
    np.testing.assert_allclose(d["obs_energy_mean"], 0.0, atol=1e-15)
    print(f"  [PASS] free_particle_1d_periodic: E/N = {d['obs_energy_mean'][2]:.3e} (exact 0)")

    # 2. 3D harmonic oscillator (extrapolated, M=17, beta=4, exponential trial a=1):
    #    Exact continuum ground-state E_0/N = 1.5.
    d = np.load(results["ho_3d_extrapolated"])
    e_ho, err_ho = float(d["obs_energy_mean"][2]), float(d["obs_energy_err"][2])
    z_cont = abs(e_ho - 1.5) / err_ho
    print(
        f"  ho_3d_extrapolated: E_mix/N = {e_ho:.6f} +/- {err_ho:.6f} "
        f"(exact E0 = 1.500000, |z| = {z_cont:.2f}, tau_int = {d['obs_energy_tau_int'][2]:.2f})"
    )
    if z_cont >= 3.9:
        raise RuntimeError(f"HO extrapolated sanity check failed: |z| = {z_cont:.2f}")

    # 3. 3D harmonic oscillator (primitive, M=17, beta=4)
    d_prim = np.load(results["ho_3d_primitive"])
    e_p, err_p = float(d_prim["obs_energy_mean"][2]), float(d_prim["obs_energy_err"][2])
    print(
        f"  ho_3d_primitive:    E_mix/N = {e_p:.6f} +/- {err_p:.6f}, "
        f"V_c/N = {d_prim['obs_energy_mean'][0]:.6f} +/- {d_prim['obs_energy_err'][0]:.6f}"
    )

    # 4. Single dipole (B=1, u=2, a_wf=0.5, M=17, beta=4, 6th-order): exact rotor transfer matrix!
    tm = TransferMatrix.rotor_m0(
        B=1.0,
        potential=lambda c: -2.0 * c,
        log_psi=lambda c: 0.5 * c,
        local_energy=lambda c: -2.0 * c + 1.0 * (2.0 * 0.5 * c - 0.5**2 * (1.0 - c**2)),
        beta=4.0,
        n_slices=17,
        action=EXTRAPOLATED,
    )
    ref_v, ref_t, ref_e = tm.energy()
    ref_z = tm.expectation(tm.nodes, 8)
    d_dip = np.load(results["single_dipole"])
    for label, got, err, want in [
        ("V_c", d_dip["obs_energy_mean"][0], d_dip["obs_energy_err"][0], ref_v),
        ("T", d_dip["obs_energy_mean"][1], d_dip["obs_energy_err"][1], ref_t),
        ("E_mix", d_dip["obs_energy_mean"][2], d_dip["obs_energy_err"][2], ref_e),
        ("<cos th>", d_dip["obs_pol_mean"][2], d_dip["obs_pol_err"][2], ref_z),
    ]:
        z = abs(float(got) - float(want)) / float(err)
        print(
            f"  single_dipole {label:8s}: {got:+.6f} +/- {err:.6f} "
            f"(exact TM {want:+.6f}, |z| = {z:.2f})"
        )
        if z >= 3.9:
            raise RuntimeError(f"single_dipole {label} sanity check failed: |z| = {z:.2f}")

    # 5. Periodic potential 1D
    d_per = np.load(results["periodic_potential_1d"])
    print(
        f"  periodic_potential_1d: E_mix/N = {d_per['obs_energy_mean'][2]:.6f} +/- "
        f"{d_per['obs_energy_err'][2]:.6f}, V_c/N = {d_per['obs_energy_mean'][0]:.6f} +/- "
        f"{d_per['obs_energy_err'][0]:.6f}"
    )

    # 6. Interacting dipolar chains (N=5 fixed rotating dipoles on 1D periodic ring)
    for key in ("dipolar_chain_1d_field", "dipolar_chain_1d_zero_field"):
        dc = np.load(results[key])
        print(
            f"  {key:27s}: E_mix/N = {dc['obs_energy_mean'][2]:+.6f} +/- "
            f"{dc['obs_energy_err'][2]:.6f}, "
            f"V_c/N = {dc['obs_energy_mean'][0]:+.6f} +/- {dc['obs_energy_err'][0]:.6f}, "
            f"<u_z> = {dc['obs_pol_mean'][2]:+.6f} +/- {dc['obs_pol_err'][2]:.6f}"
        )
    # Zero-field chain must have <u_a> consistent with 0 by symmetry
    dc0 = np.load(results["dipolar_chain_1d_zero_field"])
    for ax, axis_name in enumerate(("x", "y", "z")):
        z = abs(float(dc0["obs_pol_mean"][ax])) / float(dc0["obs_pol_err"][ax])
        if z >= 3.9:
            raise RuntimeError(
                f"dipolar_chain_1d_zero_field <u_{axis_name}> broke symmetry: |z| = {z:.2f}"
            )
    print("  [PASS] All oracle sanity checks passed!")


def fortran_source_sha256(fortran_src: Path) -> str:
    """SHA-256 digest of all Fortran sources and CMakeLists.txt in ``fortran_src``."""
    h = hashlib.sha256()
    for path in [*sorted(fortran_src.glob("*.f90")), fortran_src / "CMakeLists.txt"]:
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate golden-master .npz reference files from Fortran polarpigs."
    )
    parser.add_argument(
        "--fortran-dir",
        type=Path,
        default=FORTRAN_SRC,
        help="Path to the instrumented polarpigs Fortran source directory "
        "(default: legacy/polarpigs).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for generated .npz files (default: tests/golden/data).",
    )
    return parser.parse_args()


def main() -> None:
    cli = _parse_args()
    fortran_src: Path = cli.fortran_dir.resolve()
    out_dir: Path = cli.out_dir.resolve()
    if not (fortran_src / "CMakeLists.txt").is_file():
        raise SystemExit(
            f"Fortran source directory not found or missing CMakeLists.txt: {fortran_src}\n"
            "Pass --fortran-dir /path/to/polarpigs (see tests/golden/README.md)."
        )

    libhdf5_so, hdf5_args = detect_hdf5()
    gfortran_ver = subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0]
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    source_sha = fortran_source_sha256(fortran_src)
    today = datetime.date.today().isoformat()

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    with tempfile.TemporaryDirectory(prefix="polarpigs_golden_") as tmp:
        tmp_path = Path(tmp)
        built_cache: dict[tuple[str, bool], tuple[Path, Path, list[str]]] = {}

        for spec in SYSTEMS:
            key = (spec.problem_file, spec.second_order)
            if key not in built_cache:
                tag = f"{Path(spec.problem_file).stem}_{'2nd' if spec.second_order else '6th'}"
                print(f"Building {tag} (default + GOLDEN_DUMP)...")
                b_def, _ = build_binary(
                    fortran_src,
                    tmp_path / f"build_{tag}_def",
                    spec.problem_file,
                    spec.second_order,
                    False,
                    hdf5_args,
                )
                b_gld, flags = build_binary(
                    fortran_src,
                    tmp_path / f"build_{tag}_gld",
                    spec.problem_file,
                    spec.second_order,
                    True,
                    hdf5_args,
                )
                built_cache[key] = (b_def, b_gld, flags)

            bin_def, bin_gld, flags = built_cache[key]

            print(f"Verifying non-invasiveness for {spec.name}...")
            verify_non_invasive(bin_def, bin_gld, spec, tmp_path / f"check_{spec.name}", libhdf5_so)

            print(f"Running {spec.name}...")
            run_dir = tmp_path / f"run_{spec.name}"
            run_dir.mkdir()
            nml_path = run_dir / f"{spec.name}.nml"
            write_namelist(nml_path, spec.name, spec.params, spec.probvars)
            subprocess.run(
                [str(bin_gld), str(nml_path), str(run_dir), "0"],
                check=True,
                stdout=subprocess.DEVNULL,
            )

            stem = f"{spec.name}_0000000000.000"
            out_npz = out_dir / f"{spec.name}.npz"
            meta = {
                "name": spec.name,
                "description": spec.description,
                "problem_file": spec.problem_file,
                "action": "primitive_2nd" if spec.second_order else "extrapolated_6th",
                "params": {("lambda" if k == "lambda_" else k): v for k, v in spec.params.items()},
                "probvars": spec.probvars,
                "compiler": gfortran_ver,
                "flags": flags,
                "repo_git_hash": git_hash,
                "fortran_source_sha256": source_sha,
                "generated_date": today,
                "non_invasive_verified": True,
            }
            convert_run(
                run_dir / f"{stem}.golden_snapshots.txt",
                run_dir / f"{stem}.golden_series.txt",
                out_npz,
                meta,
            )
            generated[spec.name] = out_npz

    sanity_check_oracle(generated)

    total_kb = sum(p.stat().st_size for p in generated.values()) / 1024.0
    print(f"\nGenerated {len(generated)} reference files in {out_dir} (total {total_kb:.1f} KiB):")
    for p in generated.values():
        print(f"  - {p.name}: {p.stat().st_size / 1024.0:.1f} KiB")


if __name__ == "__main__":
    main()
