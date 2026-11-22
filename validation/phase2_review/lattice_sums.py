"""Truncation error of the legacy dipolar lattice sums (LEGACY_REVIEW N6).

Reproduces the image sum of ``triangular_lattice.f90:206-245`` (``rcut = 50 nmax``) for
one site and compares its row sum with the converged sum over the infinite triangular
lattice, sum' r^-3. The converged value adds the continuum estimate of the tail,
2 pi / (A R), to a direct sum out to R; it agrees to 1e-6 between R = 750 and 1500.
"""

import numpy as np

S3 = 0.8660254037844386


def legacy_row_sum(nmax: int, rcut_factor: float = 50.0) -> tuple[float, float]:
    """(zz, xx) components of sum_j smat(i, j) for site i = 0, as the legacy builds it."""
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, S3])
    sites = np.array(
        [
            n1 * e1 + n2 * e2
            for n1 in range(-nmax, nmax + 1)
            for n2 in range(-nmax, nmax + 1)
            if not (abs(n1 + n2) > nmax or n1 + n2 == nmax or n1 == nmax or n2 == nmax)
        ]
    )
    d = nmax * S3
    rcut = rcut_factor * nmax
    mmax = int(np.floor(rcut / nmax)) + 1
    u1, u2 = np.array([S3, 0.5]), np.array([0.0, 1.0])
    n1, n2 = np.meshgrid(np.arange(-mmax, mmax + 1), np.arange(-mmax, mmax + 1), indexing="ij")
    keep = np.abs(n1 + n2) <= mmax
    shifts = 2 * d * (n1[keep][:, None] * u1 + n2[keep][:, None] * u2)
    zz = xx = 0.0
    for j in range(len(sites)):
        v = sites[0] - sites[j] + shifts
        r = np.linalg.norm(v, axis=1)
        ok = (r <= rcut) & (r > 0)
        zz += np.sum(1 / r[ok] ** 3)
        xx += np.sum(1 / r[ok] ** 3 - 3 * v[ok, 0] ** 2 / r[ok] ** 5)
    return zz, xx


def infinite_lattice_sum(radius: float) -> float:
    """sum' r^-3 over the unit triangular lattice: direct sum to ``radius`` plus tail."""
    n = int(radius / S3) + 2
    a, b = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
    p = a.ravel()[:, None] * np.array([1.0, 0.0]) + b.ravel()[:, None] * np.array([0.5, S3])
    r = np.linalg.norm(p, axis=1)
    ok = (r > 0) & (r <= radius)
    return float(np.sum(1 / r[ok] ** 3) + 2 * np.pi / (S3 * radius))


def main() -> None:
    ref = infinite_lattice_sum(1500.0)
    check = infinite_lattice_sum(750.0)
    print(f"sum' r^-3, infinite triangular lattice: {ref:.6f} (R = 750: {check:.6f})")
    for nmax in (2, 4):
        zz, xx = legacy_row_sum(nmax)
        print(
            f"nmax = {nmax} (N = {3 * nmax**2}): legacy zz {zz:.5f} ({zz / ref - 1:+.2%}), "
            f"in-plane xx {xx:.5f} vs {-ref / 2:.5f} ({xx / (-ref / 2) - 1:+.2%})"
        )


if __name__ == "__main__":
    main()
