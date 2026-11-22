"""Rotor path-end move drawn from the neighbour with sigma = link_sigma (IMPLEMENTATION_PLAN
step 7.1), using the pigs kernels: free-part acceptance of an independence chain, and the
structure of the mismatch with the free link (half the Jacobian ln(theta / sin theta),
plus O((B t)^2))."""

import numpy as np
from numba import njit

from pigs.dof import LinearRotor
from pigs.path import TimeGrid
from pigs.system import System


def main() -> None:
    grid = TimeGrid(1.0, 9)
    rotor = LinearRotor(1.0)
    kernels = rotor.build_kernels(grid, System(1, rotation=rotor))
    sample_near, log_near, log_link = (
        kernels.sample_near,
        kernels.log_near_density,
        kernels.log_link,
    )

    @njit
    def draw(nb, sigma, rng, n):
        out = np.empty((n, 3))
        for i in range(n):
            sample_near(nb, sigma, rng, out[i])
        return out

    @njit
    def log_weight(xs, nb, sigma, k):  # log target / proposal
        out = np.empty(xs.shape[0])
        for i in range(xs.shape[0]):
            out[i] = log_link(xs[i], nb, 0, k) - log_near(xs[i], nb, sigma)
        return out

    rng = np.random.default_rng(3)
    nb, n = np.array([0.0, 0.0, 1.0]), 20000
    for k in range(grid.max_level + 1):
        s, sigma = grid.tau * 2**k, kernels.link_sigma(0, k)
        x = draw(nb, sigma, rng, n)
        lw = log_weight(x, nb, sigma, k)
        accepted = []
        for t in range(40):
            y = draw(nb, sigma, rng, n)
            lwy = log_weight(y, nb, sigma, k)
            ok = np.log(rng.random(n)) < lwy - lw
            x[ok], lw[ok] = y[ok], lwy[ok]
            if t >= 20:
                accepted.append(ok.mean())
        theta = np.arctan2(np.linalg.norm(np.cross(x, nb), axis=1), x @ nb)
        residual = lw + 0.5 * np.log(np.where(theta > 1e-8, theta / np.sin(theta), 1.0))
        print(
            f"B t = {s:.3f}: free-part acceptance {np.mean(accepted):.3f}; spread of the mismatch "
            f"after removing half the Jacobian {np.ptp(residual):.3f}"
        )


if __name__ == "__main__":
    main()
