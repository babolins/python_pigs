"""Efficiency of the legacy proposals against the ones pigs uses (LEGACY_REVIEW P7, P8).

1. Rotor bridge midpoint. The target is the exact free-rotor bridge,
   rho(a.x; Bt) rho(x.b; Bt), with the neighbours a typical distance apart. Independence
   Metropolis chains (one per column) measure the acceptance of the free part for the
   legacy half-normal angle and for a tangent-plane Gaussian (Rayleigh angle), at scale 1
   and at the best of a few scales.
2. Path-end move (bisection level 0), 1D harmonic oscillator, conditional update of the
   end bead given its coarse neighbour: legacy random walk around the old end bead
   against a draw from the free link around the neighbour. Reports the acceptance and
   the integrated autocorrelation time of the end bead.
"""

import numpy as np

from pigs.dof.rotor_propagator import log_density


def frame(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.eye(3)[np.argmin(np.abs(u))]
    e1 = ref - (ref @ u) * u
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def truncated(draw, n: int) -> np.ndarray:
    out = draw(n)
    while np.any(bad := out > np.pi):
        out[bad] = draw(int(bad.sum()))
    return out


def rotor_bridge_acceptance(
    rng, s: float, scale: float, kind: str, chains=20000, steps=40
) -> float:
    a = np.array([0.0, 0.0, 1.0])
    g = np.sqrt(8 * s)  # typical angle between neighbours 2t apart
    b = np.array([np.sin(g), 0.0, np.cos(g)])
    m = (a + b) / np.linalg.norm(a + b)
    e1, e2 = frame(m)
    sig = scale * np.sqrt(s)

    def propose(n):
        if kind == "half-normal":
            th = truncated(lambda k: np.abs(sig * rng.standard_normal(k)), n)
            lq = -(th**2) / (2 * sig**2) - np.log(np.sin(th))
        else:
            th = truncated(lambda k: sig * np.sqrt(-2 * np.log(rng.random(k))), n)
            lq = -(th**2) / (2 * sig**2) + np.log(th) - np.log(np.sin(th))
        ph = rng.uniform(0, 2 * np.pi, n)
        x = np.cos(th)[:, None] * m + np.sin(th)[:, None] * (
            np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2
        )
        return x, lq

    def log_target(x):
        return log_density(x @ a, s) + log_density(x @ b, s)

    x, lq = propose(chains)
    lp = log_target(x)
    accepted = []
    for t in range(steps):
        y, lqy = propose(chains)
        lpy = log_target(y)
        ok = np.log(rng.random(chains)) < (lpy - lp) - (lqy - lq)
        x[ok], lp[ok], lq[ok] = y[ok], lpy[ok], lqy[ok]
        if t >= steps // 2:
            accepted.append(ok.mean())
    return float(np.mean(accepted))


def endpoint_chain(rng, kind: str, T=0.4, alpha=0.8, xn=0.3, n=200_000) -> tuple[float, float]:
    """lam = 0.5, omega = 1, Psi_T = exp(-alpha x^2 / 2); coarse step T = 2^L tau."""
    lam = 0.5

    def log_target(x):
        return -((x - xn) ** 2) / (4 * lam * T) - alpha * x**2 / 2 - (T / 2) * 0.5 * x**2

    x, lp = xn, log_target(xn)
    xs = np.empty(n)
    z, u = rng.standard_normal(n), np.log(rng.random(n))
    accepted = 0
    for i in range(n):
        if kind == "legacy":
            y, dq = x + np.sqrt(lam * T) * z[i], 0.0
        else:
            y = xn + np.sqrt(2 * lam * T) * z[i]
            dq = (-((x - xn) ** 2) + (y - xn) ** 2) / (4 * lam * T)
        lpy = log_target(y)
        if u[i] < lpy - lp + dq:
            x, lp = y, lpy
            accepted += 1
        xs[i] = x
    d = xs - xs.mean()
    rho = [1.0]
    for k in range(1, 200):
        rho.append(float(np.dot(d[:-k], d[k:]) / np.dot(d, d)))
        if rho[-1] < 0.01:
            break
    return accepted / n, 0.5 + sum(rho[1:])


def main() -> None:
    rng = np.random.default_rng(1)
    print("Rotor bridge midpoint: acceptance of the free part")
    for s in (0.01, 0.1, 0.5):
        cells = []
        for kind in ("half-normal", "rayleigh"):
            best = max(
                (rotor_bridge_acceptance(rng, s, sc, kind), sc)
                for sc in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
            )
            at_one = rotor_bridge_acceptance(rng, s, 1.0, kind)
            cells.append(f"{kind:11s} scale 1: {at_one:.3f}, best {best[0]:.3f} at {best[1]}")
        print(f"  B t = {s:4}:  " + "  |  ".join(cells))
    print("Path-end move, 1D oscillator end bead")
    for kind in ("legacy", "free-link"):
        acc, tau = endpoint_chain(rng, kind)
        print(f"  {kind:9s}: acceptance {acc:.3f}, integrated autocorrelation time {tau:.2f} moves")


if __name__ == "__main__":
    main()
