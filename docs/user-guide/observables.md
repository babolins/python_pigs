# Observables

An observable is evaluated once per sweep on the current path. The library averages the
samples within each block, and `Simulation.run` yields the block means as
`block.means[name]`. This page lists the built-in observables, what they return, and how to
write your own.

## Built-in observables

Each observable has a `name`, which is the key in `block.means` (it is **not** the class
name), and a `shape`, the shape of the array stored under that key. Names must be unique
within a simulation.

| Class | Key | Shape of `means[key]` | What it is |
|---|---|---|---|
| {py:class}`~pigs.MixedEnergy` `()` | `energy` | `(3,)` | $(V_c,\,T,\,E)$ **per particle**: potential at the centre slice, kinetic part, and mixed-estimator energy |
| {py:class}`~pigs.CenterPotential` `(window=0)` | `center_potential` | `()` | potential energy per particle, averaged over the $2w+1$ central slices |
| {py:class}`~pigs.PairCorrelation` `(r_max, n_bins=100, window=0)` | `g_r` | `(n_bins,)` | pair correlation $g(r)$ |
| {py:class}`~pigs.RadialDensity` `(r_max, n_bins=100, center=None)` | `radial_density` | `(n_bins,)` | density of particles at distance $r$ from `center` (origin by default) |
| {py:class}`~pigs.Polarization` `()` | `polarization` | `(3,)` | mean orientation $\frac1N\sum_i\mathbf u_i$ |
| {py:class}`~pigs.OrientationHistogram` `(n_bins=100, axis=None)` | `cos_theta` | `(n_bins,)` | distribution of $\cos\theta=\hat{\mathbf n}\cdot\mathbf u_i$, normalised on $[-1,1]$ |
| {py:class}`~pigs.RotationalPairCorrelation` `(r_max, n_bins=100, l_max=2)` | `g_rot` | `(2, n_channels, n_bins)` | rotor pair correlations $g_{l_1l_2l}(r)$; `[0]` real part, `[1]` imaginary part |
| {py:class}`~pigs.RotationalStructureFactor` `(n_shells, l_max=2)` | `s_k_rot` | `(2, n_shells, n_h, n_h)` | matrix $S_{ab}(k)$ on the box's $k$ shells, with $n_h=(l_{\max}+1)^2$; `[0]` real, `[1]` imaginary |

**`MixedEnergy` is per particle.** Multiply by $N$ for totals. The three entries are the
potential $V_c$ at the centre slice, $T=E-V_c$, and the mixed energy
$E=\tfrac12[E_L(R_0)+E_L(R_{M-1})]/N$ with the local energy $E_L=V+\hat T\Psi_T/\Psi_T$ at the
two path ends. `block.means["energy"][2]` is the number to compare with a ground-state
energy.

### Centre slice and window

Diagonal observables are measured at the **centre slice**, the slice farthest from the
trial wavefunction at both ends. {py:class}`~pigs.CenterPotential` and
{py:class}`~pigs.PairCorrelation` accept `window` $=w$ to average over the $2w+1$ slices
around the centre. That gives more samples per sweep at the price of correlated slices,
and it needs a path with at least $2w+1$ slices (an error otherwise). The other built-ins
use the centre slice alone.

### Normalisation

- **`PairCorrelation`.** Each unordered pair is counted once per slice, binned by the
  minimum-image distance on $[0,r_{\max}]$, and divided by the number of pairs and the
  volume of its shell. When every dimension is periodic, the shell volume is divided by the
  box volume $V$, so $g\to1$ for an ideal gas. Otherwise (an open or partly open system,
  such as a trapped cloud) the result is the pair-distance density: $\sum g\cdot
  \text{shell}$ is the fraction of pairs closer than `r_max`. `r_max` may not exceed half
  the shortest periodic box length, and the system needs at least two particles.
- **`RadialDensity`.** `counts / shell volume`, so $\sum\rho\cdot\text{shell}$ is the number
  of particles closer than `r_max`.
- **`OrientationHistogram`.** A probability density on $[-1,1]$:
  $\sum_k h_k\,(2/n_\text{bins})=1$. $\cos\theta=\pm1$ fall in the last or first bin.
- **`RotationalPairCorrelation`.** For every ordered pair $i\ne j$ the histogram in $r$ of
  $(4\pi)^{3/2}\Phi_{l_1l_2l}$, normalised like `PairCorrelation` with $N(N-1)$ ordered
  pairs. See [the analysis page](analysis.md) for the definition. The channel $(0,0,0)$ equals
  `PairCorrelation` exactly, and for an ideal gas every other channel averages to 0.
  `channels` lists the `(l1, l2, l)` tuples, in nested loops over `l1`, `l2`, `l`
  (outermost first), with $|l_1-l_2|\le l\le l_1+l_2$; there are 19 for $l_{\max}=2$.
- **`RotationalStructureFactor`.** $S_{ab}(k)=\frac1N\langle\rho_a(k)^\dagger\rho_b(k)\rangle$,
  averaged over all wave vectors of each $|k|$ shell. After construction, `shape` is
  known; after `bind` (in the simulation), `k` gives the shell radii and `n_vectors` how many
  vectors each shell has. See [the analysis page](analysis.md).

Requirements are checked when the simulation is built: `Polarization` and
`OrientationHistogram` need a rotor; the distance observables need translation; the two
rotational observables need 3D translation with a rotor (the structure factor also needs
every dimension periodic, and allows `l_max=0` without a rotor).

### Reading the block means

```py
blocks = list(sim.run(n_blocks=200, sweeps_per_block=50))
energy = np.array([b.means["energy"] for b in blocks])  # (n_blocks, 3): V_c, T, E per particle
g = np.mean([b.means["g_r"] for b in blocks], axis=0)  # (n_bins,)
```

The bin edges of a histogram observable are available as `obs.bin_edges` (`n_bins + 1`
edges; a copy). **Keep your own reference to the observable** to read them later, because
`Simulation` does not expose its observables:

```py
g_r = pigs.PairCorrelation(r_max=5.0, n_bins=50)
sim = pigs.Simulation(..., observables=[pigs.MixedEnergy(), g_r])
centres = (g_r.bin_edges[:-1] + g_r.bin_edges[1:]) / 2
```

For uncertainty estimates see [Analysis](analysis.md).

## Writing your own

An observable needs three things: a `name`, a `shape` and a `measure(view)` method that
returns an array of exactly that shape (anything else raises when the block is
accumulated). Subclassing {py:class}`pigs.ObservableBase` is the convenient way; the
{py:class}`pigs.Observable` protocol is all the library requires, so any object with these
members works. Observables run once per sweep, so plain NumPy code is fine; call an
`@njit` helper from `measure` if it is expensive.

`view` is a read-only {py:class}`pigs.PathView` of the current path:

| Attribute or method | Gives |
|---|---|
| `view.x`, `view.u`, `view.v_slice` | The full path (positions, orientations) and the potential at each slice |
| `view.center()` | `(x, u)` of the centre slice, shapes `(N, d)` and `(N, 3)`: where diagonal observables belong |
| `view.ends()` | `((x0, u0), (xM, uM))`, the two end slices where $\Psi_T$ sits |
| `view.slices(window)` | `(x, u)` of the $2w+1$ slices around the centre, for averaging |
| `view.displacement(xi, xj)` | boundary-aware displacement $\mathbf x_i-\mathbf x_j$ (minimum image if periodic), on single vectors or broadcast arrays |
| `view.unwrapped()` | continuous worldlines, rebuilt from the minimum-image links, under periodic boundaries |
| `view.system`, `view.grid` | the system and the time grid |

Positions in `view.x` are wrapped into the box, so use `displacement` for any distance.

```python
import numpy as np
import pigs


class MeanSquareRadius(pigs.ObservableBase):
    name = "r2"
    shape = ()

    def measure(self, view):
        x, _ = view.center()  # centre slice: (N, d), (N, 3)
        return np.mean((x * x).sum(axis=1))


class AlongZ(pigs.ObservableBase):
    """Mean of u_z: bind() fetches what the observable needs once, before sampling."""

    name = "mz"
    shape = ()

    def bind(self, simulation, system, grid):
        if system.rotation is None:
            raise ValueError("AlongZ needs a rotor")

    def measure(self, view):
        return view.center()[1][:, 2].mean()
```

If an observable needs information from the simulation (the trial wavefunction, the box
size, the system), override `bind(self, simulation, system, grid)`. It is called once
before sampling starts; validate there and raise `ValueError` for a system the
observable cannot handle. This is where the built-ins fix their normalisation and check
`r_max` against the box.

A complete run with built-in and custom observables on a tiny periodic fluid of four
rotors (free particles, only to show the plumbing):

```python
system = pigs.System(
    n_particles=4,
    translation=pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(4.0)),
    rotation=pigs.LinearRotor(B=1.0),
)
g_rot = pigs.RotationalPairCorrelation(r_max=2.0, n_bins=4, l_max=1)
sim = pigs.Simulation(
    system,
    potential=pigs.Potential(),
    trial=pigs.ConstantTrial(),
    grid=pigs.TimeGrid(beta=0.25, n_slices=9),
    observables=[
        pigs.MixedEnergy(),
        pigs.PairCorrelation(r_max=2.0, n_bins=4),
        g_rot,
        MeanSquareRadius(),
        AlongZ(),
    ],
    rng=pigs.default_rng(3),
    initial=lambda system, rng: (rng.uniform(0, 4.0, (4, 3)), rng.normal(size=(4, 3))),
)
sim.equilibrate(20, tune=True)
blocks = list(sim.run(n_blocks=4, sweeps_per_block=5))
print({key: value.shape for key, value in blocks[0].means.items()})
print(g_rot.channels[:4], g_rot.bin_edges)
```

Here `initial` is a callable `f(system, rng)` returning positions and orientations;
orientations are normalised and positions wrapped into the box.
