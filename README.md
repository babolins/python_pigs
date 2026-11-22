# pigs

**Path Integral Ground State Monte Carlo for particles with translational and rotational
degrees of freedom.**

`pigs` computes exact (up to statistical and controlled time-step errors) ground-state
properties of systems of bosons. Each particle can move in $d$ dimensions, rotate as a
linear rotor, or both. Examples include polar molecules, dipolar gases and rotor
lattices. You write the potential, trial wavefunction and observables in Python. The
library compiles them into its Monte Carlo kernels with [Numba](https://numba.pydata.org),
so there is no C or Fortran to write and nothing to rebuild when the physics changes.

> **Status: pre-alpha, not yet functional.** The foundations are implemented and tested:
> random numbers, geometry, boundaries, the time grid, path storage and the
> degree-of-freedom kernels, including the rotor propagator. Potentials, trial
> wavefunctions, actions, moves and the `Simulation` driver are still stubs that raise
> `NotImplementedError`, so nothing can be simulated yet. This README describes the target
> API, which the stubs already follow. The library re-implements an earlier Fortran code,
> kept in [`legacy/`](legacy/).

---

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Concepts and units](#concepts-and-units)
- [Configuring a simulation](#configuring-a-simulation)
- [Writing a potential](#writing-a-potential)
- [Writing a trial wavefunction](#writing-a-trial-wavefunction)
- [Writing an observable](#writing-an-observable)
- [Running, results and checkpoints](#running-results-and-checkpoints)
- [Boundary conditions](#boundary-conditions)
- [Running replicas in parallel](#running-replicas-in-parallel)
- [Limitations and roadmap](#limitations-and-roadmap)
- [For developers](#for-developers)
- [License](#license)

---

## Features

**Physics**

- Ground-state (T = 0) PIGS. Particles are distinguishable, which is exact for bosonic
  ground states because they are nodeless.
- Degrees of freedom: translations in any dimension, and linear rotors
  (`LinearRotor`). Each can be present, absent or frozen.
- Mixtures: per-particle masses ($\lambda$), rotational constants ($B$) and species
  labels.
- Two actions:
  - `PrimitiveAction`: 2nd order, error $O(\tau^2)$, minimal constraints. Use it as a
    reference and for testing.
  - `ExtrapolatedAction`: 6th order (Zillich, Mayrhofer and Chin, 2010). Allows much
    larger time steps.
- Moves: multilevel bisection, single-bead and rigid-worldline moves. Each is written once
  and works for every degree of freedom.
- Boundaries: open, or periodic orthorhombic. Periodicity can be chosen per dimension,
  for slab or wire geometries. Under periodic boundaries, long-range interactions are
  supported for pinned lattices only in v0.1 (see
  [Limitations and roadmap](#limitations-and-roadmap)).

**Extensibility**

- User-written potentials (one-body plus pairwise, or anything via `CustomPotential`),
  trial wavefunctions and observables.
- Parameters are runtime arguments, so you can scan a coupling constant without
  recompiling.
- Built-in components:
  - potentials: harmonic and quartic traps, external field, dipole–dipole, coupling
    tensor;
  - trial wavefunctions: Gaussian, exponential, field-aligned rotor;
  - observables: energy, $g(r)$, radial density, polarisation, orientation histogram.
- Contract checkers (`pigs.testing`) for new components.

**Engineering**

- Each sweep runs as a single compiled call, and the compiled code releases the GIL.
- **Bring your own random number generator.** Any `numpy.random.Generator` works. The
  default is PCG64DXSM, with independent streams per replica.
- **No I/O inside the library.** Results are NumPy arrays and plain Python objects, so
  you can save them in any format.
- **Exact restart.** `get_state()`/`set_state()` give a plain-data checkpoint, including
  the RNG state.
- **Single-threaded, but safe to run many simulations in threads or processes.**
- Error analysis built in: binning, autocorrelation time, jackknife.

---

## Installation

Requirements: Python ≥ 3.10, NumPy ≥ 1.26, Numba ≥ 0.59.

Using [uv](https://docs.astral.sh/uv/), recommended:

```bash
git clone <repository-url> python_pigs
cd python_pigs
uv sync                # creates .venv with pigs (editable) and the dev tools
uv run pytest          # run the test suite
```

Or with pip:

```bash
pip install -e .                # library only
pip install -e . pytest scipy   # plus what the tests need
```

---

## Quick start

A single linear rotor in a field, $V=-u\cos\theta$:

```python
import numpy as np
import pigs

system = pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=1.0))

sim = pigs.Simulation(
    system,
    potential=pigs.ExternalField(strength=2.0),  # V = -2 cos(theta)
    trial=pigs.FieldAlignedRotorTrial(a=1.0),  # Psi_T = exp(cos(theta))
    grid=pigs.TimeGrid(beta=8.0, n_slices=257),
    observables=[pigs.MixedEnergy(), pigs.OrientationHistogram(n_bins=50)],
    rng=pigs.default_rng(seed=1),
)

sim.equilibrate(1000, tune=True)
blocks = list(sim.run(n_blocks=200, sweeps_per_block=50))

energy = np.array([b.means["energy"] for b in blocks])  # (block, 3): V_c, T, E per particle
print("E0 =", energy[:, 2].mean())
```

[`examples/`](examples/) contains complete scripts:

- `single_dipole.py`: the same problem, with a hand-written potential and trial
  wavefunction;
- `harmonic_trap.py`: replicas run in parallel.

---

## Concepts and units

- **Units.** Use any consistent units with $\hbar=1$:
  - $\lambda=\hbar^2/2m$ and $B=\hbar^2/2I$ are in the same energy units as the potential;
  - $\beta$ is in inverse energy units.
- **Hamiltonian.**
  $H=\sum_i[-\lambda_i\nabla_i^2+B_i\mathbf L_i^2]+\sum_iV_1(i)+\sum_{i<j}V_2(i,j)$.
- **Path.** Each particle has $M$ beads at imaginary times $0,\tau,\dots,\beta$, with
  $\tau=\beta/(M-1)$. The trial wavefunction $\Psi_T$ sits at the two ends.
  - Diagonal observables are measured at the centre slice.
  - The energy is the mixed estimator at the ends.
  - Results converge to the ground state as $\beta\to\infty$ and $\tau\to0$. Check both
    in your own studies.
- **Sweep.** By default, enough move attempts that every bead of every particle and
  degree of freedom is proposed about once.
- **Block.** A group of sweeps whose observable samples are averaged into one
  `BlockResult`.

Coordinates are stored as `x` with shape `(M, N, d)` and orientations as `u` with shape
`(M, N, 3)`. If a degree of freedom is absent, its last dimension is 0.

---

## Configuring a simulation

### The system

```python
system = pigs.System(
    n_particles=64,
    translation=pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(10.0)),
    rotation=pigs.LinearRotor(B=np.full(64, 1.0)),  # scalar or per-particle array
    species=np.zeros(64, dtype=int),  # optional, passed to potentials
)
```

Leave out `translation` or `rotation` if a particle doesn't have that degree of freedom.
To **freeze** a degree of freedom, for example rotors pinned to lattice sites, include it
but give it no moves in the schedule.

### Time grid and action

The number of slices must satisfy the requirements of the action and the moves:

| Choice | Requirement on `n_slices` (M) | Examples |
|---|---|---|
| `PrimitiveAction()` | odd | 3, 5, …, 129, 131, … |
| `ExtrapolatedAction()` (default) | (M − 1) divisible by 8 | 9, 17, …, 129, 257, … |
| `Bisection(levels=L)` | M − 1 ≥ 2^L | L = 3 needs M ≥ 9 |

```python
grid = pigs.TimeGrid(beta=8.0, n_slices=257)
action = pigs.ExtrapolatedAction(negative_policy="reject")  # or pigs.PrimitiveAction()
```

The extrapolated action's weight can occasionally become negative. `negative_policy`
controls what happens: `"reject"` (the default) rejects the move, and `"raise"` raises an
error. The fraction of negative weights is always reported in the move statistics.

Rejecting is an approximation: it samples $\max(w, 0)$ instead of $w$. At moderate time
steps, with reasonable parameters, well-formed proposals almost never have a negative
weight, and the bias is negligible. **Watch the reported fraction.** If it is more than a
rare event, or grows as you change parameters, the time step is too large for the
extrapolated action at those parameters: reduce τ (increase `n_slices`), or compare with
`PrimitiveAction`, which never has negative weights. There is deliberately no automatic
threshold, because what counts as negligible depends on the observable and its error
bar.

### Moves

The default schedule uses bisection for every degree of freedom present, plus occasional
rigid moves. To set it explicitly:

```python
moves = pigs.MoveSchedule(
    [
        (pigs.Bisection("translation", levels=3), 1.0),  # (move, relative weight)
        (pigs.Bisection("rotation", levels=3), 1.0),
        (pigs.RigidMove("translation", scale=0.2), 0.05),  # scale: absolute step length
        (pigs.RigidMove("rotation", scale=0.3), 0.05),  # scale: absolute angle
    ],
    steps_per_sweep=None,  # None: automatic
)
```

`equilibrate(..., tune=True)` adjusts each move's `scale` towards a target acceptance,
then freezes it. Scales never change during production, because that would break detailed
balance.

### Putting it together

```python
sim = pigs.Simulation(
    system,
    potential=pot,
    trial=trial,
    grid=grid,
    action=action,
    moves=moves,
    observables=[pigs.MixedEnergy(), pigs.PairCorrelation(r_max=5.0, n_bins=100)],
    rng=pigs.default_rng(seed=2026, replica=0),
    initial=lambda system, rng: (rng.uniform(0, 10, (64, 3)), np.tile([0.0, 0.0, 1.0], (64, 1))),
    cache="particle",  # energy-cache strategy: "none", "particle" or "pair"
    check_interval=100,  # sweeps between full energy recomputations (drift check)
)
```

`initial` can be any of:

- a single configuration `(x0, u0)`, which is copied to every slice;
- a full path `(x, u)` with shapes `(M, N, ·)`;
- a callable `f(system, rng)` that returns `(x0, u0)` (or a full path).

Use a zero-width array such as `np.zeros((N, 0))` for an absent degree of freedom.
Positions are wrapped into the box and orientations are normalised.

### Random number generator

```python
rng = pigs.default_rng(seed=2026, replica=3)  # PCG64DXSM, stream for replica 3
rng = np.random.Generator(np.random.Philox(42))  # or any NumPy Generator
gens = pigs.spawn_rngs(seed=2026, n=16)  # 16 independent generators
```

The simulation takes ownership of its generator. Never share one generator between
simulations running at the same time.

---

## Writing a potential

A potential has a one-body term, a pair term, or both. Each is a Numba `@njit` function
with a fixed signature:

```python
from numba import njit


@njit
def one_body(x, u, p, species_p, params):
    """Energy of particle p alone. x: position (d,), u: orientation (3,)."""
    ...


@njit
def pair(dr, ui, uj, i, j, species_i, species_j, params):
    """Energy of pair (i, j). dr = x_i - x_j (minimum image if periodic).
    Must be symmetric under swapping i and j."""
    ...


pot = pigs.Potential(one_body=one_body, pair=pair, params=params, cutoff=float("inf"))
```

**Example: a Lennard-Jones fluid in a periodic box.**

```python
@njit
def lennard_jones(dr, ui, uj, i, j, si, sj, params):
    eps, sigma, rc = params[0], params[1], params[2]
    r2 = (dr * dr).sum()
    if r2 > rc * rc:
        return 0.0
    s6 = (sigma * sigma / r2) ** 3
    return 4.0 * eps * (s6 * s6 - s6)


pot = pigs.Potential(pair=lennard_jones, params=np.array([1.0, 1.0, 2.5]), cutoff=2.5)
```

**Example: dipoles in a field.** This uses orientations, combines two potentials with `+`,
and needs 3D translations so that `dr` and `u` have the same length.

```python
@njit
def dipolar(dr, ui, uj, i, j, si, sj, params):
    r2 = (dr * dr).sum()
    r = np.sqrt(r2)
    return params[0] * (np.dot(ui, uj) - 3.0 * np.dot(ui, dr) * np.dot(uj, dr) / r2) / (r2 * r)


pot = pigs.Potential(pair=dipolar, params=np.array([0.5])) + pigs.ExternalField(strength=1.0)
```

**Example: species-dependent couplings.** `params` can hold a table:

```python
@njit
def soft_core(dr, ui, uj, i, j, si, sj, params):
    return params[si, sj] * np.exp(-(dr * dr).sum())


pot = pigs.Potential(pair=soft_core, params=np.array([[1.0, 0.3], [0.3, 2.0]]))
```

**Rules and tips**

- Your functions must compile in Numba's nopython mode: NumPy arrays and scalars only, no
  Python objects.
- **Put every parameter in `params`.** Numba freezes global variables at compile time, so
  changing a global afterwards has no effect. Values in `params` can change between runs
  without recompiling. `params` can be an array, a tuple of arrays, or any other
  Numba-compatible value.
- Avoid allocating arrays inside `pair`, because it is called $O(N)$ times per move.
- Under periodic boundaries:
  - set `cutoff` for short-range interactions; the simulation checks it against half the
    box length;
  - one-body terms must be periodic in the box length.
- Long-range interactions under periodic boundaries are split in two and added
  together: the short-range part as an ordinary pair term with a `cutoff`, and the
  long-range part as a pair term that already sums every periodic image
  (`images="included"`). For pinned lattices, `pigs.potentials.lattice_sums` computes the
  image sums by Ewald summation for a `CouplingTensor`.
- For many-body terms or neighbour lists, use
  `pigs.CustomPotential(particle_energy, slice_energy, params)` and supply the two energy
  kernels directly (see its docstring).
- Check a new potential once:
  `pigs.testing.check_potential(pot, system, rng)`. It verifies pair symmetry and finite
  values.

The first simulation in each process compiles your functions, which takes a few seconds.

---

## Writing a trial wavefunction

The trial wavefunction $\Psi_T$ enters only at the two path ends. A good $\Psi_T$ shortens
the $\beta$ needed for convergence and lowers the variance of the energy. You supply two
`@njit` functions:

```python
@njit
def log_ratio(x_end, u_end, p, xp, up, params):
    """ln Psi(new) - ln Psi(old) when particle p in the end slice (x_end, u_end)
    moves to (xp, up)."""
    ...


@njit
def kinetic_local(x_end, u_end, lam, B, params):
    """sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi for one end slice.
    lam and B are per-particle arrays."""
    ...


trial = pigs.TrialWavefunction(log_ratio, kinetic_local, params=params)
```

The library adds the potential energy to `kinetic_local` to form the local energy, and
computes the mixed estimator itself.

**Product trial wavefunctions.** For $\ln\Psi=\sum_i f(x_i,u_i)$ you only need the
one-particle pieces. For example, a Gaussian $\phi=e^{-a r^2}$, for which
$-\lambda\nabla^2\phi/\phi=\lambda(2ad-4a^2r^2)$:

```python
@njit
def log_phi(x, u, params):
    return -params[0] * (x * x).sum()


@njit
def kinetic_one_body(x, u, lam, B, params):
    a = params[0]
    return lam * (2.0 * a * x.shape[0] - 4.0 * a * a * (x * x).sum())


trial = pigs.ProductTrial(log_phi, kinetic_one_body, params=np.array([0.4]))
```

Built-in trial wavefunctions:

- `pigs.ConstantTrial()`: $\Psi_T = 1$;
- `pigs.GaussianTrial(alpha)`;
- `pigs.ExponentialTrial(alpha)`;
- `pigs.FieldAlignedRotorTrial(a, axis)`.

Check a new trial wavefunction with `pigs.testing.check_trial(trial, system, rng)`. It
compares `kinetic_local` against a finite-difference Laplacian built from `log_ratio`,
which catches most algebra mistakes.

---

## Writing an observable

Observables are evaluated once per sweep, so they can be plain NumPy code. An observable
needs three things: a `name`, a `shape`, and a `measure(view)` method that returns an
array of that shape. The library averages the samples within each block.

```python
class MeanSquareRadius(pigs.ObservableBase):
    name = "r2"
    shape = ()

    def measure(self, view):
        x, _ = view.center()  # centre slice: (N, d), (N, 3)
        return np.mean((x * x).sum(axis=1))
```

`view` is a read-only `PathView` of the current path:

| Attribute or method | Gives |
|---|---|
| `view.x`, `view.u`, `view.v_slice` | The full path and the potential at each slice |
| `view.center()` | The centre slice, where diagonal observables belong |
| `view.ends()` | The two end slices |
| `view.slices(window)` | `2*window + 1` slices around the centre, for averaging |
| `view.displacement(xi, xj)` | Boundary-aware (minimum-image) displacement |
| `view.unwrapped()` | Continuous worldlines, under periodic boundaries |
| `view.system`, `view.grid` | The system and time grid |

If an observable needs information from the simulation, such as the trial wavefunction or
box size, override `bind(self, simulation, system, grid)`. It is called once before
sampling starts. For expensive observables, call an `@njit` helper from `measure`.

Built-in observables:

- `MixedEnergy()`: per-particle $(V_c, T, E)$;
- `CenterPotential(window=0)`;
- `PairCorrelation(r_max, n_bins)`;
- `RadialDensity(r_max, n_bins)`;
- `Polarization()`;
- `OrientationHistogram(n_bins, axis)`.

---

## Running, results and checkpoints

```python
sim.equilibrate(n_sweeps=2000, tune=True)

for block in sim.run(n_blocks=500, sweeps_per_block=50):
    block.index  # block number
    block.means  # {"energy": array(3), "g_r": array(100), ...}
    block.move_stats  # per move: attempts, accepts, per-level acceptance, negative weights
    block.energy_drift  # largest drift found by the periodic energy recomputation
    block.wall_time
```

**Saving results is up to you.** `run` is a generator, so results can be written as each
block arrives:

```python
import h5py  # or np.savez, pandas, zarr, a database, ...

with h5py.File("run.h5", "w") as f:
    dset = f.create_dataset("energy", shape=(0, 3), maxshape=(None, 3))
    for block in sim.run(n_blocks=500, sweeps_per_block=50):
        dset.resize(block.index + 1, axis=0)
        dset[block.index] = block.means["energy"]
```

**Checkpoint and restart.** The state is plain data, including the RNG state, so a
restarted run continues the exact same Markov chain:

```python
import pickle

with open("checkpoint.pkl", "wb") as f:
    pickle.dump(sim.get_state(), f)

# later, after building an identically configured Simulation:
with open("checkpoint.pkl", "rb") as f:
    sim.set_state(pickle.load(f))
```

**Error analysis.** Block means are still correlated in time. Estimate errors with:

```python
from pigs.analysis import binning_analysis, integrated_autocorrelation_time, combine_replicas

e = np.array([b.means["energy"][2] for b in blocks])
sizes, errors = binning_analysis(e)  # the error estimate is where this plateaus
tau_int = integrated_autocorrelation_time(e)
```

Always check convergence in both $\beta$ and $\tau$. With `PrimitiveAction` the time-step
error scales as $\tau^2$, and with `ExtrapolatedAction` as $\tau^6$ or better.

---

## Boundary conditions

Boundary conditions apply to translations only. They are attached to `Translation`:

```python
pigs.Translation(ndim=3, lam=0.5)  # open (default)
pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(10.0))  # cubic box
pigs.Translation(
    ndim=3, lam=0.5, boundary=pigs.PeriodicBox([10.0, 10.0, np.inf])
)  # slab: periodic in x, y
```

Everything that involves the distance between two positions uses the boundary's
minimum-image displacement. That covers pair potentials, free-particle links, bisection
midpoints and the observable helpers. Your code never handles periodicity itself.

- **Open boundaries.** Something must confine the particles: a trap or a decaying trial
  wavefunction. Otherwise there is no normalisable ground state. In a free,
  translation-invariant system with $\Psi_T = 1$, the centre of mass wanders without
  bound. The energy is still correct, but densities are meaningless.
- **Periodic boundaries.**
  - Coordinates are stored wrapped into the box.
  - Pair interactions use the nearest image only, so they are truncated at half the box
    length, unless the pair term declares `images="included"` (it already sums every
    periodic image). See "Writing a potential" for long-range interactions, and
    [Limitations and roadmap](#limitations-and-roadmap) for what v0.1 cannot do yet.
  - The simulation warns if path links are long compared with the box. That means the
    box is too small for the chosen $\beta$ and bisection level.

---

## Running replicas in parallel

The library is single-threaded by design, and independent replicas are embarrassingly
parallel. Give each replica its own generator and run them however you like:

```python
from concurrent.futures import ProcessPoolExecutor


def run_replica(k):
    sim = build_simulation(rng=pigs.default_rng(seed=2026, replica=k))
    sim.equilibrate(1000, tune=True)
    return [b.means for b in sim.run(100, 50)]


with ProcessPoolExecutor() as pool:
    results = list(pool.map(run_replica, range(16)))
```

- **Threads also work.** The compiled kernels release the GIL, and simulations share no
  state.
- **Cluster array jobs:** pass the array index as `replica`. Streams from the same seed
  and different replica numbers are independent.

---

## Limitations and roadmap

### Long-range interactions between moving particles in a periodic box

**v0.1 cannot simulate long-range interactions, such as dipole–dipole, between particles
that move in a periodic box.** A dipolar gas or liquid under periodic boundaries is
therefore out of reach for now. What does work:

| Situation | Long-range interactions in v0.1 |
|---|---|
| Open boundaries, or particles in a trap | Supported. Every pair is evaluated exactly. |
| Pinned sites on a periodic lattice (rotors on a lattice) | Supported. `pigs.potentials.lattice_sums` sums every periodic image by Ewald summation into a `CouplingTensor`. |
| Moving particles in a periodic box, short-range interactions | Supported. Declare a `cutoff` of at most half the box length. |
| Moving particles in a periodic box, long-range interactions | **Not supported.** Planned first after v0.1 (below). |

The library will not silently approximate the last case. A pair term evaluated at the
nearest image must declare a `cutoff` of at most half the box length, and the simulation
raises otherwise. You *can* declare such a cutoff for a dipolar interaction, but that
changes the model rather than approximating it: in two and three dimensions the
neglected tail of a dipolar sum shrinks only slowly with the cutoff, so the results
describe a different, truncated interaction. Do this only if a truncated interaction is
what you mean to study.

**Roadmap.** The fix needs no change to the design. An interaction summed over all
periodic images is still a pair interaction, one that is periodic in the displacement, so
it fits the existing pair interface and energy cache. The plan is to tabulate the
image-summed pair function over the box with the same Ewald core that v0.1 uses for
pinned lattices, and to use it as an `images="included"` pair term, added with `+` to a
short-range part. The interface and validation for such terms are already in v0.1. See
the roadmap in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md#roadmap-after-v01), item R1.

### Also not in v0.1

- The broken path and off-diagonal estimators (for example one-body density matrices).
- Nonlinear rotors (asymmetric and symmetric tops).
- Neighbour lists, and many-body potentials other than through `CustomPotential`.

## For developers

### Layout

```
src/pigs/
  simulation.py  system.py  path.py  boundary.py  rng.py  state.py  accumulators.py
  dof/           degrees of freedom (translation, linear rotor, rotor propagator)
  action/        primitive and extrapolated actions
  potentials/    potential definitions, built-ins, energy-cache kernels
  trial/         trial wavefunctions
  moves/         bisection, single bead, rigid, schedule / compiled sweep
  observables/   built-in observables
  analysis/      error analysis
  testing.py     contract checkers for user components
  _kernels/      internal njit helpers
tests/unit/      fast tests, one file per module
tests/physics/   regression tests against exact results (marked slow)
tests/helpers/   statistical assertions, exact reference solutions, kernel harness
examples/        user-facing scripts
legacy/          the original Fortran code (reference only)
```

### Design documents

- [ARCHITECTURE.md](ARCHITECTURE.md): the design. It covers the kernel-factory pattern
  used to compile user code into the hot loop, the data layout, the degree-of-freedom,
  action and move interfaces, RNG and concurrency rules, and how the code is prepared for
  the broken path.
- [LEGACY_REVIEW.md](LEGACY_REVIEW.md): how the Fortran code works, and the bugs and
  design problems the rewrite fixes. IDs such as B1 or N1 in code comments refer to it.

### Tests

```bash
uv run pytest                 # everything
uv run pytest -m "not slow"   # skip the physics regression tests
uv run pytest tests/unit/test_actions.py -k extrapolated
```

Many tests are currently placeholders, marked as skipped. Each one's docstring states what
it must check.

Cross-validation against the legacy Fortran code (marker `legacy`) is skipped by default.
It needs `uv sync --group validation` (for `h5py`), the reference data in
`validation/legacy/reference/`, and `uv run pytest --run-legacy`.

### Checks

Every change must pass the same four checks that CI runs
([.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
uv run ruff check             # lint (`--fix` applies the safe fixes)
uv run ruff format --check    # formatting (`uv run ruff format` applies it)
uv run pyright                # type check: src, tests and examples
uv run pytest -m "not slow"   # fast tests
```

The configuration for all of them is in `pyproject.toml`: 100-column lines, and annotated
parameters for every function in `src/pigs` (tests and examples need not be annotated).
Pyright is the same checker VS Code's Pylance uses, so the editor shows the same errors;
`pyright[nodejs]` gets Node.js from PyPI, so nothing else needs installing.
CI runs the tests on Python 3.10, 3.12 and 3.14. The slow tests run on pushes to `main`
and on demand.

### Conventions

- **Hot-path code is `@njit(nogil=True)`, without `cache=True`.** Numba's disk cache does
  not notice changes to functions called from another module, so it can run stale code
  (ARCHITECTURE.md §2). Kernels that close over user functions are built by factory
  functions; see ARCHITECTURE.md §5.
- **No mutable module-level state.** Everything belongs to a `Simulation`; this is what
  makes the library thread-safe.
- **Acceptance tests compare in log space** against `rng.random()`, which is in
  $[0, 1)$. Counters are `int64`.
- **New moves need detailed-balance tests** (`tests/unit/test_moves_detailed_balance.py`)
  that check the sampled distribution against an exact one on a small system.
- **New degrees of freedom** implement the `DOFKernels` bundle (`pigs/dof/base.py`).
  Every move then works with them unchanged.
- **New actions** implement `Action` (`pigs/action/base.py`), and must state their
  requirement on the number of slices in `validate`.

---

## License

GNU General Public License v3.0 or later; see [LICENSE](LICENSE).
