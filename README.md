# pigs

**Path Integral Ground State Monte Carlo for particles with translational and rotational
degrees of freedom.**

`pigs` computes exact (up to statistical and controlled time-step errors) ground-state
properties of systems of bosons. Each particle can move in $d$ dimensions, rotate as a
linear rotor, or both. Examples include polar molecules, dipolar gases and rotor
lattices. The Monte Carlo engine is C++ (built when you install the package). You write the
potential, trial wavefunction and observables in Python, with Numba `@njit` functions to
try an idea quickly, or in C++ that `pigs` compiles on first use for full speed; the
common potentials and trial wavefunctions are built in.

> **Status: functional, pre-release (v0.1 in development).** Simulations of translating
> and rotating particles run end to end and are validated against exact results. v0.1 is
> feature complete apart from the items under
> [Limitations and roadmap](#limitations-and-roadmap), chiefly long-range interactions
> between moving particles in a periodic box.

---

## Contents

- [Features](#features)
- [Documentation](#documentation)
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
  trial wavefunctions and observables, either as Numba `@njit` functions (quick to try) or in
  C++ (`Potential.from_cpp`, `TrialWavefunction.from_cpp`, `CustomPotential.from_cpp`),
  which `pigs` compiles with the system C++ compiler on first use and caches on disk. A
  potential or trial may mix built-in, Numba and C++ terms.
- Parameters are runtime arguments (named fields for C++ terms), so you can scan a coupling
  constant without recompiling.
- Built-in components:
  - potentials (C++ terms compiled into the package): harmonic and quartic traps, external
    field, dipole–dipole, coupling tensor;
  - trial wavefunctions: Gaussian, exponential, field-aligned rotor;
  - observables: energy, $g(r)$, radial density, polarisation, orientation histogram.
- Contract checkers (`pigs.testing`) for new components.

**Engineering**

- The Monte Carlo loop is C++: a sweep is one call into the engine, which releases the GIL.
- **Bring your own random number generator.** Any `numpy.random.Generator` works. The
  default is PCG64DXSM, with independent streams per replica.
- **No I/O inside the library.** Results are NumPy arrays and plain Python objects, so
  you can save them in any format.
- **Exact restart.** `get_state()`/`set_state()` give a plain-data checkpoint, including
  the RNG state.
- **Single-threaded, but safe to run many simulations in threads or processes.**
- Error analysis built in: binning, autocorrelation time, jackknife.

---

## Documentation

The full documentation (a user guide, how the algorithms work, the API reference and the
examples) is built with Sphinx:

```bash
uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`.

---

## Installation

Requirements: Python ≥ 3.10, NumPy ≥ 1.26, Numba ≥ 0.59 (for `@njit` terms), SciPy ≥ 1.15, a
C++20 compiler (GCC ≥ 10 or Clang ≥ 13) and CMake ≥ 3.18. Installing builds the C++ engine
`pigs._core` (see [building](docs/developer/building.md)); the compiler is also used at run
time for C++ terms that you write.

Using [uv](https://docs.astral.sh/uv/), recommended:

```bash
git clone <repository-url> python_pigs
cd python_pigs
uv sync                # creates .venv with pigs (editable) and the dev tools
uv run pytest          # run the test suite
```

Or with pip:

```bash
pip install -e .                # library only (builds the C++ extension)
pip install -e . pytest         # plus what the tests need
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

sim.equilibrate(200, tune=True)
blocks = list(sim.run(n_blocks=128, sweeps_per_block=10))  # a real run is much longer

energy = np.array([b.means["energy"] for b in blocks])  # (block, 3): V_c, T, E per particle
print("E0 =", energy[:, 2].mean())
```

[`examples/`](examples/) contains complete scripts. Each runs with
`uv run python examples/<name>.py [--quick]`, prints results with error bars and, where
one exists, compares them with an exact result:

- `single_dipole.py`: a rotor in a field with the built-in `ExternalField` and
  `FieldAlignedRotorTrial`, a checkpoint and restart, and a comparison with exact
  diagonalisation;
- `harmonic_trap.py`: bosons in a 3D harmonic trap, with `PairCorrelation` and
  `RadialDensity`;
- `coupled_oscillators.py`: two oscillators coupled by a user-written spring, with the
  exact `GaussianTrial * PairGaussianTrial` (zero-variance energy) and an imperfect trial;
- `coupled_rotors.py`: two rotors coupled through a `CouplingTensor`;
- `periodic_potential.py`: bosons in a one-dimensional periodic potential, with a
  user-written potential, trial wavefunction and observable;
- `trapped_dipoles.py`: dipolar rotors moving in a plane in a harmonic trap, polarised by
  a field, with a repulsive core (and `PrimitiveAction`, see the docstring);
- `triangular_lattice.py`, `striped_lattice.py`: dipolar rotors pinned on 2D lattices,
  with Ewald-summed couplings (`striped_lattice.py` also uses species labels and a custom
  trial wavefunction);
- `dipolar_chain.py`: dipolar rotors on a periodic chain, with a closed-form image sum;
- `rotor_fluid_spectrum.py`: an isotropic fluid of rotors, its rotational pair
  correlations and structure factor, and the Bijl–Feynman excitation spectrum.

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

**Limitation: steep repulsive cores.** `ExtrapolatedAction` is not valid for potentials with
a steep repulsive core (hard spheres, $(\sigma/r)^{12}$). Its block weight keeps a coarse
term that sees only the block-end slices, so a configuration with overlapping beads
inside a block is accepted at a small fixed cost instead of an exponentially small
weight, which biases the results. Use `PrimitiveAction`, or a much smaller $\tau$, for
such potentials. See the documentation, "Time grid and actions".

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

```py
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
```

```py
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

**Example: a Lennard-Jones fluid in a periodic box.** These functions run millions of
times per sweep, so the examples write small loops rather than `(dr * dr).sum()`, which
would allocate a temporary array on every call:

```python
@njit
def dot(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit
def lennard_jones(dr, ui, uj, i, j, si, sj, params):
    eps, sigma, rc = params[0], params[1], params[2]
    r2 = dot(dr, dr)
    if r2 > rc * rc:
        return 0.0
    s6 = (sigma * sigma / r2) ** 3
    return 4.0 * eps * (s6 * s6 - s6)


pot = pigs.Potential(pair=lennard_jones, params=np.array([1.0, 1.0, 2.5]), cutoff=2.5)
```

**Example: dipoles in a field.** This reuses the `dot` helper above, uses orientations, combines two potentials with `+`,
and needs 3D translations so that `dr` and `u` have the same length.

```python
@njit
def dipolar(dr, ui, uj, i, j, si, sj, params):
    r2 = dot(dr, dr)
    r = np.sqrt(r2)
    return params[0] * (dot(ui, uj) - 3.0 * dot(ui, dr) * dot(uj, dr) / r2) / (r2 * r)


pot = pigs.Potential(pair=dipolar, params=np.array([0.5])) + pigs.ExternalField(strength=1.0)
```

**Example: species-dependent couplings.** `params` can hold a table (this also reuses
`dot`):

```python
@njit
def soft_core(dr, ui, uj, i, j, si, sj, params):
    return params[si, sj] * np.exp(-dot(dr, dr))


pot = pigs.Potential(pair=soft_core, params=np.array([[1.0, 0.3], [0.3, 2.0]]))
```

**Rules and tips**

- Your functions must compile in Numba's nopython mode: NumPy arrays and scalars only, no
  Python objects.
- **Put every parameter in `params`.** Numba freezes global variables at compile time, so
  changing a global afterwards has no effect. Values in `params` are read at call time, so
  change them in place (`pot.params[0] = 2.0`; for built-in and C++ terms `params` is a
  mapping, `pot.params["k"] = 2.0`) or assign `pot.params = ...` (copied into the
  existing arrays, so a built `Simulation` sees it) without recompiling. `params` is `None`,
  a float64 array (other numbers are converted), or a tuple of such arrays; the shape cannot
  change after construction. Changing a potential's params between sweeps is detected and the
  energies are recomputed automatically.
- **Division by zero gives `inf` or `nan`, it does not raise.** `pigs` recompiles your functions
  with Numba's `error_model="numpy"`, and a move whose energy is not finite is rejected. Helper
  functions that you call and that divide should be declared
  `@njit(error_model="numpy")` too. To keep Python's raising behaviour, declare
  `error_model="python"` on your own function (it is then slower; see
  [Architecture](docs/how-it-works/architecture.md)).
- Avoid allocating arrays inside `pair`, because it is called $O(N)$ times per move:
  array expressions such as `dr * dr` create a temporary on every call. Use loops, and
  avoid `np.dot`, which in Numba needs SciPy's BLAS.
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
  kernels directly (see its docstring), or `pigs.CustomPotential.from_cpp` in C++.
- Check a new potential once:
  `pigs.testing.check_potential(pot, system, rng)`. It verifies pair symmetry and finite
  values.

The first simulation in each process compiles your functions with Numba, which takes a few
seconds. For production runs of a new potential, write it in C++ instead
(`Potential.from_cpp`, see the user guide): it runs within 1.05 to 1.3 times the speed of
hand-written C, against 1.3 to 1.5 for `@njit` (see
[Architecture](docs/how-it-works/architecture.md)).

---

## Writing a trial wavefunction

The trial wavefunction $\Psi_T$ enters only at the two path ends. A good $\Psi_T$ shortens
the $\beta$ needed for convergence and lowers the variance of the energy. It is a Jastrow
form with one- and two-body terms, like the potential:

$$\ln\Psi_T=\sum_i f(x_i,u_i)+\sum_{i<j}w(\mathbf{dr}_{ij},u_i,u_j).$$

The value functions have the same signatures as potential terms. The pair term can depend
on `dr` and on both orientations together. Each term also needs a function for its
derivatives, from which the library computes the local kinetic energy, including the
cross terms between terms. For example, a McMillan pair Jastrow $w=-(b/r)^5$, for which
$\nabla w=5b^5r^{-7}\,\mathbf{dr}$ and $\nabla^2w=-5(7-d)\,b^5r^{-7}$, times a Gaussian:

```python
@njit
def mcmillan(dr, ui, uj, i, j, si, sj, params):
    r2 = dot(dr, dr)  # the loop helper from the potential examples
    return -((params[0] ** 2 / r2) ** 2.5)


@njit
def mcmillan_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    b5 = params[0] ** 5
    r2 = dot(dr, dr)
    r_7 = r2**-3.5
    for a in range(dr.shape[0]):
        grad_dr[a] += 5.0 * b5 * r_7 * dr[a]  # ADD into the gradient buffers
    # Laplacians: in dr, and on the sphere for ui and uj (w does not depend on them)
    return -5.0 * (7.0 - dr.shape[0]) * b5 * r_7, 0.0, 0.0


jastrow = pigs.TrialWavefunction(pair=mcmillan, pair_derivs=mcmillan_derivs, params=np.array([1.1]))
trial = pigs.GaussianTrial(0.2) * jastrow
```

- **One-body terms** take `one_body(x, u, p, species_p, params)` and
  `one_body_derivs(x, u, p, species_p, params, grad_x, grad_u) -> (lap_x, lap_u)`.
  `lap_u` is `0.0` for a term that does not depend on the orientation, also without a
  rotational degree of freedom.
- **Pair terms** take `pair(dr, ui, uj, i, j, species_i, species_j, params)` and
  `pair_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj)
  -> (lap_dr, lap_ui, lap_uj)`: a 3-tuple, one Laplacian per argument that the term
  depends on (`0.0` for the others).
- **Derivative functions add** their gradients into buffers the library has zeroed.
- **Rotor derivatives are taken on the sphere.** `grad_u` must be the tangential gradient
  ($c-(c\cdot u)\,u$ for $f=c\cdot u$), and the returned Laplacian is the
  Laplace–Beltrami operator ($-2\,c\cdot u$). Using the flat-space gradient and
  Laplacian instead is an easy mistake; `pigs.testing.check_trial` catches it.
- **Composition and parameters.** Multiply trial wavefunctions with `*`; `params` then
  becomes a tuple, one entry per term, as for potentials. `ConstantTrial` has no terms and
  adds no entry, so `GaussianTrial * PairGaussianTrial * ConstantTrial` has two. Change
  values in place or by assignment; a built `Simulation` sees both.
- **Division by zero gives `inf` or `nan`, it does not raise** (your functions are recompiled
  with `error_model="numpy"`, and a non-finite proposal is rejected). Helpers that divide
  should be declared `@njit(error_model="numpy")`.
- **Pair cutoffs.** A pair term can have a `cutoff`, beyond which it is zero. Under
  periodic boundaries the cutoff must be at most half the box. Make the term go smoothly
  to zero there, or the kink biases the energy.
- **Validators.** Both kinds of term accept `name=` and `validator=` (a function of the
  `System` that raises if the term does not fit it).
- **Other trial forms.** For a trial that is not one- plus two-body, use
  `pigs.CustomTrial(log_ratio, kinetic_local, params)` and supply both kernels yourself
  (see its docstring).

Built-in trial wavefunctions (one-body terms, so they combine with each other and with
your own):

- `pigs.ConstantTrial()`: $\Psi_T = 1$;
- `pigs.GaussianTrial(alpha)`: $e^{-\alpha r^2}$ in any dimension;
- `pigs.ExponentialTrial(alpha)`: $e^{-\alpha r}$ for $d\ge2$. Its local energy is
  $+\infty$ at $r = 0$. In $d = 1$ it is rejected, because the kink at the origin would
  bias the mixed energy;
- `pigs.FieldAlignedRotorTrial(a, axis)`: $e^{a\,\hat n\cdot u}$, with `axis`
  normalised (default $z$);
- `pigs.PairGaussianTrial(c)`: the pair factor $e^{-c\sum_{i<j}|x_i-x_j|^2}$ (any sign
  of `c`). With `GaussianTrial` it is exact for coupled harmonic oscillators.

`GaussianTrial`, `PairGaussianTrial` and `ExponentialTrial` reject periodic boxes, where
a function of the wrapped position would jump at the box edge. `GaussianTrial` and
`ExponentialTrial` are also centred on the origin.

Check a new trial wavefunction with `pigs.testing.check_trial(trial, system, rng)`:

- It compares the kinetic energy computed from your derivatives with a finite-difference
  Laplacian of $\ln\Psi_T$ (along geodesics on the sphere for rotors).
- It checks that `log_ratio` is 0 for a null move and antisymmetric, and that pair terms
  are symmetric.

That catches most algebra mistakes. Finite differences cannot see a kink or cusp in
$\Psi_T$, so make sure it is smooth.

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
- `RotationalPairCorrelation(r_max, n_bins, l_max)`: the rotor pair correlations $g_{l_1 l_2 l}(r)$;
- `RotationalStructureFactor(n_shells, l_max)`: the matrix $S_{ab}(k)$ of rotor density modes
  $\rho_{lm}(k)$ on the box's $k$ shells (feed block means to `feynman_spectrum`);
- `Polarization()`;
- `OrientationHistogram(n_bins, axis)`.

---

## Running, results and checkpoints

```python
sim.equilibrate(n_sweeps=100, tune=True)  # a real run is much longer

for block in sim.run(n_blocks=3, sweeps_per_block=10):
    block.index  # block number
    block.means  # {"energy": array(3), ...}
    block.move_stats  # per move: attempts, accepts, per-stage acceptance, negative weights
    block.energy_drift  # largest drift found by the periodic energy recomputation
    block.wall_time
```

**Saving results is up to you.** `run` is a generator, so results can be written as each
block arrives:

```py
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
from pigs.analysis import (
    binning_analysis,
    combine_replicas,
    feynman_spectrum,
    integrated_autocorrelation_time,
    jackknife,
)

e = np.array([b.means["energy"][2] for b in blocks])
sizes, errors = binning_analysis(e)  # the error estimate is where this plateaus
tau_int = integrated_autocorrelation_time(e)  # error = sqrt(2 tau_int var(e) / len(e))

# A nonlinear function of means (here a ratio), from 50 blocks much longer than tau_int:
v_t = np.array([b.means["energy"][:2] for b in blocks])  # (V_c, T) per block
ratio, ratio_err = jackknife(lambda s: s[:, 0].mean() / s[:, 1].mean(), v_t, n_blocks=16)
```

Independent replicas, each with its own error, combine as:

```py
mean, err = combine_replicas(replica_means, replica_errors)
```

All four work along axis 0, so a multi-component observable (such as
`RadialDensity`) is analysed per component in one call. If the binning errors are still
rising at the largest bin sizes, the run is too short for a reliable error. Run longer,
or use independent replicas.

`feynman_spectrum(s, k, lam, B)` turns block means of `RotationalStructureFactor`
(`s = m[0] + 1j * m[1]`) into excitation energies per $k$ shell; it assumes an
orientationally isotropic fluid.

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

```py
from concurrent.futures import ProcessPoolExecutor


def run_replica(k):
    sim = build_simulation(rng=pigs.default_rng(seed=2026, replica=k))
    sim.equilibrate(1000, tune=True)
    return [b.means for b in sim.run(100, 50)]


with ProcessPoolExecutor() as pool:
    results = list(pool.map(run_replica, range(16)))
```

- **Threads also work.** The engine releases the GIL during a sweep, and simulations share no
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
raises otherwise. `DipoleDipole`, an unbounded pair term, is rejected in a periodic box by
this check. You *can* declare such a cutoff for a dipolar interaction, but that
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
[Roadmap and open items](#roadmap-and-open-items), item R1.

### Roadmap and open items

**Planned extensions**

- **R1: long-range interactions between moving particles in a periodic box** (first
  after v0.1). Tabulate the image-summed pair function over the box for a fixed box (for
  dipoles, the six independent components of the dipole tensor on a grid), interpolate it
  smoothly (for example tricubic, with the grid chosen from a requested accuracy), and
  evaluate the singular nearest-image $1/r^3$ term analytically rather than interpolating
  it. Wrap it as an `images="included"` pair term, composable with a short-range part.
  Tests: agreement with direct Ewald evaluation at random displacements (near the cell
  boundary and near $\mathbf{dr}=0$ too); periodicity and $i\leftrightarrow j$ symmetry
  (`check_potential`); frozen particles on lattice sites reproduce the `CouplingTensor`
  of `pigs.potentials.lattice_sums`; independence of the Ewald splitting and replica
  count. Physics: a small dipolar system in a periodic box against an independent
  reference, and convergence in box size. Record the cost per pair evaluation in
  `benchmarks/README.md`.
- **R2: the broken path and off-diagonal estimators** (for example one-body density
  matrices). Cut the path at the centre slice into two beads $c_L$, $c_R$ that carry half
  the action weight each; add open/close moves (worm-like) and fix the normalisation by
  the fraction of time spent open or by a sum rule. Diagonal observables then need a way to
  be disabled or flagged while a cut is open rather than silently biased.
- **R3: nonlinear rotors** (symmetric and asymmetric tops): a new degree of freedom with a
  quaternion state: a C++ DOF class in `cpp/` with the methods of the existing ones, passing
  `tests/unit/test_dof_contracts.py`.
- **R4: neighbour lists and many-body potentials** beyond `CustomPotential`.

**Open items**

- **Deep validation.** Several physics tests (`test_single_dipole`, `test_coupled_rotors`,
  `test_action_convergence`, `test_periodic`, `test_rotor_cluster`) reach a precision of
  about 1% of $E$ rather than the $10^{-3}|E|$ target, so a bias of that size could still
  pass. Rerun their exact comparisons at about 64× the sweeps with fresh seeds and pool
  them, with `benchmarks/deep_validation.py`, on a machine with more cores. Four of these
  modules first need the runner's convention (module-level `SEEDS` and
  `SWEEPS_PER_BLOCK`, `samples(config)` and `exact(config)`); see `benchmarks/README.md`.
- **The batched (SIMD) pair form on x86.** The C++ engine is within 1.05 to 1.3 times the
  speed of hand-written C on the aarch64 dev machine, where a SIMD batch has two lanes and the
  batched and scalar forms are the same code. Measure it with AVX2 / AVX-512
  (`benchmarks/run_x86.sh`) and decide whether xsimd pays.
- **Python overhead per sweep in small systems.** `Simulation.run` calls the engine and
  measures the observables from Python once per sweep, which costs 8 to 13 µs whatever the
  size, so a one-particle sweep is mostly Python. If small systems matter, measure every k
  sweeps, or move the built-in observables into the engine (see `benchmarks/README.md`).
- **Higher-order actions with hard cores.** `ExtrapolatedAction` is not valid for steep
  repulsive cores (its `coarse_dominated` statistic detects this). A higher-order option
  that is valid there, such as a pair-product action, is future work.
- **Feynman spectrum beyond isotropic fluids.** `feynman_spectrum` assumes a uniform
  single-particle orientation distribution. The exact $F$ matrix is a single-particle
  average that could be measured as an observable for polarised or ordered phases.

## For developers

### Layout

```
src/pigs/
  simulation.py  system.py  path.py  boundary.py  rng.py  state.py  accumulators.py
  dof/           degrees of freedom (translation, linear rotor, rotor propagator)
  action/        primitive and extrapolated actions
  potentials/    potential definitions, built-ins (C++ terms), Numba term kernels
  trial/         trial wavefunctions
  moves/         bisection, single bead, rigid, schedule (configuration; the engine is C++)
  observables/   built-in observables
  analysis/      error analysis
  testing.py     contract checkers for user components
  _cxx.py  _plugins.py  _cpp.py  _assembly.py   run-time C++ compiler, plugins, engine assembly
  include/pigs/  C++ headers: the plugin ABI and the term API (shipped with the package)
cpp/             the C++ engine (nanobind module pigs._core)
tests/unit/      fast tests, one file per module
tests/physics/   regression tests against exact results (marked slow)
tests/helpers/   statistical assertions, exact reference solutions, shared setups
examples/        user-facing scripts
docs/            Sphinx documentation (MyST Markdown)
benchmarks/      engine against C, per-sweep overhead, deep validation (not run in CI)
```

### Design documentation

The [documentation](#documentation) explains the design: *How it works* covers the PIGS
method, the actions, the moves, the energy cache, the architecture (the C++ engine, the plugin ABI and the
three ways to write physics), and the RNG and concurrency rules; the *Development* pages cover the layout, the
testing policy and the conventions.

### Tests

```bash
uv run pytest                 # everything
uv run pytest -m "not slow"   # skip the physics regression tests
uv run pytest tests/unit/test_action_extrapolated.py -k negative
```

The physics tests (marker `slow`) compare complete simulations with exact references
(`tests/helpers/reference.py`). Correctness is established against exact results, not by
comparison with other codes.

### Checks

Every change must pass the same five checks that CI runs
([.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
uv run ruff check             # lint (`--fix` applies the safe fixes)
uv run ruff format --check    # formatting (`uv run ruff format` applies it)
uv run pyright                # type check: src, tests, examples and benchmarks
uv run pytest -m "not slow"   # fast tests
uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html  # docs
```

The configuration for all of them is in `pyproject.toml`: 100-column lines, and annotated
parameters for every function in `src/pigs` (tests and examples need not be annotated).
Pyright is the same checker VS Code's Pylance uses, so the editor shows the same errors;
`pyright[nodejs]` gets Node.js from PyPI, so nothing else needs installing.
CI runs the tests on Python 3.10, 3.12 and 3.14. The slow tests run on pushes to `main`
and on demand.

### Conventions

- **The hot path is C++** (`cpp/`, `src/pigs/include/pigs/`) and allocates nothing per
  attempt. Numba is used only for user `@njit` terms, never with `cache=True`: Numba's disk
  cache does not notice changes to functions called from another module.
- **No mutable module-level state.** Everything belongs to a `Simulation`; this is what
  makes the library thread-safe.
- **Acceptance tests compare in log space** against `rng.random()`, which is in
  $[0, 1)$. Counters are `int64`.
- **New moves need detailed-balance tests** (`tests/unit/test_moves_detailed_balance.py`)
  that check the sampled distribution against an exact one on a small system.
- **New degrees of freedom** are C++ classes (in `cpp/`) with the kernels listed in
  `DegreeOfFreedom` (`pigs/dof/base.py`) and a Python configuration class. Every move then
  works with them unchanged.
- **New actions** are C++ classes (in `cpp/`) with an `Action` configuration class
  (`pigs/action/base.py`), which must state their requirement on the number of slices in
  `validate`.

---

## License

GNU General Public License v3.0 or later; see [LICENSE](LICENSE).
