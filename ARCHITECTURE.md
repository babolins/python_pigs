# `pigs` — Architecture

This document describes the architecture of `pigs`, a Python library for Path Integral
Ground State (PIGS) Monte Carlo of particles with translational and rotational degrees of
freedom. It replaces the Fortran code in [legacy/](legacy/); see
[LEGACY_REVIEW.md](LEGACY_REVIEW.md) for how that code works and what is being fixed.

Section references like "B1" or "A2" point to findings in the legacy review.

---

## 1. Scope

**In scope for the first version**

- Ground-state (T = 0) PIGS with **closed paths only**. Paths are open at the two ends,
  where $\Psi_T$ sits, and continuous everywhere else. There is no broken path.
- $N$ distinguishable particles (§1 of the legacy review explains why this is correct for
  bosonic ground states). Each particle has:
  - a translational DOF $\mathbf r_i\in\mathbb R^d$, which can be absent or frozen;
  - a linear-rotor DOF $\hat n_i\in S^2$, which can also be absent or frozen.
- **User-supplied** potentials, trial wavefunctions and observables, compiled into the hot
  loop.
- **User-supplied random number generator**, with a sensible default.
- Primitive (2nd-order) and extrapolated (6th-order) actions, chosen at runtime.
- Bead, multilevel-bisection and rigid moves, written once and reused for every DOF.

**Explicit non-goals**

- **No I/O formats.** The library returns NumPy arrays and plain Python objects. Writing
  them to HDF5, npz, Zarr or a database is up to the user.
- **No parallelism.** One `Simulation` runs in one thread. Replicas run as independent
  processes or threads managed by the user; the library only guarantees that this is safe
  (§9).
- **No random number generator implementation.** The library uses NumPy `Generator`
  objects (§8).
- **No job submission or configuration-file formats.** Users write Python scripts.

**Designed for, but not built yet**

- The broken path, needed for off-diagonal density matrices (§12).
- Image-summed (Ewald) pair interactions for moving particles in a periodic box: the
  first item on the roadmap (IMPLEMENTATION_PLAN R1). §6.5 reserves the interface.
- Nonlinear rotors, many-body potentials and neighbour lists.

---

## 2. Technology choice: NumPy and Numba

The whole cost of PIGS is in one loop: propose a move, evaluate the change in potential
($O(N)$ per bead), accept or reject. That loop runs $10^5$–$10^6$ times per sweep. It has to
be compiled, and it has to call the *user's* potential without going through Python. That
last requirement decides the technology.

| Option | User writes potentials in | Can the potential be inlined into the hot loop? | Build burden on users |
|---|---|---|---|
| **Numba** | Python (`@njit`) | Yes: kernels are specialised per potential by closure (§5) | None |
| C++ with pybind11 | C++ | Yes, through templates | A compiler and a rebuild per potential (the same problem as the legacy code, A1) |
| Cython | Cython | Only if compiled together | A compiler |
| JAX | Python | Yes, but the sequential scalar-branching Markov chain fits JIT/vmap poorly | None |

**Decision: Numba in nopython mode, with NumPy arrays as the only data containers.**

Two consequences need managing:

- **Compile time.** Kernels specialised per simulation are compiled once per process,
  taking a few seconds. That is negligible for production runs. Nothing uses Numba's disk
  cache (`cache=True`): it is invalidated only when the file defining a function changes,
  not when a function it calls from another module does, so it can silently run stale
  machine code. It also saved only about 2 s of a 65 s test run, because kernels that close
  over user code cannot be cached anyway. A test keeps `cache=True` out of `src/pigs`.
- **Numba restricts what user code can contain.** User potentials and trial
  wavefunctions must be `@njit`-compilable. Observables, which run once per sweep (§7.5),
  may be plain Python.

**Under review: is Numba fast enough?** The choice rested on two expectations: that Numba
code would run close to ahead-of-time compiled code, and that the closure pattern would
let LLVM inline the kernel chain. Step 7.5 measured a translation bisection at 2.7–9.9×
slower than the same move written by hand in C, because calls between compiled closures
were not inlined and paid reference counting on every array argument. After targeted
fixes (step 7.6: parameters selected once per particle, `inline="always"` on the hot
energy and DOF kernels) it is 1.4–1.75×. That gap is acceptable for now, but it took
manual tuning that a C/C++ core would not have needed, and inlining stays fragile
(it depends on code size). Re-measure against C whenever a hot path changes (new moves,
the rotor DOF, pair trial terms, many-body potentials). If the gap grows or the tuning
becomes a maintenance burden, revisit the architecture: for example a C++ core for the
move/energy loop, with user potentials still written in Python and compiled in through
Numba `cfunc`s or generated code. That would cost an indirect call per pair term (the
option rejected in the table) unless the potential is generated as C++.

---

## 3. Layered structure

```
┌──────────────────────────────────────────────────────────────────────────┐
│ User script: builds System, Potential, Trial, Observables, RNG;          │
│ calls Simulation; saves results however it likes                         │
├──────────────────────────────────────────────────────────────────────────┤
│ Simulation (Python)   orchestration, sweeps, blocks, state get/set       │
│   ├─ Accumulators     block averages of observables                      │
│   └─ Observables      called once per sweep (Python or njit)             │
├──────────────────────────────────────────────────────────────────────────┤
│ Kernel assembly (Python, run once): kernel factories close over the      │
│ user's njit functions and build one compiled sweep function              │
├──────────────────────────────────────────────────────────────────────────┤
│ Compiled kernels (Numba)                                                 │
│   moves (bead / bisection / rigid)  ×  DOF kernels (translation, rotor)  │
│   action (primitive / extrapolated)    energy cache + ΔV                 │
│   user potential and trial wavefunction functions (inlined)              │
├──────────────────────────────────────────────────────────────────────────┤
│ NumPy arrays: path coordinates, energy caches, move statistics;          │
│ numpy.random.Generator owned by the simulation                           │
└──────────────────────────────────────────────────────────────────────────┘
```

A **sweep** is compiled end to end: move selection, every move and every acceptance test
run in a single Numba call. Python is entered once per sweep to evaluate observables. The
legacy code would need about $10^6$ moves per sweep at realistic sizes, so per-move Python
dispatch (around 1 µs each) is not acceptable.

---

## 4. Core data model

### 4.1 Imaginary-time grid: `TimeGrid` (`pigs/path.py`)

- `beta`, `n_slices` ($M$), `tau` $=\beta/(M-1)$, and `center_slice` $=(M-1)/2$ (0-based).
- Validates $M$ against the requirements of the chosen action and move set (table in
  §6.2). The primitive action needs only an odd $M$, while the extrapolated action needs
  $(M-1)\equiv0 \pmod 8$. Bisection needs $M-1\ge2^L$.
- `level_tau(k)`: the time step $2^k\tau$ at bisection spacing $2^k$.

### 4.2 Particles and degrees of freedom: `System` (`pigs/system.py`)

```python
system = pigs.System(
    n_particles=N,
    translation=pigs.Translation(ndim=3, lam=0.5, boundary=pigs.OpenBoundary()),
    rotation=pigs.LinearRotor(B=1.0),
)
```

- `lam` and `B` may be scalars or per-particle arrays. Per-particle values make mixtures
  free, removing the single-species limit (A6).
- Either DOF can be `None`, meaning it is absent: its coordinate array has a trailing
  dimension of 0. A DOF that is present but has no moves in the schedule is **frozen**,
  which replaces `r_only`/`t_only` and covers lattice-pinned models.
- Each particle carries an integer `species` label (default 0), which is passed to the
  potentials.

### 4.3 Path state: `Path` (`pigs/path.py`)

| Array | Shape | Meaning |
|---|---|---|
| `x` | `(M, N, d)` | Translational coordinates |
| `u` | `(M, N, 3)` | Unit orientation vectors |
| `v_slice` | `(M,)` | $V(R_s)$, the total potential energy at each slice |
| `e_particle` | `(M, N)` | $e_s(p)=V_\text{ext}(p)+\sum_{j\ne p}v(p,j)$ (energy cache, §5.3) |

The layout is **slice-major and C-contiguous**. The dominant kernel, ΔV of one particle at
one slice, reads all $N$ particles at that slice, so they must be adjacent in memory. Moves
along a single particle's worldline access memory with a stride, but they touch far less
data.

**There are no full shadow copies of the path (`xt`/`xtrot`).** The legacy code
duplicated the whole path. Here a move writes its proposal into small scratch buffers that
cover only the segment it is changing (at most $2^L+1$ beads), and commits on acceptance.
The proposed coordinates of the moving particle are passed explicitly to the ΔV kernel,
which reads every other particle from `Path`.

### 4.4 Boundary conditions: `pigs/boundary.py`

Boundary conditions apply only to the translational DOF; orientations are unaffected. A
boundary is a property of `Translation` and defines two `@njit` kernels:

- `min_image(d, a)`: the minimum image of one coordinate difference $d$ in dimension $a$;
- `wrap(x)`: maps a coordinate back into the primary cell, in place.

From `min_image` the library derives, once for every boundary, the vector kernel
`displacement(xi, xj, out)`: the vector from $x_j$ to $x_i$, as the minimum image if
periodic. Hot kernels such as free links and bridge densities call `min_image` one
component at a time, so they need no scratch vector; in Numba a small array is a heap
allocation that costs more than the arithmetic of a whole link.

For Python-side code, such as initial conditions and `PathView`, each boundary also has
`displacement(xi, xj)` and `wrapped(x)` methods. They apply the same compiled kernels to
arrays, broadcasting over leading axes, so a boundary is defined by its two kernels alone.
The kernels are built once per boundary and dimension, and shared by every simulation
that uses that boundary.

**Every geometric quantity in the library goes through `min_image`**, directly or through
`displacement`: pair potentials,
free-particle links, bridge midpoints and observables. Neither the library nor user code
ever subtracts two positions directly, so swapping boundary conditions needs no change
anywhere else.

#### Open (free) boundaries: `OpenBoundary`

- `displacement` is the plain difference $x_i-x_j$, and `wrap` does nothing. Coordinates
  are unbounded.
- **Something must confine the particles**: an external potential, or a trial
  wavefunction that decays at large distances. Without one the problem has no normalisable
  ground state. For a translation-invariant system with $\Psi_T$ = const, the centre of
  mass diffuses without limit. The energy is still correct, because the centre of mass
  decouples, but density-like observables are meaningless. The `Simulation` constructor
  cannot detect this, so the README warns about it.

#### Periodic boundaries: `PeriodicBox(lengths)`

The box is orthorhombic, with one length per dimension. A length of `inf` makes that
dimension open, so slab ($d=3$, periodic in 2) and wire geometries are supported. This
removes the legacy "all dimensions periodic or none" restriction (N3).

| Component | Treatment |
|---|---|
| Stored coordinates | Always wrapped into $[0, L_a)$ in each periodic dimension. Every move calls `project` (which is `wrap` for translations) on the beads it proposes. |
| Free-particle links | Use the minimum-image link vector. This is the correct free propagator only while typical link lengths are much less than $L/2$. **Validation:** the constructor warns if the RMS bridge width at the coarsest bisection level, $\sqrt{2d\,\lambda\,2^{L}\tau}$, exceeds $L_\text{min}/4$. |
| Bisection midpoints | The neighbours' minimum-image midpoint $x_a - \tfrac12\,\mathrm{disp}(x_a, x_b)$; the drawn bead is then wrapped, and its proposal density sums over periodic images (§6.1) |
| Rigid translations | Shift every bead, then wrap. The minimum-image link vectors are unchanged, so the kinetic action stays invariant. |
| Pair potentials | Receive the minimum-image `dr`. Each pair term declares how it treats periodic images. With `images="minimum"` (the default) it is a short-range interaction truncated at $L/2$: it declares a `cutoff`, and the constructor raises if `cutoff > L_min / 2`. With `images="included"` the pair function is itself periodic in `dr` and already contains every image, for example an Ewald-summed table, so no cutoff applies. Long-range interactions are split into the two kinds and composed with `+` (§6.5). |
| One-body potentials and trial factors | Receive the wrapped absolute position, so they must be periodic in $L$ to avoid an artificial discontinuity at the cell edge. Pair-type trial factors (future Jastrow terms) will receive `dr`, like pair potentials. |
| Observables | `PathView` gives wrapped coordinates. `view.displacement(xi, xj)` gives minimum-image displacements, for $g(r)$ up to $L/2$. `view.unwrapped()` rebuilds continuous worldlines from the link vectors, anchored at the centre slice, for observables such as worldline extent or centre-of-mass diffusion. |

**Winding.** There are no permutations, and the path ends are open, so a worldline
crossing the cell boundary has no topological meaning. Each link is evaluated through its
minimum image, and no winding-number bookkeeping is needed. This will change only if
permutation sampling is ever added.

---

## 5. Kernel factories: how user code is compiled in

This is the central mechanism for extensibility.

### 5.1 Pattern

Each component holds `@njit` functions and exposes a factory, which runs once in Python
and returns new `@njit` functions that close over them:

```python
def make_particle_energy(one_body, pair, displacement):
    @njit(nogil=True)
    def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out, work):
        e = one_body(xp, up, p, species[p], params)
        for j in range(x_s.shape[0]):
            if j == p:
                continue
            displacement(xp, x_s[j], work)  # minimum-image vector, into caller's scratch
            pair_out[j] = pair(work, up, u_s[j], p, j, species[p], species[j], params)
            e += pair_out[j]
        return e

    return particle_energy
```

Numba treats the closed-over dispatchers as compile-time constants and inlines them. This
is the Numba equivalent of the legacy code's compile-time `problem_definition` module (one
of the legacy strengths, §6.6), except that it happens at runtime and no rebuild is needed.

**Parameters are a runtime argument, not closure constants.** Changing a coupling constant
then needs no recompile. `params` may be any Numba-compatible value: a float64 array, a
tuple of arrays, or a structured record. Precomputed tables, such as the legacy `smat`
lattice sums, fit here.

Two alternatives were rejected:

- **First-class function arguments.** These could be cached to disk, but each pair term
  becomes an indirect call that can't be inlined.
- **jitclasses or structref for polymorphism.** These are experimental, and they cannot
  be cached either.

### 5.2 Assembly order (`Simulation.__init__`)

1. **DOF kernels.** Each DOF (§6.1) builds its kernels: proposal, bridge, link, rigid, and
   projection back onto its manifold.
2. **Energy kernels.** Built from the potential and the boundary (§5.3).
3. **Action kernels.** Built from the energy cache and the time grid (§6.2).
4. **Move kernels.** Each move factory combines a DOF, the action and the trial
   wavefunction.
5. **Schedule kernel.** Combines all moves into one compiled
   `run_steps(state, scratch, rng, scales, n_steps, counts)`, which makes `n_steps` move
   attempts; `Simulation.sweep()` runs `steps_per_sweep` of them. Moves are selected by
   cumulative weight, and dispatch is a generated `if/elif` chain over the compiled moves.

### 5.3 Energy cache and ΔV (`pigs/potentials/kernels.py`)

ΔV for moving particle $p$ at slice $s$ is computed as `particle_energy(new) − e_particle[s, p]`.
The old energy comes from the cache, so it takes $N-1$ pair evaluations, not the legacy
$2(N-1)$ (P1).

On acceptance, the cache entries of all other particles $j$ must also be updated, and
that needs the old pair values $v(p,j)$. The cache is therefore a swappable strategy:

| Strategy | Memory | Pair evaluations per proposal |
|---|---|---|
| `"none"` (legacy) | $M$ | $2(N-1)$ |
| `"particle"` (default) | $MN$ | $N-1$, plus $N-1$ more on acceptance |
| `"pair"` | $MN^2$ | $N-1$; usable for small $N$ (allocation is refused above a memory limit) |

The cache is an `EnergyCache` of three arrays passed to the kernels as one argument:
`v_slice` and `e_particle`, which are the `Path`'s own arrays, and the pair matrix (empty
unless the strategy is `"pair"`). The kernels move **one particle at one slice**; a move that
changes many slices (bisection, rigid) calls them once per slice:

- `delta(x_s, u_s, s, p, xp, up, species, params, cache, pair_out, work)` returns ΔV and
  leaves the new pair terms in `pair_out`; it changes nothing.
- `commit(…, cache, dv, pair_out, work)` accepts that proposal: it updates the cache of
  slice $s$ and *then* writes the new coordinates into the path, so the cache update can
  still read the old ones.
- `recompute(x, u, species, params, cache)` rebuilds every cache entry from scratch and
  returns the largest absolute change.

`pair_out` (length $N$) and `work` (length $d$, for the displacement) are scratch arrays
owned by the caller, so no kernel allocates (Phase 6 intro of the plan).

- A full recomputation, `recompute_energies()`, runs every `check_interval` sweeps. It
  checks drift with an absolute plus relative tolerance (B8) and records the drift in the
  statistics instead of only logging it.
- A user who needs many-body terms or neighbour lists replaces the
  `particle_energy`/`slice_energy` pair of kernels entirely (§7.1, the `CustomPotential`
  escape hatch).

---

## 6. Physics components

### 6.1 Degrees of freedom: `pigs/dof/`

Each DOF supplies the same set of `@njit` kernels. Every move is written once against this
interface, which removes the legacy ×2 duplication between rotations and translations (A2).

| Kernel | Translation (`Translation`) | Linear rotor (`LinearRotor`) |
|---|---|---|
| `sample_near(old, σ, rng, out)` | Gaussian displacement, then `wrap` | Gaussian step in the tangent plane: rotate by a Rayleigh angle θ (the length of a 2D $\mathcal N(0,σ^2)$ vector, truncated at π) about a random perpendicular axis |
| `log_near_density(x, c, σ)` | $-\lvert x-c\rvert^2/2σ^2$, summed over periodic images where they matter | $-\theta^2/2σ^2+\ln(\theta/\sin\theta)$, θ from `atan2` (never NaN, B5) |
| `sample_bridge(a, b, σ, rng, out)` | Gaussian centred on the minimum-image midpoint, then `wrap` | The same step, centred on $(a+b)/\lvert a+b\rvert$ |
| `log_bridge_density(x, a, b, σ)` | `log_near_density` about the midpoint | `log_near_density` about the midpoint |
| `bridge_sigma(p, k)` | $\sqrt{\lambda_p 2^k\tau}$ | $\sqrt{B_p 2^k\tau}$ |
| `link_sigma(p, k)` | $\sqrt{2\lambda_p 2^k\tau}$ | $\sqrt{2B_p 2^k\tau}$ |
| `log_link(a, b, p, k)` | $-\lvert\Delta\rvert^2/(4\lambda_p2^k\tau)$ | Table lookup of $\ln\rho_\text{rot}(a\cdot b;\,2^k\tau)$ for $B_p$ |
| `sample_rigid(σ, rng, T)` / `apply_rigid(T, x, out)` | Gaussian shift $\mathcal N(0,σ^2)$ per component, then `wrap` | Rotation matrix (built correctly, B10) about a uniform axis by a truncated half-normal angle |
| `project(x)` | `wrap` | Renormalise to unit length |

**Proposal shapes are near-exact free propagators.** A Gaussian bridge of width
`bridge_sigma` is the exact free-particle bridge, and a Gaussian of width `link_sigma`
around a neighbour is the exact free link. For rotors the tangent-plane Gaussian is the
small-τ form of the free propagator, apart from its Jacobian factor
$\sqrt{\theta/\sin\theta}$. The free part of the acceptance is 0.98 or more for
$B t\le0.1$ for bridges and for $Bt = 0.125$ for path ends. The legacy code drew a
half-normal angle, density $\propto e^{-\theta^2/2σ^2}/\sin\theta$, which reached only
about 0.57 at scale 1 and 0.74 tuned. Legacy-shaped proposals exist only in the
validation code (IMPLEMENTATION_PLAN §0.5).

Every kernel that produces a coordinate leaves it on the manifold, so moves never call
`project`; `project` exists for the periodic renormalisation of §5.3. Kernels are built
for every level $k$ with $2^k\le M-1$ (`TimeGrid.max_level`).

**Periodic bridge density.** A wrapped Gaussian proposal has a density that is a sum over
periodic images. The minimum image alone is wrong by up to a factor 2 near
$\lvert\Delta\rvert=L/2$, which would break detailed balance for wide bridges, so
`log_bridge_density` adds the images whose weight relative to the minimum image exceeds
$e^{-40}$. For $\lvert\Delta\rvert$ well inside $L/2$ there are none, and the cost is one
comparison.

**Zero kinetic constant.** $\lambda_p=0$ or $B_p=0$ is an infinitely heavy particle. Its
free link is a delta function, so its worldline must be constant in imaginary time. It is
represented by `bridge_sigma = 0` and `log_link = 0`; proposals of zero width return their
centre, and `log_bridge_density` is 0 at σ = 0. Near and bridge moves therefore leave the
particle in place, and only rigid moves (which keep a constant worldline constant) move
it. Such particles may be mixed with ordinary ones.

Notes on the rotor:

- **Rotor propagator** (`pigs/dof/rotor_propagator.py`). It keeps the legacy tabulation of
  $\ln\rho$ against $\cos\gamma$ with linear interpolation, which is the right choice
  (legacy §6.3). It fixes two things: the series is truncated at
  $l_\max\approx\sqrt{L_\text{cut}/(B\tau)}$ (N1, P2), and where the series is not
  trustworthy (its rounding error exceeds $10^{-10}$ of its value, which happens in the
  tails for $B\tau\lesssim0.2$) the value comes from an exact integral representation
  instead: the Mehler–Dirichlet integral for $P_l$, with the sum over $l$
  Poisson-resummed into a sum over images. Its dominant terms are positive, so it does not
  cancel; it is evaluated in the log domain, so it stays finite where $\rho$ underflows.
  (An asymptotic small-τ form was planned, but it is only accurate to $O(B\tau)$ and
  diverges at the antipode.)
- **One table per (distinct $B$, level).** The table is built per simulation and is
  read-only afterwards, so it creates no shared global state.
- **Antipodal midpoint.** When $a=-b$ the midpoint is undefined. The code handles this
  deterministically, without random numbers, so the reverse transition density can be
  computed exactly (B12).

**Contracts every DOF must satisfy.** The generic moves rely on these properties for
detailed balance. If any of them fails, the shared acceptance formulas silently sample the
wrong distribution, so each one has a test (see IMPLEMENTATION_PLAN.md).

1. **`sample_near` is symmetric, and `log_near_density` is its log density.** The density
   of proposing `new` from `old` must equal the density of proposing `old` from `new`, so
   single-bead moves need no transition correction. Both built-in kernels satisfy this,
   because their densities depend only on the distance (translation) or angle (rotor)
   between the two points. Path-end moves draw around a *neighbour* instead (§6.4) and use
   `log_near_density` for the transition correction; it must be exact up to a constant
   that depends on σ only.
2. **`log_bridge_density` is exactly the log density of `sample_bridge`**, including any
   Jacobian, such as the rotor's $\theta/\sin\theta$. Normalisation constants may be dropped
   only if they do not depend on the neighbours `a` and `b`. For the built-in kernels
   they depend only on σ, which is the same for the forward and reverse move.
3. **Rigid transforms are symmetric and leave every link unchanged.** `apply_rigid` must
   leave `log_link` unchanged for every link: shifts preserve link vectors, and rotations
   preserve dot products. A transform and its inverse must also be equally likely under
   `sample_rigid`: a shift of $+s$ against $-s$, and a rotation $(\hat n,\theta)$ against
   $(-\hat n,\theta)$.

Moves are compiled per DOF. A move factory closes over one DOF's kernels, so each
(move, DOF) pair compiles to its own kernel with the geometry inlined, and the code
never branches on the DOF type at runtime.

**Possible optimisation.** For translations with `scale = 1` the bridge is exact, so the
free-link and transition terms cancel exactly but are still computed. If profiling shows
this matters, an `exact_bridge` flag on the DOF would let those terms be dropped.

A future nonlinear rotor (quaternion state, `u` with trailing dimension 4) or any other DOF
implements this same table of kernels, and every move works with it unchanged.

### 6.2 Actions: `pigs/action/`

An action answers one question: what is the change in potential action for the slices a
move changed, at bisection level $k$ or at full resolution? Both kernels return the log
weight ratio $\ln(W_\text{new}/W_\text{old})=-(S_\text{new}-S_\text{old})$. `v_old` is the
path's `v_slice`; `v_new` is the move's scratch array, of the same length, holding the
proposed slice energies on the changed range `s0..s1`. Entries outside the range are never
read, so the move need not keep them in sync.

| Kernel | Meaning |
|---|---|
| `log_ratio_coarse(v_old, v_new, s0, s1, k)` | Primitive trapezoid at spacing $2^k$ over `s0, s0 + 2^k, …, s1`, with weight ½ at the path ends. Used at every intermediate bisection level, whatever the final action. |
| `log_ratio_full(v_old, v_new, s0, s1) -> (dlogw, ok)` | The final action. `ok = False` when the extrapolated weight is negative. |
| `validate(grid)` | Checks the grid constraints |

- **`PrimitiveAction`** is the 2nd-order trapezoid, kept as a first-class option. It is
  simpler, never produces negative weights, and its known $\tau^2$ error makes it the
  reference for testing the moves and the extrapolated action.
- **`ExtrapolatedAction`** is the 6th-order Zillich–Mayrhofer–Chin action over blocks of 4
  links (legacy §4.2). Only the blocks that overlap the changed range are evaluated. Each
  block weight is evaluated in factored form,
  $\ln w=-\tau a+\ln\big(\tfrac{64}{45}-\tfrac49e^{\tau(a-b)}+\tfrac1{45}e^{\tau(a-c)}\big)$,
  with the largest exponential factored out of the bracket. The bracket depends only on
  energy differences within the block, so nothing overflows at large slice energies,
  where the legacy direct form gave NaN; its sign alone decides `ok`.

The two actions have different requirements on the number of slices $M$:

| Action | Requirement | Reason | Valid $M$ |
|---|---|---|---|
| `PrimitiveAction` | $M$ odd, i.e. $(M-1)\equiv0\pmod2$ | A centre slice must exist | 3, 5, 7, 9, … |
| `ExtrapolatedAction` | $(M-1)\equiv0\pmod8$ | Blocks of 4 links tile the path, and the centre must be a block boundary | 9, 17, 25, … |

For the extrapolated action, the centre must be a block boundary because diagonal
estimators are only physical there: interior beads of an extrapolated block are
integration variables of a linear combination of propagators.

`Bisection(levels=L)` adds $M-1\ge2^L$ for either action. `TimeGrid` validation reports
every violated requirement together, and suggests the nearest valid $M$.
- **Negative weights** are handled by an explicit `ExtrapolatedAction(negative_policy=…)`
  (the primitive action has none to handle). The default, `"reject"`, matches the legacy behaviour. It samples $\max(w,0)$, an approximation that
  is negligible at moderate τ, where well-formed proposals are almost never negative.
  The library sets no threshold for "negligible", because that depends on the observable
  and its error bar. Instead the fraction of negative weights is always recorded in
  `MoveStats` (N2), and the README tells users to watch it as the sign of having left
  the regime where the approximation holds. `"raise"` raises `RuntimeError` at the
  first negative proposal. If the *current* configuration's weight is negative, a
  `RuntimeError` names the block, whatever the policy, rather than stopping the process
  (B7).

The action is a runtime object, replacing the compile-time flag `SECOND_ORDER` (A4).

### 6.3 Trial wavefunction: `pigs/trial/`

The trial wavefunction appears only at slices $0$ and $M-1$. It is a Jastrow form with
one- and two-body terms, mirroring the potential (§6.5):

$$\ln\Psi_T=\sum_i f(x_i,u_i)+\sum_{i<j}w(\mathbf{dr}_{ij},u_i,u_j)$$

The pair term may couple translations and rotations (for example $e^{-a\,u(\mathbf{dr},
\hat n_i,\hat n_j)}$ for dipoles), so the DOFs are not assumed separable. Each term gives
its value and, in a second function, its analytic derivatives:

```python
@njit
def f(x, u, p, species_p, params): ...  # same signatures as potential terms
@njit
def f_derivs(
    x, u, p, species_p, params, grad_x, grad_u
): ...  # add ∇f and the tangential ∇_S f; return (∇²f, ∇_S² f)
@njit
def w(dr, ui, uj, i, j, species_i, species_j, params): ...  # symmetric under i <-> j
@njit
def w_derivs(
    dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
): ...  # add ∇_dr w and the tangential gradients; return (∇_dr² w, ∇_S,i² w, ∇_S,j² w)


trial = pigs.TrialWavefunction(f, f_derivs, w, w_derivs, params=params, cutoff=rc)
trial = pigs.GaussianTrial(0.5) * pigs.FieldAlignedRotorTrial(1.0) * trial  # composition
```

- **Why derivatives.** With pair terms the local kinetic energy has cross terms:
  $E_\text{kin}=\sum_i[-\lambda_i(\nabla_i^2F+|\nabla_iF|^2)-B_i(\nabla_{S,i}^2F+|\nabla_{S,i}F|^2)]$
  with $F=\ln\Psi_T$, and $|\nabla_iF|^2$ couples every term acting on particle $i$. Each
  term therefore supplies its gradient and Laplacian, and the library assembles the sum.
  The rotor part uses the sphere: tangential gradients and the Laplace–Beltrami operator,
  with $L^2=-\nabla_S^2$. LEGACY_REVIEW B15 is the flat-space version of the same terms.
- **Derivative functions add** into gradient buffers that the caller has zeroed, so the
  terms of a product chain without temporaries; a single term may also assign.
- **Composition** works as in `Potential.__add__`: `A * B` concatenates the terms, and
  `params` becomes the flat tuple of each term's params. A pair term has a `cutoff`
  (exactly zero beyond it), and `validate(system)` requires `cutoff <= L_min/2` under
  periodic boundaries. It also runs each term's validator.
- **Kernels.** `pigs.trial.kernels.make_trial_kernels(trial, boundary)` builds them, as
  `make_energy_kernels` does:
  - `log_ratio(x_end, u_end, p, xp, up, species, params, work)` gives
    $\ln\Psi(\text{new})-\ln\Psi(\text{old})$ when particle $p$ moves. It costs $2(N-1)$
    pair calls and never allocates. It keeps the legacy one-particle contract (legacy
    §6.8), with the proposed coordinates passed explicitly.
  - `kinetic_local(x_end, u_end, lam, B, species, params)` runs once per measurement, and
    allocates its $O(N)$ gradient buffers. Particles with $\lambda_i=0$ (or $B_i=0$) are
    skipped for that DOF, not multiplied by zero.
  - `x_end` is `(N, d)` and `u_end` is `(N, 3)`, each with a trailing dimension of 0 for an
    absent DOF. `lam` and `B` come from `System.lam_array()` and `System.B_array()`.
- **The mixed estimator.** The library adds $V(R_\text{end})$, from the energy cache, to
  `kinetic_local` to form the local energy $E_L$. Problems no longer re-implement the
  mixed estimator (A5).
- **Built-ins** (one-body terms): `ConstantTrial` ($\Psi_T=1$, no terms),
  `GaussianTrial(alpha)` ($e^{-\alpha r^2}$, any $d$), `ExponentialTrial(alpha)`
  ($e^{-\alpha r}$) and `FieldAlignedRotorTrial(a, axis)` ($e^{a\,\hat n\cdot u}$).
  - `GaussianTrial` and `ExponentialTrial` are origin-centred functions of the wrapped
    position, so they reject a box that is periodic in any dimension (§4.4).
  - `ExponentialTrial` has an infinite local energy at $r=0$. It is rejected in $d=1$,
    because the kink at the origin puts a δ-function in $\nabla^2\Psi$ that no pointwise
    $E_L$ can carry, so the mixed energy would be biased. For the oscillator
    $-\tfrac12\partial_x^2+\tfrac12x^2$ with $e^{-|x|}$, at large β the pointwise estimate
    gives −0.26 instead of $E_0=0.5$.
- **`CustomTrial(log_ratio, kinetic_local, params)`** is the escape hatch for trials that
  are not one- plus two-body. The user supplies both kernels, with the signatures above.
- **`pigs.testing.check_trial`** compares `kinetic_local` with a finite-difference
  Laplacian built only from `log_ratio`. It uses second differences along the coordinate
  axes and, for rotors, along two orthogonal geodesics, which gives the Laplace–Beltrami
  operator. It also checks that `log_ratio` is 0 for a null move and antisymmetric, and
  that pair terms are symmetric. It catches the flat-space rotor derivatives of B15.

### 6.4 Moves: `pigs/moves/`

Every move is generic over the DOF, so the same class is used for translations and
rotations.

| Move | Parameters | Notes |
|---|---|---|
| `Bisection(dof, levels, scale)` | $L$ and the width multiplier | Ceperley multilevel bisection with early rejection. Stage 0 moves an endpoint when the segment touches $s=0$ or $s=M-1$: it is drawn with `sample_near` around the bead at the other end of the segment, of width `scale · link_sigma(p, L)`, so the coarse free link cancels exactly for translations and nearly for rotors. |
| `SingleBead(dof, scale)` | | Local update. Mainly for testing. |
| `RigidMove(dof, scale)` | Width as an absolute value, not tied to $\tau$ (N4) | Moves a whole worldline. Only the potential and the $\Psi_T$ ratio enter. |

- `MoveSchedule([(move, weight), …], steps_per_sweep=None)` chooses moves by weight.
- By default, `steps_per_sweep` is set so that every (particle, DOF, bead) is proposed
  about once per sweep.
- All counters are `int64` (B4). For each move they cover attempts and acceptances in
  total, per bisection stage, and for negative weights. Per-slice and per-particle
  histograms are optional.
- **Step-size tuning** only happens during `equilibrate(tune=True)`. Each move's `scale`
  is adjusted towards a target acceptance and then frozen, because tuning during
  production would break detailed balance. Bisection is not tuned: its natural widths
  (scale 1, the exact free bridge) are the efficient choice and wider bridges collapse
  the acceptance, so its move size is set by `levels`; tuning only warns if its
  acceptance is very low.

### 6.5 Potentials: `pigs/potentials/`

```python
@njit
def one_body(x, u, p, species_p, params): ...
@njit
def pair(dr, ui, uj, i, j, species_i, species_j, params): ...  # must be symmetric under i↔j


pot = pigs.Potential(one_body=one_body, pair=pair, params=params)
pot = pigs.ExternalField(...) + pigs.DipoleDipole(...)  # composition
```

- Either term may be omitted.
- `Potential.__add__` composes potentials by generating a summed kernel. Parameters
  compose as a flat tuple: term $k$ of `A + B + C` receives `params[k]`. Each term keeps
  its own `cutoff` and `images`, and a finite cutoff is applied inside the summed kernel
  (the term contributes exactly 0 beyond it).
- The combined pair kernel exists in two forms: `pair(..., params)` takes the full `params`;
  `pair_split(..., pair_params(params))` takes the pair terms' own parameters, selected
  once by `pair_params` (a nested 2-tuple for a sum). The energy kernels loop over pairs
  with the second form: selecting `params[k]` of a tuple of arrays inside a per-pair kernel
  costs atomic reference counting (incref/decref of every array) on every pair, which was
  70 % of a 64-particle open-boundary move (step 7.6).
- **Inlining.** A compiled call that is not inlined pays an atomic incref/decref per array
  argument that LLVM cannot remove. The kernels a move calls per bead (`particle_energy`,
  `delta`, `commit`, the translation DOF's `sample_bridge`, `log_bridge_density` and
  `log_link`) are therefore `inline="always"`; all other kernels are plain `@njit` (step 7.6,
  where the measurements are recorded).
- `Potential.validate(system)` runs once at setup: under periodic boundaries a
  minimum-image pair term needs `cutoff <= L_min/2`, and each built-in checks the DOFs it
  needs. `images="included"` is accepted under any boundary (with open boundaries there are
  no images to include).
- Built-in potentials:
  - `HarmonicTrap`;
  - `QuarticTrap`;
  - `ExternalField` ($-u\,\hat z\cdot\hat n$);
  - `DipoleDipole` (with an option for a fixed polarisation);
  - `CouplingTensor`: $V=\sum_{i<j}\hat n_i^T S_{ij}\hat n_j+\sum_i\hat n_i^T S_{ii}\hat n_i$,
    which covers the legacy `triangular_lattice` model. For a periodic lattice the
    physical self-image energy is $\tfrac12\sum'_R\hat n_i^T T(R)\hat n_i$, so the
    $\tfrac12$ belongs in $S_{ii}$; `dipolar_coupling_tensor` includes it, and the legacy
    `smat` does not (LEGACY_REVIEW B16).
- `CustomPotential(particle_energy, slice_energy)` is the escape hatch for many-body terms
  and neighbour lists (A6).
- **Long-range interactions** (N3, N6). A long-range pair interaction is still pairwise:
  summed over all periodic images, it is a function $\phi(\mathbf{dr},\hat n_i,\hat n_j)$
  that is periodic in `dr`. So it fits the pair interface and the per-particle energy
  cache unchanged, declared with `images="included"`. Nothing in the kernel design is
  specific to dipoles.
  - **Lattice sums** (`pigs/potentials/lattice_sums.py`, step 3.4) compute such image
    sums. The long-range asymptotic part of an interaction (dipole–dipole first; charge
    and quadrupole terms can be added the same way) is summed by Ewald's method.
    Short-range parts are summed directly, with a bound on the *whole* neglected tail,
    not on single terms (the legacy mistake, N6).
  - **Pinned sites:** the sums are precomputed into a `CouplingTensor` (v0.1).
  - **Moving particles in a periodic box: not supported in v0.1.** The same core will
    tabulate the image-summed pair function over the cell, used as an `images="included"`
    pair term (roadmap item R1; the interface and validation already allow it).
  - **Composite potentials**, such as a steep repulsion over a dipole, or a fit to
    electronic-structure data with a dipolar asymptote: subtract the asymptotic
    long-range term from the fit, use the short-range remainder as a minimum-image pair
    with a `cutoff`, and add the long-range term with images included. Under open
    boundaries or in a trap, any pair function can be used directly.
- **Pair symmetry** is checked on random configurations by `pigs.testing.check_potential`
  (§10), not on every call.

### 6.6 Observables and estimators: `pigs/observables/`

Observables run **once per sweep**. Python overhead is negligible at that rate, so they may
be ordinary NumPy code; they can be `@njit` if they are expensive.

```python
class Observable(Protocol):
    name: str
    shape: tuple[int, ...]

    def measure(self, view: PathView) -> np.ndarray: ...
```

- `PathView` gives read-only views of `x`, `u`, `v_slice` and the `System`, plus helpers:
  `center()`, `ends()`, and `slices(window)` for averaging over central slices (P4).
- Built-in observables:
  - `MixedEnergy`, which returns $(V_c, T, E_\text{mix})$ per particle using the trial
    wavefunction's `kinetic_local`;
  - `CenterPotential`;
  - `PairCorrelation`;
  - `RadialDensity`;
  - `Polarization`;
  - `OrientationHistogram`.
- Built-in observables normalise their own results (B13).

### 6.7 Accumulation and results: `pigs/accumulators.py`

`BlockAccumulator` keeps running block means for each observable.
`Simulation.run(...)` yields one `BlockResult` per block:

```python
@dataclass(frozen=True)
class BlockResult:
    index: int
    n_sweeps: int
    means: dict[str, np.ndarray]  # observable name → block mean
    move_stats: dict[str, dict]  # per move: attempts, accepts, per-stage, negative weights
    energy_drift: float
    wall_time: float
```

The user decides where these go. Example:

```python
for block in sim.run(n_blocks=1000, sweeps_per_block=100):
    writer.append(block.means)  # h5py, npz, parquet, …: user code
```

Error analysis is pure NumPy, in `pigs/analysis/` (A9):

- binning (blocking) analysis;
- integrated autocorrelation time;
- jackknife;
- combining independent replicas.

---

## 7. `Simulation` API (`pigs/simulation.py`)

```python
rng = pigs.default_rng(seed=1234, replica=k)  # §8

sim = pigs.Simulation(
    system,
    potential=pot,
    trial=trial,
    grid=pigs.TimeGrid(beta=4.0, n_slices=257),
    action=pigs.ExtrapolatedAction(),
    moves=pigs.MoveSchedule(
        [
            (pigs.Bisection("translation", levels=3), 1.0),
            (pigs.Bisection("rotation", levels=3), 1.0),
            (pigs.RigidMove("translation", scale=0.1), 0.05),
        ]
    ),
    observables=[pigs.MixedEnergy(), pigs.Polarization()],
    rng=rng,
    initial=initial_config,  # (N,d)/(N,3) replicated to all slices, a full path, or a callable(system, rng)
)
sim.equilibrate(n_sweeps=2000, tune=True)
for block in sim.run(n_blocks=500, sweeps_per_block=50):
    ...
state = sim.get_state()  # plain dict of arrays and scalars, including RNG state
sim.set_state(state)  # exact restart (A7)
```

- `get_state()` returns a flat dict of plain data: NumPy arrays, numbers and strings,
  with the RNG's `bit_generator.state` as a JSON string (layout in `pigs/state.py`). So
  `np.savez(file, **state)` stores it without pickle, and any other serialiser works too.
  Restarting from a saved state continues the same Markov chain exactly, bit for bit,
  provided the code versions are the same; `set_state` refuses a state from a differently
  configured simulation and lists what differs.
- `sweep()` and `step(n)` are exposed for custom drivers.
- Unless `moves` is given, `Simulation` builds a default schedule from the DOFs present.
  It is a starting point: its bisection uses 3 levels whatever τ is, which is accepted
  rarely at coarse τ (~15% at τ = 0.125 in 3D), and tuning does not change bisection.
  Choosing the moves for a production run is up to the user.

---

## 8. Random numbers (`pigs/rng.py`)

- **The library does not implement a generator.** Any `numpy.random.Generator` is
  accepted, built on any NumPy `BitGenerator` (PCG64, PCG64DXSM, Philox, SFC64, MT19937,
  or a third-party one). Numba supports `Generator` objects in nopython mode, so compiled
  kernels draw from the user's bit generator directly.
- **Default: PCG64DXSM.** NumPy recommends it for large numbers of parallel streams. It is
  fast and statistically strong, and its state is small and easy to checkpoint. MT19937 is
  available but not the default: its state is large, it is slow, and it fails some
  statistical tests (TestU01).
- **Seeding for replicas:**
  `default_rng(seed, replica=k)` uses `SeedSequence(seed, spawn_key=(k,))`, so streams for
  different replicas are independent by construction (fixes B1 and B2).
  `spawn_rngs(seed, n)` returns $n$ independent generators.
- **Half-open intervals.** Every acceptance test uses `rng.random()`, which is in
  $[0, 1)$, and compares in log space: `log(u) < log_A` (fixes B6, and avoids `exp`
  overflow).
- **No allocation per draw.** Inside Numba, `rng.integers` makes a heap allocation on
  every call, so compiled kernels draw indices from `rng.random()` instead
  (`pigs.moves.base.random_index`).
- **Reproducibility.** Inside Numba the distributions (normal, integers) are Numba's own
  implementations driven by the user's bit stream. A given seed is reproducible for a
  given Numba version, but draws can differ from pure-NumPy calls with the same seed.

---

## 9. Concurrency and thread-safety

The library is single-threaded *per simulation* and safe for many simulations per process
or many processes.

- **No mutable module-level state.** Rotor tables, caches and statistics all belong to the
  `Simulation`. Nothing is memoised globally unless it is immutable and built under a lock.
  The one deliberate exception is a lock-guarded weak registry of which live simulation
  owns which bit generator, used only to warn when two simulations share one.
- **A `Simulation` owns its `Generator`.** Sharing one `Generator` between simulations in
  different threads is a bug, and the constructor documents this. NumPy's own lock is
  bypassed inside Numba, so it gives no protection there.
- **Compiled kernels use `nogil=True`.** Simulations in separate threads really do run in
  parallel. Numba's compiler lock makes concurrent first-time compilation safe.
- **Processes.** Each process compiles its specialised kernels once. With the `spawn`
  start method, nothing depends on fork-inherited state.

---

## 10. Testing strategy (`tests/`)

| Level | What is tested | Examples |
|---|---|---|
| Unit | Pure functions and kernels | Minimum image; rotor table (normalisation, composition $\rho(2\tau)=\rho*\rho$, positivity, lmax); action weights; bridge densities integrate to 1 |
| Detailed balance | Each move on tiny systems | Exact enumeration and histogram tests: sampled bead distributions for a free particle or free rotor match the analytic bridge; Kolmogorov–Smirnov tests |
| Physics regression | Whole simulations against exact answers | Harmonic oscillator $E_0$; single dipole in a field (exact diagonalisation in the $Y_{lm}$ basis); two coupled oscillators; free rotors ($E=0$); τ² and τ⁶ convergence of the two actions |
| Legacy cross-check | Agreement with the Fortran code | For the 7 legacy problems that compile, compare to stored reference numbers within error bars |
| Contracts | User-facing checks | `pigs.testing.check_potential` (pair symmetry, finite values), `check_trial` (finite-difference test of `kinetic_local` against `log_ratio`) |
| Concurrency | Independence and reproducibility | Two threads with the same seed give identical chains; different replicas give different chains; state round-trip gives an identical continuation |

Expensive physics tests are marked `@pytest.mark.slow`.

---

## 11. Package layout

```
pyproject.toml
src/pigs/
  __init__.py              public API re-exports
  system.py                System, species, DOF configuration
  path.py                  TimeGrid, Path (arrays), PathView (read-only)
  boundary.py              OpenBoundary, PeriodicBox
  rng.py                   default_rng, spawn_rngs, as_generator
  simulation.py            Simulation, BlockResult
  _assembly.py             kernel assembly and pre-compilation checks for Simulation
  accumulators.py          BlockAccumulator
  state.py                 get/set state helpers, version tagging
  dof/
    base.py                DOF interface and DOFKernels bundle
    translation.py         Translation
    linear_rotor.py        LinearRotor
    rotor_propagator.py    free-rotor table: build and lookup
  action/
    base.py                Action interface
    primitive.py           PrimitiveAction
    extrapolated.py        ExtrapolatedAction
  potentials/
    base.py                Potential, composition, CustomPotential
    library.py             built-in potentials
    kernels.py             energy-cache strategies and ΔV kernel factories
    lattice_sums.py        Ewald lattice sums (dipolar coupling tensors)
  trial/
    base.py                TrialWavefunction (Jastrow terms, composition), ConstantTrial, CustomTrial
    kernels.py             log_ratio and kinetic_local kernel factory
    library.py             built-in trial wavefunctions
  moves/
    base.py                Move interface, MoveStats
    bisection.py           Bisection
    single_bead.py         SingleBead
    rigid.py               RigidMove
    schedule.py            MoveSchedule and the compiled sweep dispatcher
  observables/
    base.py                Observable protocol
    energy.py              MixedEnergy, CenterPotential
    structure.py           PairCorrelation, RadialDensity
    orientation.py         Polarization, OrientationHistogram
  analysis/
    statistics.py          binning, autocorrelation, jackknife, combining replicas
  testing.py               check_potential, check_trial (contract checkers for users)
  _kernels/
    geometry.py            rotations, sampling on the sphere, angles (atan2, safe acos)
tests/
  conftest.py
  unit/ …                  one file per module
  physics/ …               regression tests against exact results
examples/
  single_dipole.py
  harmonic_trap.py
```

---

## 12. Forward compatibility: the broken path

The broken path is not implemented now. These choices keep it cheap to add later
(legacy review §8):

1. **Moves never compute bead neighbours themselves.** They ask a `topology` kernel for
   neighbours: `left(p, s)` and `right(p, s)` return a bead index or *none*. For closed
   paths the kernel is trivial and inlines away.
2. **`Path` has a slot for duplicated centre slices.** A cut adds a $c_L/c_R$ pair with
   action weights of ½ each, and a per-particle open/closed flag. The ΔV kernel already
   takes "which slice array" as data, not a hard-coded index.
3. **Observables declare `requires_closed=True`.** When a cut is active, diagonal
   observables are disabled or flagged, rather than silently biased (B3).
4. **Open/close moves fit the `Move` interface.** They will change the topology flag,
   which `MoveSchedule` already has to carry as state.
