# How moves are built

The library has three moves: `SingleBead`, `Bisection` and `RigidMove`. Each is written
*once*, against a small set of kernels that a degree of freedom (DOF) supplies, and is then
compiled separately for translations and for rotations. This page describes that interface,
the moves, and the way the sweep is assembled and tuned.

## The DOF kernel bundle

A DOF (`Translation` or `LinearRotor`) builds a `DOFKernels` bundle of compiled functions
when the simulation is assembled. The moves call only these.

| Kernel | Translation | Linear rotor |
|---|---|---|
| `sample_near(old, σ, rng, out)` | Gaussian displacement, then wrap into the box | Rotate by a Rayleigh angle (the length of a 2D Gaussian vector of width $\sigma$, truncated at $\pi$) about a random perpendicular axis |
| `log_near_density(x, c, σ)` | $-\lvert x-c\rvert^2/2\sigma^2$, summed over periodic images where they matter | $-\theta^2/2\sigma^2+\ln(\theta/\sin\theta)$, with $\theta$ from `atan2` |
| `sample_bridge(a, b, σ, rng, out)` | Gaussian about the minimum-image midpoint, then wrap | The same step about $(a+b)/\lvert a+b\rvert$ |
| `log_bridge_density(x, a, b, σ)` | `log_near_density` about the midpoint | `log_near_density` about the midpoint |
| `bridge_sigma(p, k)` | $\sqrt{\lambda_p 2^k\tau}$ | $\sqrt{B_p 2^k\tau}$ |
| `link_sigma(p, k)` | $\sqrt{2\lambda_p 2^k\tau}$ | $\sqrt{2B_p 2^k\tau}$ |
| `log_link(a, b, p, k)` | $-\lvert\Delta\rvert^2/(4\lambda_p 2^k\tau)$ (minimum image) | Interpolated table of $\ln\rho_\text{rot}(a\cdot b;\,2^k\tau)$ |
| `sample_rigid(σ, rng, T)`, `apply_rigid(T, x, out)` | Gaussian shift per component, then wrap | Rotation matrix about a uniform axis by a truncated half-normal angle |
| `project(x)` | wrap | renormalise to unit length |

Here $p$ is the particle and $k$ a bisection level: a link at level $k$ spans $2^k$ slices
and has time step $2^k\tau$.

The proposals are close to exact free propagators. A Gaussian of width `bridge_sigma` about
the midpoint of two neighbours is the exact free-particle bridge, and a Gaussian of width
`link_sigma` about a neighbour is the exact free link. For rotors the tangent-plane step is
the small-angle form of the free propagator, up to its Jacobian
$\theta/\sin\theta$; the free part of the acceptance is $0.98$ or more for $B\,2^k\tau\le0.1$.
So the free-propagator part of the acceptance is almost always close to 1, and the
acceptance is determined by the potential and the trial function.

The rotor's $\ln\rho$ table is tabulated once per distinct $B$ and level, for the simulation
being built (see [Compilation](compilation.md)). Where the Legendre series is not trustworthy
(its rounding error exceeds $10^{-10}$ of its value, which happens in the tails when
$B\tau\lesssim0.2$), the value comes from an exact integral representation, evaluated in the
log domain, so the table stays finite where $\rho$ underflows.

### Contracts

A move is correct for any DOF that honours three properties. Each has a test shared by
all DOFs.

1. `sample_near` is symmetric (the density of $\text{old}\to\text{new}$ equals that of
   $\text{new}\to\text{old}$), and `log_near_density` is its exact log density, up to a
   constant that depends only on $\sigma$. Both built-in kernels depend only on a distance
   or an angle. Single-bead moves use the symmetry, and path-end moves, which draw around a
   *neighbour* rather than the old bead, use the density.
2. `log_bridge_density` is exactly the log density of `sample_bridge`, including any
   Jacobian; dropped constants may depend on $\sigma$ but not on the neighbours.
3. `apply_rigid` leaves every link unchanged, and a transform and its inverse are equally
   likely under `sample_rigid`.

If a contract fails, the shared acceptance formulas sample the wrong distribution without
any other symptom. A new DOF implements the same bundle and every move works with it.

**Periodic bridges.** A wrapped Gaussian has a density that is a sum over periodic images.
The minimum image alone is wrong by up to a factor 2 near $\lvert\Delta\rvert=L/2$, so
`log_bridge_density` adds the images whose weight relative to the minimum image exceeds
$e^{-40}$. For separations well inside $L/2$ there are none, and the cost is one comparison.

**Zero kinetic constant.** $\lambda_p=0$ or $B_p=0$ is an infinitely heavy particle: its
free link is a delta function, so its worldline is constant in imaginary time. It is
represented by `bridge_sigma = 0` and `log_link = 0`. A proposal of zero width returns its
centre, so single-bead and bisection moves leave the particle in place, and only rigid moves
(which keep a constant worldline constant) move it. Heavy particles mix with ordinary ones,
which is how lattice-pinned models are written.

## The moves

### `SingleBead`

A local update of one bead of one particle: draw $p$ and the slice $s$ uniformly, propose
`sample_near(old, scale · bridge_sigma(p, 0))`, and accept with the change of the two free
links around the bead, the action ratio for that slice, and, for an end bead, the trial
function ratio. The proposal is symmetric, so no transition term appears. It is simple and
mainly useful for testing and for validating the other moves.

### `Bisection`

Multilevel bisection with early rejection (Ceperley). A segment of $2^L$ links is chosen
(particle $p$ and start slice $s_0$ uniformly), and its interior beads are resampled in
$L$ **stages**, from the coarsest to the finest:

1. *Stage 0* runs only if the segment touches an end of the path ($s_0=0$ or
   $s_1=M-1$). The end bead is drawn by `sample_near` around the bead at the other end of
   the segment, with width `scale · link_sigma(p, L)`, so for translations the coarse free
   link cancels exactly. The acceptance includes the trial function ratio at the moved end.
2. *Stage $l=1,\dots,L$* draws the midpoints of the current segments of length $2^{L-l+1}$
   with `sample_bridge`, at level $k=L-l$. Its acceptance contains the change of the free
   links, the bridge proposal densities, and the potential action on the slices spaced
   $2^k$ apart (the primitive trapezoid of the [action](actions.md), `log_ratio_coarse`).
   Only the final stage $l=L$ uses the full action.

Each stage's acceptance ratio is the ratio of the *new* to the *old* coarse weight divided by
the previous stage's ratio, so they telescope into the exact full ratio. A stage that is
rejected ends the attempt at once: the finer stages, which are the expensive ones, never
run. The path, the energy cache and every counter other than the ones already incremented
are unchanged. For translations at `scale = 1` the free kinetic and proposal terms cancel
exactly, so the stages see only the potential.

The width multiplier `scale` is 1 by default and the move is not tuned. A bridge wider than
the exact one collapses the acceptance, and a narrower one produces a chain that is not
geometrically ergodic (a bead far out in the tail is almost never moved again, which binning
does not reveal). The size of the move is set by `levels`. The acceptance falls as the
$2^L$ links of a segment span more imaginary time, so choose `levels` for your $\tau$: use
fewer levels at a large $\tau$.

The per-stage counters in `MoveStats` (`stage_attempts`, `stage_accepts`) show where
proposals are rejected. If most are lost at stage 1, the segments are too long.

### `RigidMove`

Applies one transformation (a shift for translations, a rotation for rotors) to *every* bead
of one particle. Its width `scale` is absolute (a length, or an angle in radians), not tied to
$\tau$. Because the transformation leaves every link unchanged and a transform and its
inverse are equally likely, neither the free links nor the proposal enter the acceptance;
only the action over the whole path and the trial ratios at the two ends do. It costs $O(NM)$
per attempt, moves collective degrees of freedom that local moves cross slowly, and is the
only move for a heavy particle. The default schedule gives it about a tenth of the work.

## Schedules and sweeps

`MoveSchedule([(move, weight), ...])` chooses moves by relative weight. The `Simulation`
compiles the whole schedule into one function, `run_steps(state, scratch, rng, scales,
n_steps, counts)`. Each step draws a uniform number, selects a move by the cumulative weights,
and calls its kernel; the dispatch is a generated chain of `if/elif` over the compiled
kernels. A **sweep** is `steps_per_sweep` steps, and Python is entered only once per sweep to
measure observables. With `steps_per_sweep=None`, the number of steps is chosen so that every
(particle, DOF, bead) is proposed about once per sweep. Each move reports, through
`steps_hint`, how many of its steps do that, and the schedule takes the DOF that needs the
most.

A move works on a `MoveState` (the path arrays, the species, the energy cache and the runtime
parameters) with caller-owned `MoveScratch` buffers, so no move allocates. A rejected attempt
leaves the state unchanged bit for bit: the move proposes into scratch arrays that cover only
the segment it is changing (at most $2^L+1$ beads), asks the energy kernels for $\Delta V$
(see [The energy cache](energy-cache.md)), and writes into the path and the cache only on
acceptance. There are no shadow copies of the whole path.

All counters are `int64`. For each move they cover the attempts, the acceptances, the
negative weights, and the attempts and acceptances at each bisection stage. A move's
acceptance test draws `u = rng.random()` in $[0,1)$ and compares in log space, $\ln u<\ln A$,
so no exponential can overflow.

## Tuning

`Simulation.equilibrate(n_sweeps, tune=True)` adjusts the `scale` of each tuned move towards
a target acceptance (0.5 by default), in up to 20 rounds of consecutive sweeps:
$\text{scale}\leftarrow\text{scale}\,e^{a-a_\text{target}}$, clipped to within a factor of 100
of the starting value. The scales are then frozen, because adapting a proposal width during
production would break detailed balance. `Bisection` is not tuned; `equilibrate` only warns
if its acceptance is very low, and suggests fewer levels. The default schedule is a starting
point: its bisection uses three levels whatever $\tau$ is, and is accepted rarely at a coarse
$\tau$, so choose the schedule yourself for a production run (see
[Moves](../user-guide/moves.md)).
