# Systems

A {py:class}`pigs.System` describes *what* is simulated: how many particles there are,
which degrees of freedom (DOFs) they have, and the constants that go with them. It is
immutable and validated when built.

```python
import numpy as np
import pigs

system = pigs.System(
    n_particles=4,
    translation=pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(10.0)),
    rotation=pigs.LinearRotor(B=1.0),
)
print(system.ndim, system.orientation_width)
```

A system needs at least one DOF. Equality of systems is identity.

## Translation and rotation

{py:class}`pigs.Translation` is a particle moving in `ndim` (1, 2 or 3) dimensions with
$\lambda = \hbar^2/2m$ (`lam`) and a boundary condition. {py:class}`pigs.LinearRotor` is
a linear rotor with orientation vector $\mathbf u\in\mathbb R^3$, $|\mathbf u| = 1$, and
rotational constant $B = \hbar^2/2I$. Each is optional: a particle may do both (a polar
molecule in space), only translate (an atom) or only rotate (a rotor pinned on a lattice
site). Coordinates are stored as `x` with shape `(M, N, d)` and orientations as `u` with
shape `(M, N, 3)`. An absent DOF has width 0 (`system.ndim == 0` without translation,
`system.orientation_width == 0` without rotation).

Positions and orientations have independent widths: rotors moving in a plane have 2D
positions and 3D orientations (`examples/trapped_dipoles.py`). A pair potential then
receives `dr` of length 2 and `ui`, `uj` of length 3. The built-in
{py:class}`pigs.DipoleDipole` embeds the plane in the first components of the dipoles; a
function you write yourself must do the same (see [Potentials](potentials.md)).

## Species and per-particle constants

`lam` and `B` are either a scalar for all particles or an array of length $N$, which
makes mixtures of different masses or moments of inertia:

```python
mixture = pigs.System(
    n_particles=3,
    translation=pigs.Translation(ndim=1, lam=np.array([0.5, 0.5, 0.25])),
    species=np.array([0, 0, 1]),
)
```

`species` is an optional array of $N$ non-negative integers, all zero by default. It is
stored as a read-only `int64` copy and handed to potentials and trial wavefunctions as
the `species_p` / `species_i`, `species_j` arguments, so a coupling table can be indexed
by it (`params[si, sj]`). Species labels do not change the dynamics by themselves; only
`lam` and `B` do.

## Frozen and absent degrees of freedom

An **absent** DOF is one you leave out of the system: no coordinates are stored and no
move touches it. Use this when the DOF is not part of the problem (rotors with no
translation).

A **frozen** DOF is present but has no moves: its coordinates take part in the energy
but never change from the initial configuration. The default schedule gives every
present DOF its moves, so freezing means building the schedule yourself with moves for the
other DOFs only (see [Moves](moves.md)). A rotor-only system is usually the better
description of rotors on a lattice, with the lattice geometry folded into the coupling
tensor, as `examples/triangular_lattice.py` does.

A particle with a zero kinetic constant (`lam=0` or `B=0`) is infinitely heavy. Its
worldline must be constant in imaginary time (the initial path must make it so), and only
{py:class}`pigs.RigidMove` moves it; bisection and single-bead moves leave it in place.
The `Simulation` raises if its initial worldline varies.

## Boundaries

Boundary conditions apply to translation only and are attached to
{py:class}`pigs.Translation`.

```python
open_ = pigs.Translation(ndim=3, lam=0.5)  # OpenBoundary(), the default
cube = pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(10.0))
slab = pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox([10.0, 10.0, np.inf]))
```

- {py:class}`pigs.OpenBoundary`: plain differences, no wrapping. Something must confine
  the particles, a trap or a decaying trial wavefunction. Otherwise the centre of mass
  diffuses without bound: the energy can still be right, but densities are meaningless.
- {py:class}`pigs.PeriodicBox`: an orthorhombic box. `lengths` is a scalar (a cube) or
  one length per dimension; `np.inf` makes that dimension open, which gives the slab or
  wire geometries of **partial periodicity**. Stored coordinates are wrapped into
  $[0, L_a)$ in every periodic dimension.

Everything that involves the distance between two positions uses the minimum-image
displacement: pair potentials, free-particle links, bisection midpoints and the
observable helpers (`PathView.displacement`). Your code never handles periodicity, apart
from two obligations: one-body potentials and trial terms receive wrapped absolute
positions and must themselves be periodic in the box, and pair terms see only the nearest
image.

That is why a pair term evaluated at the nearest image needs a **cutoff**: a
`Potential` with `images="minimum"` (the default) must have `cutoff` at most half the
smallest periodic box length, and `Simulation` raises otherwise (an unbounded pair term
in a periodic box is rejected). A pair function that already sums all images, declared
with `images="included"`, needs no cutoff. See [Potentials](potentials.md).

Choose the box large against the path links. When the RMS width of the coarsest
translation bridge, $\sqrt{2\,d\,\lambda_{\max}\,2^L\tau}$ with $L$ the largest number of
bisection levels, exceeds a quarter of the smallest periodic length, `Simulation` warns:
use fewer bisection levels or a larger box. Several built-in trial wavefunctions
(`GaussianTrial`, `ExponentialTrial`, `PairGaussianTrial`) reject periodic boxes because
they are not smooth across the boundary.

## Initial configurations

`Simulation(..., initial=...)` sets the starting path. Without it, every particle starts at
the origin with orientation $+z$, which fails for a potential that is singular when
particles coincide (the initial energy must be finite). `initial` can be:

- a pair `(x0, u0)` of one configuration, shapes `(N, d)` and `(N, 3)`, copied to every
  slice;
- a full path `(x, u)` with shapes `(M, N, d)` and `(M, N, 3)`;
- a callable `f(system, rng)` returning either, called once with the simulation's
  generator.

Use a zero-width array such as `np.zeros((N, 0))` for an absent DOF. Positions are wrapped
into the box and orientations are normalised. The result can be inspected without
building a simulation:

```python
grid = pigs.TimeGrid(beta=1.0, n_slices=9)


def start(system, rng):
    x0 = rng.uniform(-3.0, 13.0, (system.n_particles, 3))  # partly outside the box
    u0 = np.tile([0.0, 0.0, 2.0], (system.n_particles, 1))  # not normalised
    return x0, u0


path = pigs.Path.from_initial(grid, system, start, pigs.default_rng(seed=0))
print(path.x.shape, path.u.shape, bool(path.x.min() >= 0.0 and path.x.max() < 10.0))
print(np.linalg.norm(path.u, axis=-1).max())
```

A good start is a configuration with finite energy and no overlapping hard cores: a
lattice for a fluid, aligned dipoles for a polarised phase. A poor start costs
equilibration time; it is also worth checking that the result does not depend on it, since
a run can get stuck in the basin it starts from (see [Running](running.md)).
