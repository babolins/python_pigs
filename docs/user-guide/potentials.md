# Potentials

A potential tells `pigs` the energy of a configuration. You can use the built-in
potentials, add them together, or write your own: as small Python functions that Numba
compiles (the quickest way to try an idea), or in C++ that `pigs` compiles when it is first
needed (the fast way, [below](#writing-terms-in-c)). One potential may mix all three kinds
of term.

## The energy model

The potential energy is a sum of a one-body term and a pair term:

$$
V = \sum_i V_1(\mathbf{x}_i, \mathbf{u}_i) + \sum_{i<j} V_2(\mathbf{x}_i - \mathbf{x}_j, \mathbf{u}_i, \mathbf{u}_j).
$$

Both terms may depend on the particle indices and on the particle species (an integer
label per particle, set with `System(..., species=...)`). A pair term must be symmetric
under $i \leftrightarrow j$. It receives the displacement $\mathbf{dr} = \mathbf{x}_i -
\mathbf{x}_j$, which is already the minimum-image displacement under periodic boundaries,
so your function never handles periodicity itself.

A {py:class}`pigs.Potential` holds up to one function of each kind and the runtime
`params` that both receive. Orientations $\mathbf{u}$ are unit vectors of length 3, and
positions have the length $d$ of the translational space. If a degree of freedom is absent,
its array has length 0.

## Built-in potentials

| Class | Energy | Needs |
|---|---|---|
| {py:class}`~pigs.HarmonicTrap` `(k, center=None)` | $k\,\lvert\mathbf{x}-\mathbf{c}\rvert^2/2$ (so $k = m\omega^2$) | translation, open boundary |
| {py:class}`~pigs.QuarticTrap` `(k)` | $k\sum_a x_a^4$ | translation, open boundary |
| {py:class}`~pigs.ExternalField` `(strength, axis=None)` | $-\text{strength}\;\hat{\mathbf n}\cdot\mathbf{u}$ ($\hat{\mathbf n}$ = normalised `axis`, default $z$) | rotation |
| {py:class}`~pigs.DipoleDipole` `(strength, fixed_axis=None)` | $\frac{C}{4\pi}\,\frac{\mathbf{u}_i\cdot\mathbf{u}_j - 3(\mathbf{u}_i\cdot\hat{\mathbf r})(\mathbf{u}_j\cdot\hat{\mathbf r})}{r^3}$ | translation (at most 3D); rotation unless `fixed_axis` is given |
| {py:class}`~pigs.CouplingTensor` `(tensor)` | $\sum_{i<j}\mathbf{u}_i^T S_{ij}\mathbf{u}_j + \sum_i \mathbf{u}_i^T S_{ii}\mathbf{u}_i$ | rotation, $N$ equal to the tensor size |

The built-ins are C++ terms compiled into the package, so they need no compiler. Their
`params` is a {py:class}`pigs.CppParams`, a mapping from field name to array: `k` and
`center` for {py:class}`~pigs.HarmonicTrap` (`center` has shape `(3,)`, zeros unless given),
`k` for {py:class}`~pigs.QuarticTrap`, `strength` and `axis` for
{py:class}`~pigs.ExternalField`, `strength` (and `axis` with `fixed_axis`) for
{py:class}`~pigs.DipoleDipole`, and `tensor` for {py:class}`~pigs.CouplingTensor`.

Details worth knowing:

- Traps and the field act on one particle at a time. The trap potentials are rejected
  under any periodic dimension, because a function of the wrapped position jumps at the
  box edge. {py:class}`~pigs.ExternalField` depends on orientation only and works in any
  boundary.
- {py:class}`~pigs.DipoleDipole` embeds a displacement in $d < 3$ dimensions in the first
  $d$ components of the dipoles, so 2D positions with 3D dipoles work. A coincident pair
  has energy $+\infty$, never NaN, so a Metropolis test always rejects it. It is
  long-ranged, so it cannot be used for moving particles in a periodic box (see
  [below](#long-range-interactions-in-a-periodic-box)). With `fixed_axis` all dipoles are
  polarised along that axis, `u` is ignored and the system needs no rotor.
- {py:class}`~pigs.CouplingTensor` takes an array `tensor` of shape $(N, N, 3, 3)$ with
  $S_{ij} = S_{ji}^T$ (anything else raises `ValueError`). Each pair is counted once, from
  the $i<j$ elements, and the diagonal blocks $S_{ii}$ are the self-energy of a particle
  with its own images. Positions are ignored, so the typical system has a rotor and no
  translation (rotors pinned to lattice sites).
- {py:class}`~pigs.ExternalField` is the usual way to polarise rotors. Its strength $u$
  gives $V=-u\cos\theta$ for the default axis.

### Pinned lattices: Ewald-summed coupling tensors

For rotors pinned on a periodic lattice, the interaction summed over every periodic image
is a fixed matrix between orientations, and {py:class}`~pigs.CouplingTensor` is built for it.
{py:func}`pigs.potentials.dipolar_coupling_tensor` computes that tensor for dipoles on a 2D
or 3D lattice by Ewald summation, with the truncation of both series controlled by a bound
on the whole neglected tail. A direct sum would be slowly convergent in 2D (the neglected
tail falls only as $1/r_\text{cut}$) and only conditionally convergent in 3D.

```python
import numpy as np
import pigs
from pigs.potentials import dipolar_coupling_tensor

a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])  # triangular lattice
supercell = np.array([3 * a1, 2 * a2])  # one lattice vector per row
sites = np.array([i * a1 + j * a2 for i in range(3) for j in range(2)])  # N = 6

S = dipolar_coupling_tensor(sites, supercell, strength=6.0)  # C_dd = 6
print(S.shape)
rotors = pigs.System(n_particles=6, rotation=pigs.LinearRotor(B=1.0))
lattice = pigs.CouplingTensor(S) + pigs.ExternalField(strength=4.0)
```

The `strength` is the coupling $C_{dd}$ of {py:class}`~pigs.DipoleDipole`, so the lattice
model and the open-boundary model use the same convention. The supercell vectors and the
site generator must agree: the supercell of $n_1\times n_2$ primitive cells has vectors
$n_1\mathbf a_1$ and $n_2\mathbf a_2$, and the sites are $i\mathbf a_1 + j\mathbf a_2$ with
$0\le i<n_1$, $0\le j<n_2$. For a 3D lattice the sum is only conditionally convergent, so
you must choose `surface="vacuum"` (a spherical sample in vacuum) or `"tinfoil"` (a
spherical sample in a conductor); for a 2D lattice `surface` must be `None`. The
lower-level {py:func}`pigs.potentials.dipolar_lattice_sum` returns the $3\times3$ sum for a
single separation.

## Composing potentials

Potentials add with `+`. The sum has one term for each part, and its `params` is the tuple
of the parts' `params` in order:

```python
total = pigs.HarmonicTrap(k=1.0) + pigs.ExternalField(strength=2.0)
print(len(total.params))  # 2: one entry per term
```

Because the parameters are runtime arguments, a parameter scan does not recompile anything.
Change the values in place (`total.params[0]["k"] = 2.0`), or assign `total.params` a new
tuple of the same structure: the values are copied into the existing arrays, so a built
`Simulation` sees either. A sum references its terms' own arrays, so changing `total.params` also changes
the terms it was built from (and the other way round). Assigning a different structure
raises `ValueError`: build a new `Potential`.

## Writing your own

A potential has a one-body function, a pair function, or both. Each is an `@njit` function
with a fixed signature, **even in one dimension and even if you do not use every
argument**:

```py
@njit
def one_body(x, u, p, species_p, params):
    """Energy of particle p alone. x: position (d,), u: orientation (3,)."""


@njit
def pair(dr, ui, uj, i, j, species_i, species_j, params):
    """Energy of the pair (i, j), dr = x_i - x_j. Symmetric under swapping i and j."""
```

A small pair potential with a species-dependent strength, and a check:

```python
from numba import njit

import pigs.testing


@njit
def dot(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit
def soft_core(dr, ui, uj, i, j, si, sj, params):
    return params[si, sj] * np.exp(-dot(dr, dr))


table = np.array([[1.0, 0.3], [0.3, 2.0]])  # strength for each pair of species
soft = pigs.Potential(pair=soft_core, params=table, cutoff=3.0, name="soft core")

box = pigs.System(
    n_particles=6,
    translation=pigs.Translation(ndim=2, lam=0.5, boundary=pigs.PeriodicBox(8.0)),
    species=[0, 0, 0, 1, 1, 1],
)
pigs.testing.check_potential(soft, box, pigs.default_rng(1))
```

Rules and tips:

- **Compile with Numba's nopython mode.** Use NumPy arrays and scalars only, no Python
  objects. The first simulation in a process compiles your functions, which takes a few
  seconds.
- **Put every parameter in `params`.** Numba freezes global variables at compile time, so
  changing a module-level constant afterwards silently has no effect. `params` is passed at
  call time, so you can change its values in place between runs (`soft.params[0, 0] = 2.0`)
  without recompiling. Assigning `soft.params` copies into the existing arrays, so a built
  `Simulation` sees it. It is `None`, a float64 array (other numbers are converted), or a
  tuple of such arrays; its shape is fixed once built. A change of a potential's params between
  sweeps is detected and the energies are recomputed automatically. Species tables go there too
  (`params[si, sj]` above).
- **Division by zero gives `inf` or `nan`; it does not raise.** `pigs` recompiles your
  functions with Numba's `error_model="numpy"` (a division by zero in the default
  `"python"` model raises `ZeroDivisionError` and makes every call about 4 to 7 times slower;
  see [Compilation](../how-it-works/compilation.md#the-error-model)). A move whose energy is
  `inf` or `nan` is rejected, so `1 / r**2` at coincident particles is a hard core. Helper
  functions that you call and that divide should be declared `@njit(error_model="numpy")`
  themselves, because only the function you pass in is recompiled. Declare `error_model`
  on your own function to opt out.
- **Avoid allocating in `pair`.** It is called $O(N)$ times per move. `(dr * dr).sum()`
  creates a temporary array on every call; write a small loop as `dot` does. Avoid
  `np.dot`, which needs SciPy's BLAS in Numba.
- **Cutoffs.** `cutoff` is the range of the pair term, and the combined kernel returns
  exactly 0 beyond it without calling your function. It is needed for any minimum-image
  pair term in a periodic box (see below), and a finite `cutoff` requires a pair function
  with `images="minimum"`. Make a truncated term go smoothly to zero, or the kink
  biases the energy.
- **One-body terms in periodic boxes** receive wrapped absolute positions, so they must
  be periodic in the box length.
- **`images`.** The default `images="minimum"` says the pair function is a short-range
  term evaluated at the minimum image only. `images="included"` says the function is
  periodic in `dr` and already sums every periodic image (as a tabulated lattice sum would);
  no cutoff applies to it.
- **Other forms.** For many-body terms or neighbour lists, use
  {py:class}`pigs.CustomPotential` `(particle_energy, slice_energy, params)` and supply the
  two energy kernels directly (see its docstring for the signatures). It cannot be added
  to a {py:class}`~pigs.Potential`, and a genuinely many-body potential needs
  `cache="none"` in the simulation.
- **Validators.** `Potential(..., validator=f)` takes a function of the `System` that raises
  if the potential does not fit it. Every built-in potential uses one.

### Checking a potential

{py:func}`pigs.testing.check_potential` `(potential, system, rng)` runs once, before a
simulation, and raises `AssertionError` with the offending configuration. It works for every
kind of term. It first calls `potential.validate(system)`; then on random configurations it
checks that the energies are finite, that the slice energy matches the per-particle energies,
and that the pair contributions are symmetric under $i\leftrightarrow j$. The simulation does
not re-check these on every call, so an asymmetric pair function would otherwise bias the
results silently.

## Writing terms in C++

A term written in C++ runs at the speed of the built-ins. `Potential.from_cpp(source, params,
cutoff=..., images=...)` takes the source of a struct whose fields are its parameters, and
registers it with `PIGS_POTENTIAL(Name, field, ...)`. A pair term is a function of
`pigs::Pair<V>`, which holds the (minimum-image) displacement `dr`, `r2 = |dr|^2`, the
orientations `ui`, `uj`, the indices `i`, `j` and the species `si`, `sj`. Written as a
template in `V`, it is evaluated on SIMD batches of partners (use `pigs::exp`, `pigs::sqrt`,
`pigs::log`, `pigs::erfc`, `pigs::abs`, `pigs::min`, `pigs::max`, `pigs::select` for the
math); written for `double`, it is a plain loop. A one-body term is `double one_body(const
pigs::Bead&) const` (`b.x`, `b.u`, `b.p`, `b.species`, `b.d`). A field is a `double` or a
`pigs::Array` (a float64 array of any shape, for example `table(si, sj)`).

```python
soft_core = pigs.Potential.from_cpp(
    """
    struct SoftCore {
        double strength, width;
        template <class V>
        V pair(const pigs::Pair<V>& q) const {
            return strength * pigs::exp(-q.r2 / (width * width));
        }
    };
    PIGS_POTENTIAL(SoftCore, strength, width)
    """,
    {"strength": 2.0, "width": 0.7},
    cutoff=3.0,
)
pigs.testing.check_potential(soft_core, box, pigs.default_rng(1))
soft_core.params["strength"] = 3.0  # read live: nothing is recompiled
print(soft_core.params)
```

- **Parameters.** `params` is a {py:class}`pigs.CppParams`: a mapping from each field name to
  a float64 array (0-dimensional for a scalar). `params["strength"] = 3.0` copies in place
  and `soft_core.params = {...}` copies every value; keys and shapes cannot change
  (`ValueError`). The keys must be the struct's fields (`ValueError` when the term is built
  for a simulation).
- **Compilation** happens the first time a simulation or `check_potential` needs the term,
  for the dimension and boundary of its system, with the system C++ compiler. A
  syntax error raises {py:class}`pigs.CompileError` with the compiler's message. All the user
  C++ terms of one potential go into one module and one fused pair loop. The result is cached
  on disk; see [Building](../developer/building.md#compiler-and-cache-for-c-terms).
- **Cutoff, images, validators** are as for `@njit` terms: pairs beyond `cutoff` contribute
  exactly 0 and are not evaluated.
- **Many-body potentials.** {py:meth}`pigs.CustomPotential.from_cpp` `(source, params,
  pairwise=True)` takes a struct registered with `PIGS_CUSTOM_POTENTIAL` that defines
  `double particle_energy(const pigs::Slice&, int64_t p, const double* xp, const double* up,
  double* pair_out) const` and `double slice_energy(const pigs::Slice&, double* e_out) const`,
  with the semantics of the Numba kernels of {py:class}`pigs.CustomPotential`.

## Long-range interactions in a periodic box

**The current version cannot simulate long-range interactions, such as dipole-dipole,
between particles that move in a periodic box.** A dipolar gas or liquid under periodic
boundaries is therefore out of reach for now. What works:

| Situation | Long-range interactions |
|---|---|
| Open boundaries, or particles in a trap | Supported: every pair is evaluated exactly. |
| Pinned sites on a periodic lattice (rotors on a lattice) | Supported: `dipolar_coupling_tensor` sums every periodic image by Ewald summation into a {py:class}`~pigs.CouplingTensor`. |
| Moving particles in a periodic box, short-range interactions | Supported: declare a `cutoff` of at most half the box length. |
| Moving particles in a periodic box, long-range interactions | **Not supported.** |

The reason is how a pair term is evaluated: at the minimum image of the displacement, which
is the single nearest copy of the partner. That is exact for a short-range interaction and
truncates a long-range one. Under periodic boundaries the library therefore refuses a
`images="minimum"` pair term whose `cutoff` exceeds half the shortest periodic box length,
including an unbounded one such as {py:class}`~pigs.DipoleDipole`. The simulation raises
`ValueError` instead of approximating silently.

You can declare a cutoff for a dipolar interaction, but that changes the model rather than
approximating it: in two and three dimensions the neglected tail of a dipolar sum shrinks
only slowly with the cutoff, so the results describe a different, truncated interaction. Do
it only if a truncated interaction is what you mean to study.

The planned fix needs no change to the design. An interaction summed over all periodic
images is still a pair interaction, one that is periodic in the displacement, so it fits
the existing pair interface and energy cache. The plan is to tabulate the image-summed pair
function over the box with the same Ewald core that the pinned lattices use, and to use it
as an `images="included"` pair term, added with `+` to a short-range part. The interface
and validation for such terms already exist.
