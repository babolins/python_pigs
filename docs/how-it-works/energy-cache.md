# The energy cache

The dominant cost of PIGS is the change of potential energy, $\Delta V$, when one bead of
one particle moves: it is evaluated for every proposal, and for a pair potential it needs
$O(N)$ pair evaluations. The energy cache keeps what is needed to halve that cost.

## What is stored

The path stores, next to the coordinates:

| Array | Shape | Meaning |
|---|---|---|
| `v_slice` | `(M,)` | $V(R_s)$, the total potential energy of each slice |
| `e_particle` | `(M, N)` | $e_s(p)=V_\text{ext}(p)+\sum_{j\ne p}v(p,j)$, the energy of each particle at each slice |

and the optional `pair` array `(M, N, N)` of every pair term, empty unless the strategy
is `"pair"`. The C++ `Energy` object works on these arrays. `v_slice` and `e_particle` are the path's own arrays, not copies. The layout is
slice-major and C-contiguous: $\Delta V$ of one particle at one slice reads all $N$
particles on that slice, so they should be adjacent in memory.

## $\Delta V$ and commit

The energy methods act on **one particle at one slice**, through the plugin's per-bead
`particle_energy` call (see [Architecture](architecture.md)). A move that changes many
slices (bisection, rigid) calls them once per slice.

- `delta(x_s, u_s, s, p, xp, up, species, pair_out, work)` returns
  $\Delta V=e(\text{new})-e_s(p)$. The old energy comes from the cache, so it takes
  $N-1$ pair evaluations (a cacheless evaluation would take $2(N-1)$). It leaves the new pair
  terms in `pair_out` and changes nothing else. The proposed coordinates of the moving
  particle are passed explicitly, and every other particle is read from the path.
- `commit(..., dv, pair_out, work)` accepts the proposal that `delta` just
  evaluated. It updates `v_slice[s]` and `e_particle[s, p]` by `dv`, and the entries of
  all other particles $j$ by the change of their pair term with $p$; only then does it write
  the new coordinates into the path, because the old ones are still needed.
- `recompute(x, u, species, work)` rebuilds every entry from scratch and returns
  the largest absolute change.

`pair_out` (length $N$) and `work` (small scratch) are scratch arrays owned
by the caller, so nothing here allocates.

## Strategies

How the other particles' entries are updated on acceptance is a speed and memory trade-off,
selected by `Simulation(cache=...)`. It has no effect on the physics.

| Strategy | Memory | Pair evaluations per proposal |
|---|---|---|
| `"none"` | $M$ | $2(N-1)$ (old and new energy) |
| `"particle"` (default) | $MN$ | $N-1$, plus $N-1$ more on acceptance to recover the old pair terms |
| `"pair"` | $MN^2$ | $N-1$; the old terms are in the cache. Small $N$ only: it is refused above a memory limit |

`"none"` is the right choice for a `CustomPotential` that is not pairwise (a many-body
term): the other strategies assume that `pair_out[j]` is exactly the change of particle
$j$'s energy.

## Drift and periodic recomputation

Updating the cache by differences accumulates rounding error over millions of accepted
moves. Every `check_interval` sweeps (default 100) the `Simulation` therefore

1. projects every bead back onto its manifold, which wraps positions into the box and
   renormalises orientations;
2. recomputes every cache entry from scratch (`recompute_energies()`), and
3. records the **drift**, the largest absolute change of any entry, in the result of the
   block (`BlockResult.energy_drift`).

The drift is compared with an absolute plus a relative tolerance,
$10^{-10}+10^{-8}\max_s|V_s|$, so that a zero energy is not a problem, and a
`RuntimeWarning` is emitted when it is exceeded. The recomputation has already repaired the
cache by then. A warning at every check is not a rounding effect: the usual cause is a pair term that is
not symmetric under exchanging the two particles, which `pigs.testing.check_potential`
tests for.

The recomputation also gives the potential energy of the initial path, which must be finite
at every slice, or the `Simulation` constructor raises and names the slice.
