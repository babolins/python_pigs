# Time grid and actions

## The time grid

{py:class}`pigs.TimeGrid` fixes the projection time $\beta$ and the number of slices
$M$ (`n_slices`). The $M-1$ links of the path each span $\tau = \beta/(M-1)$:

```python
import pigs

grid = pigs.TimeGrid(beta=8.0, n_slices=257)
print(grid.tau, grid.center_slice, grid.max_level)
```

$M$ must be odd and at least 3, so that a centre slice, $(M-1)/2$, exists. The action and
the moves add constraints on $M$:

| Choice | Requirement on `n_slices` (M) | Examples |
|---|---|---|
| `PrimitiveAction()` | odd | 3, 5, ..., 129, 131, ... |
| `ExtrapolatedAction()` (the default) | $M-1$ divisible by 8 | 9, 17, ..., 129, 257, ... |
| `Bisection(levels=L)` | $M-1 \ge 2^L$ | $L=3$ needs $M \ge 9$ |

The requirement of the action is checked when the `Simulation` is built, and the error
names the nearest valid values:

```python
try:
    pigs.ExtrapolatedAction().validate(pigs.TimeGrid(beta=8.0, n_slices=101))
except ValueError as err:
    print(err)
```

`max_level` is the largest bisection level the grid can hold. With the default
schedule the number of levels is `min(3, max_level)`.

## Primitive and extrapolated actions

Free-particle links are exact for translation and (tabulated) for rotors, so the time-step
error comes only from how the potential is accumulated along the path. The two actions
differ in that rule.

{py:class}`pigs.PrimitiveAction` is the trapezoid rule,

$$
S_V = \tau\Big[\tfrac12 V_0 + \sum_{s=1}^{M-2} V_s + \tfrac12 V_{M-1}\Big],
$$

where $V_s$ is the potential energy of slice $s$. Its error is $O(\tau^2)$, its weights are
always positive, and it only needs an odd $M$. Use it as a reference, for potentials that
are steep on the scale of $\tau$ (a repulsive core, see below), and when you want no
constraints on $M$.

{py:class}`pigs.ExtrapolatedAction` is the sixth-order action of Zillich, Mayrhofer and
Chin (J. Chem. Phys. 132, 044103, 2010). Over each block of 4 links it combines the
trapezoid rule at steps $\tau$, $2\tau$ and $4\tau$ evaluated on the same fine path
(Richardson extrapolation):

$$
w = \tfrac{64}{45}e^{-\tau a} - \tfrac49 e^{-\tau b} + \tfrac1{45}e^{-\tau c},
$$

with $a = \tfrac12(V_0 + V_4) + V_1 + V_2 + V_3$, $b = V_0 + 2V_2 + V_4$ and
$c = 2(V_0 + V_4)$. It needs only the potential energies of the slices, no gradients,
and allows much larger time steps for smooth potentials. Two consequences follow from
its structure.

- **$M-1$ must be a multiple of 8.** The blocks start at slices $0, 4, 8, \dots$, and only
  block boundaries carry valid diagonal observables, so the centre slice $(M-1)/2$ has to
  be one.
- **The weight $w$ can be negative.** One coefficient is negative, so for a large
  $\tau$ times the variation of $V$ within a block the combination can drop below zero,
  and a negative weight is not a probability.

### The negative-weight policy

`ExtrapolatedAction(negative_policy=...)` decides what happens when a *proposed* path has
a negative weight:

- `"reject"` (the default) rejects the move, which samples $\max(w, 0)$ instead of $w$;
- `"raise"` raises `RuntimeError`.

A negative weight in the *current* path, for example in the initial configuration or
after a bad restart, always raises. Rejecting is an approximation. At moderate time steps
and sensible parameters a well-formed proposal almost never has a negative weight and
the bias is negligible, but **watch the reported fraction**: each move's statistics
count `negative_weights` (see [Moves](moves.md) and `BlockResult.move_stats`). If it is
more than a rare event, or grows as you change parameters, the time step is too large for
the extrapolated action at those parameters: reduce $\tau$ (increase `n_slices`), or
compare with `PrimitiveAction`, which cannot produce negative weights. There is
deliberately no automatic threshold, because what counts as negligible depends on the
observable and its error bar.

### Limitation: steep repulsive cores

`ExtrapolatedAction` is **not valid for steep repulsive cores** such as hard spheres or a
$(\sigma/r)^{12}$ wall. The extrapolation combines three terms, and the last,
$\tfrac1{45}e^{-\tau c}$ with $c = 2(V_0+V_4)$, sees only the two slices at the ends of the
block of four links. When beads in the interior of a block overlap, $V_1, V_2, V_3$ are
huge and $e^{-\tau a}$ and $e^{-\tau b}$ are negligible, but the coarse term does not
notice: the block weight is then about $\tfrac1{45}e^{-\tau c}$, a small *fixed* cost,
instead of an exponentially small number. Such configurations are accepted far too often
and the results are biased, even though no weight is negative.

Use `PrimitiveAction`, or a much smaller $\tau$, for such potentials. A soft or smooth
repulsion, where $\tau V$ stays moderate within a block, is fine. The move statistics
flag the condition: a per-move counter `coarse_dominated` counts accepted proposals that
leave a block with $\tau(a - c) > \ln 64$, that is, with the coarse term dominating, and
the simulation raises a `RuntimeWarning` when it exceeds a fraction $10^{-3}$ of the
accepts in a block.

The same counter also catches a smooth potential at a time step that is too large for it:
with $V = x^4$ at $\tau = 1/4$, for example, about 0.1–3% of accepted moves leave a
coarse-dominated block. The extrapolation is then outside its range of validity, and the
remedy is the same: a smaller $\tau$, or `PrimitiveAction`.

```py
stats = block.move_stats["Bisection(translation)"]
print(stats["coarse_dominated"], stats["accepts"])
```

Intermediate bisection levels always use the primitive action at the coarse spacing;
only the final level, which decides the move, uses the full action, so the chain is
exact for the action you chose.

## Choosing $\tau$ (and $\beta$)

Choose $\beta$ for the projection and $\tau$ for the accuracy, separately.

1. Pick $\beta$ from the gap $\Delta$ to the first excited state your trial wavefunction
   overlaps: errors fall as $e^{-\beta\Delta}$. Several units of $1/\Delta$ are typical, and
   a better $\Psi_T$ needs less. When the gap is unknown, increase $\beta$ until the
   observables stop changing.
2. Fix $\beta$ and increase $M$ (decrease $\tau$) until the observables stop changing
   within their error bars. The error should fall like $\tau^2$ for the primitive action
   and much faster for the extrapolated one; a plot of the error against $\tau^2$ or
   $\tau^6$ should be linear.
3. What matters is $\tau$ times the variation of the potential between neighbouring slices,
   not the ground-state energy. Stiff or singular potentials need a
   smaller $\tau$ than the oscillator-like energy scale suggests, and for a steep
   repulsive core the primitive action (see above).

A small $\tau$ costs more kernel work per sweep. A larger $M$ also makes bisection
efficient: $\tau$ determines how wide a bisection segment of $2^L$ links is, and with it
the acceptance (see [Moves](moves.md)).

## Convergence checks

- **Two grids.** Run $(\beta, M)$ and $(\beta, 2M-1)$, which halves $\tau$ and keeps the
  extrapolated action's constraint $(M-1)\bmod 8 = 0$ satisfied. The results should agree
  within the error bars.
- **Two actions.** At a $\tau$ that should be safe for the extrapolated action, compare it
  with the primitive action at a much smaller $\tau$.
- **Two projection times.** Run $(\beta, M)$ and $(2\beta, 2M-1)$ at the same $\tau$.
- **The negative-weight fraction.** Zero or negligible for the extrapolated action.
- **The energy drift** reported per block (see [Running](running.md)).

A single run says nothing about convergence in $\beta$ or $\tau$: the statistical error
bar only measures sampling.
