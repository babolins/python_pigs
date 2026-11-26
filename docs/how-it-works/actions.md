# The actions

An action answers one question: when a move changes the beads on some slices, by how much
does the logarithm of the potential part of the path weight change? Both actions work from
the slice energies $V_s=V(R_s)$ alone, with no gradients. Each action supplies two
kernels (in the C++ engine), and both return the log weight ratio
$\ln(W_\text{new}/W_\text{old})=-(S_\text{new}-S_\text{old})$:

- `log_ratio_coarse(v_old, v_new, s0, s1, k)` is the primitive trapezoid at spacing $2^k$
  over the slices $s_0, s_0+2^k,\dots,s_1$, with weight $\tfrac12$ at the path ends. The
  intermediate stages of a bisection move use it, whichever action the simulation has.
- `log_ratio_full(v_old, v_new, s0, s1)` returns the log ratio of the action itself and a
  flag `ok`, which is `False` when the proposed weight is negative.

`v_old` is the path's `v_slice`; `v_new` is a scratch array that holds the proposed slice
energies on the changed range `s0..s1`. Entries outside that range are never read, so a move
need not keep the rest of the array up to date. The action is a runtime object chosen when
the `Simulation` is built.

## The primitive action

`PrimitiveAction` is the trapezoid rule,

$$
S_V=\tau\Bigl[\tfrac12V_0+\sum_{s=1}^{M-2}V_s+\tfrac12V_{M-1}\Bigr],
$$

whose error is $O(\tau^2)$. It needs only an odd number of slices (so that a centre slice
exists), its weight is always positive, and it is the reference against which the moves and
the extrapolated action are tested. For potentials with steep repulsive cores, it is the
better choice (see below).

## The extrapolated action

`ExtrapolatedAction` is the sixth-order action of Zillich, Mayrhofer and Chin
(J. Chem. Phys. 132, 044103, 2010). The path is cut into blocks of four links, starting at
slices $0, 4, 8,\dots$. For the block with slice energies $V_0,\dots,V_4$ the weight is

$$
w=\tfrac{64}{45}\,e^{-\tau a}-\tfrac49\,e^{-\tau b}+\tfrac1{45}\,e^{-\tau c},
$$

$$
a=\tfrac12(V_0+V_4)+V_1+V_2+V_3,\qquad
b=V_0+2V_2+V_4,\qquad
c=2(V_0+V_4).
$$

This is the Richardson extrapolation of the trapezoid factor at the steps $\tau$, $2\tau$ and
$4\tau$, all evaluated on the same fine path. The weight of the path is the product of its
block weights, and a move that changes some slices re-evaluates only the blocks that
overlap them.

**Evaluation without overflow.** The coefficients sum to 1, so $e^{-\tau a}$ factors out
exactly:

$$
\ln w=-\tau a+\ln\Bigl(\tfrac{64}{45}-\tfrac49e^{\tau(a-b)}+\tfrac1{45}e^{\tau(a-c)}\Bigr).
$$

The bracket depends only on energy differences inside the block, and the largest exponential
is factored out when it is evaluated, so nothing overflows at large slice energies; its sign
alone decides whether $w>0$.

### Why $(M-1)$ must be a multiple of 8

Blocks of four links must tile the path, so $M-1$ is a multiple of 4. The centre slice
$(M-1)/2$ must also be a block boundary, because the interior beads of a block are
integration variables of a linear combination of propagators, and are not distributed
as $|\Psi_0|^2$; diagonal estimators are only physical at block boundaries
(see [The method](method.md)). Together these give $(M-1)\bmod8=0$, so $M=9,17,25,\dots$.
`TimeGrid` and the action validate this when the simulation is built, report every violated
requirement together, and name the nearest valid $M$:

```python
import pigs

grid = pigs.TimeGrid(beta=1.0, n_slices=19)  # M - 1 = 18: fine for the primitive action
pigs.PrimitiveAction().validate(grid)
try:
    pigs.ExtrapolatedAction().validate(grid)
except ValueError as err:
    print(err)
```

A bisection with $L$ levels also needs $M-1\ge2^L$, for either action.

### Negative weights

One of the three coefficients is negative, so $w$ can be negative when $\tau$ times the
variation of $V$ inside a block is large. A negative weight is not a probability. The
action handles it according to `ExtrapolatedAction(negative_policy=...)`:

- `"reject"` (the default) rejects a proposal with a negative weight, which samples
  $\max(w,0)$ instead of $w$. This is an approximation. It is negligible at moderate $\tau$,
  where well-formed proposals almost never have a negative weight. The library sets no
  threshold for "negligible", because that depends on the observable and its error bar.
  Instead every move counts the negative weights it meets (`negative_weights` in
  `MoveStats`), and a count that is more than a rare event shows that the run has left the
  regime in which the approximation holds.
- `"raise"` raises `RuntimeError` at the first negative proposal.

If the *current* configuration has a negative weight (a bad initial condition or a corrupted
restart) a `RuntimeError` naming the block is raised whatever the policy, and the
`Simulation` constructor checks the initial path in the same way.

### Limitation: steep repulsive cores

The extrapolation is not valid for a steep repulsive core (hard spheres, a
$(\sigma/r)^{12}$ wall) at a $\tau$ that is not tiny. The reason is in the third term,
$\tfrac1{45}e^{-\tau c}$ with $c=2(V_0+V_4)$. It sees only the two slices at the ends of
the block. If beads in the *interior* of a block overlap, $V_1,V_2,V_3$ are huge and the
first two terms, $e^{-\tau a}$ and $e^{-\tau b}$, are negligible, but the coarse term
does not notice. The block weight is then about $\tfrac1{45}e^{-\tau c}$, a small *fixed*
cost, instead of an exponentially small number. Such configurations are accepted far too
often, and the results are biased even though no weight is negative.

The move statistics are being extended to flag this condition: a per-move `coarse_dominated`
counter records accepted proposals in which the coarse term dominates the block weight, and
a warning is raised when it is more than a small fraction of the acceptances. See
[Time grid and actions](../user-guide/time-grid-and-actions.md) for how to read it. For
steep repulsion, use `PrimitiveAction` or a much smaller $\tau$; a soft or smooth repulsion,
where $\tau V$ stays moderate within a block, is fine.

## Intermediate levels and exactness

A multilevel bisection decides in stages (see [How moves are built](moves.md)). Every
intermediate stage uses the coarse primitive trapezoid; only the last stage, which finally
decides the move, uses the full action. The product of the stage ratios telescopes to the
ratio of the full path weights, so the chain samples exactly the distribution of the action
you chose, and the coarse stages only decide how early a bad proposal is rejected.
