# Concepts and units

## What PIGS computes

Path Integral Ground State (PIGS) Monte Carlo projects a trial wavefunction $\Psi_T$ onto
the ground state of a Hamiltonian $H$ by evolving it in imaginary time $\beta$:

$$
|\Psi_0\rangle \propto \lim_{\beta\to\infty} e^{-\beta H/2}\,|\Psi_T\rangle ,
\qquad
\langle O\rangle_0 = \lim_{\beta\to\infty}
\frac{\langle\Psi_T|e^{-\beta H/2}\,O\,e^{-\beta H/2}|\Psi_T\rangle}
     {\langle\Psi_T|e^{-\beta H}|\Psi_T\rangle}.
$$

The propagator $e^{-\beta H}$ is split into $M-1$ short steps of length
$\tau = \beta/(M-1)$, and the resulting integral over the intermediate configurations
(the **beads**, one set of particle coordinates per imaginary-time **slice**) is sampled
by Monte Carlo. The sampled object is therefore a *path*: $M$ configurations of all $N$
particles, joined by free-particle links, weighted by the potential, with $\Psi_T$ at the
first and last slice. It is a classical-looking system of $N$ polymers, which is what the
moves of [Moves](moves.md) update.

The temperature is zero. There is no thermal ensemble: $\beta$ is the projection time,
and it only has to be long enough that excited states are projected out.

## Hamiltonian, units and conventions

Each particle can translate in $d$ dimensions, rotate as a linear rotor, or both:

$$
H = \sum_i\Big[-\lambda_i\nabla_i^2 + B_i\,\mathbf L_i^2\Big]
    + \sum_i V_1(i) + \sum_{i<j} V_2(i,j).
$$

- $\hbar = 1$, and every other unit is yours: lengths, energies, masses only need to be
  consistent.
- `lam` $=\lambda = \hbar^2/2m$ is the kinetic constant of translation, so a particle of
  mass $m = 1$ has $\lambda = 1/2$.
- `B` $= \hbar^2/2I$ is the rotational constant, with $\mathbf L^2$ having eigenvalues
  $l(l+1)$, so a rotor has levels $B\,l(l+1)$.
- $B$ has units of energy, $\lambda$ of energy times length squared, $\beta$ and $\tau$ of
  inverse energy.
- A rotor orientation is a unit vector $\mathbf u$ in 3D, stored with shape `(3,)`; an
  absent degree of freedom has width 0. The whole path is stored as `x` of shape
  `(M, N, d)` and `u` of shape `(M, N, 3)`.
- Slices are numbered $0, \dots, M-1$; the **centre slice** is $(M-1)/2$, and $M$ must be
  odd.

## Estimators: mixed and centre

Two kinds of estimator are used, and they converge differently.

**The energy is the mixed estimator at the path ends.** With $E_L(R) =
(H\Psi_T)(R)/\Psi_T(R)$ the local energy,

$$
E = \tfrac12\big[E_L(R_0) + E_L(R_{M-1})\big]
$$

averaged over the sampled paths is exact for the ground-state energy as $\beta\to\infty$,
because $H$ is Hermitian and the ground state is an eigenstate. It converges as
$e^{-\beta\Delta}$ with $\Delta$ the gap to the lowest excited state that $\Psi_T$
overlaps. Its variance is the variance of $E_L$ at the ends, which vanishes if $\Psi_T$ is
exact. {py:class}`pigs.MixedEnergy` returns $(V_c, T, E)$ **per particle**, with $V_c$
the potential energy at the centre slice and $T = E - V_c$. Multiply by $N$ for totals.

**Diagonal observables are measured at the centre slice.** A function $O(R)$ of the
configuration (a pair correlation, a density, a polarisation) evaluated at the centre
slice is the *pure* estimator: it converges to the true ground-state average
$\langle\Psi_0|O|\Psi_0\rangle$ and does not depend on $\Psi_T$ beyond the finite-$\beta$
error. Measuring such an observable at the ends would give the mixed estimator
$\langle\Psi_T|O|\Psi_0\rangle$, which is biased by the trial wavefunction. Hence
{py:class}`pigs.PairCorrelation`, {py:class}`pigs.RadialDensity`,
{py:class}`pigs.Polarization` and the others read the centre slice. Only observables that
are functions of the configuration (diagonal in position and orientation) can be
measured this way. Off-diagonal quantities, such as one-body density matrices, need a
broken path and are not available.

Which slices carry a valid diagonal observable depends on the action: for the extrapolated
action only the slices at the block boundaries (multiples of 4) do, which is why it needs
$(M-1)$ divisible by 8 so that the centre is one. See
[Time grid and actions](time-grid-and-actions.md).

## Distinguishable particles and bosons

The simulated particles are distinguishable: there are no permutation moves. This is
exact for the ground state of identical bosons, because it is nodeless and symmetric under
exchange, so no symmetrisation of the paths is needed. The consequence for you: observables must be symmetric under exchange of
identical particles (all the built-in ones are), and fermions are out of reach. Particles
that are physically different (a mixture) are labelled by `species`, which potentials and
trial wavefunctions receive. See [Systems](systems.md).

## When are results exact?

Three errors remain, and only the first is under the control of a single run.

1. **Statistical error.** Decreases as the square root of the run length; estimate it with
   the binning analysis in [Analysis](analysis.md), which accounts for correlation.
2. **Finite $\beta$.** The path projects onto the ground state only as $\beta\to\infty$.
   Repeat the calculation at increasing $\beta$ until the observable stops changing within
   its error bar. A trial wavefunction close to the ground state converges at smaller
   $\beta$. Diagonal observables at the centre are less sensitive to $\Psi_T$ than the mixed
   energy but converge with the same gap.
3. **Finite time step $\tau$.** Free-particle links are exact, so the only approximation
   is how the potential is accumulated along the path: the error is $O(\tau^2)$ for
   {py:class}`pigs.PrimitiveAction` and higher order for
   {py:class}`pigs.ExtrapolatedAction`. Repeat at smaller $\tau$ (keeping $\beta$ fixed,
   so larger $M$) to check. Rotor propagators are tabulated; `n_table_bins` of
   {py:class}`pigs.LinearRotor` sets the resolution.

Always vary $\beta$ and $\tau$ separately; do not shrink $\tau$ by lengthening
$\beta$. A matching exact result (a harmonic trap, a single rotor in a field) is the
best test of a new setup, as the [examples](../examples.md) do.
