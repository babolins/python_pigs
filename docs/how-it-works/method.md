# The method

This page explains what the Monte Carlo is sampling and which averages are taken from it.
The pages that follow describe how the pieces are implemented.

## The projector and the path

The ground state of a Hamiltonian $H$ is obtained by projecting a trial wavefunction
$\Psi_T$ in imaginary time,

$$
|\Psi_0\rangle \propto \lim_{\beta\to\infty} e^{-\beta H/2}\,|\Psi_T\rangle ,
$$

where $\beta$ is the total imaginary-time length of the path, so the centre of the path is
$\beta/2$ from either end. Any
$\Psi_T$ with a non-zero overlap with the ground state will do, and the error at finite
$\beta$ decays as $e^{-\beta\Delta}$, with $\Delta$ the gap to the first excited state that
$\Psi_T$ overlaps. A good trial function only shortens the $\beta$ needed.

The path integral discretises the projector into $M-1$ steps of length $\tau=\beta/(M-1)$.
A path is a sequence of $M$ **slices** $R_0,\dots,R_{M-1}$; each slice is a complete
configuration of the $N$ particles, and a particle's coordinates on successive slices form
its worldline (a chain of beads). The probability of a path is

$$
P(R_0,\dots,R_{M-1}) \;\propto\;
\Psi_T(R_0)\,\Bigl[\prod_{s=0}^{M-2}\rho_0(R_s,R_{s+1};\tau)\Bigr]\,
e^{-S_V[R]}\;\Psi_T(R_{M-1}).
$$

- $\rho_0$ is the exact free-particle propagator over one step. For a translational degree
  of freedom it is a Gaussian, $\exp[-|\Delta\mathbf r|^2/(4\lambda\tau)]$ with
  $\lambda=\hbar^2/2m$; for a linear rotor it is the sum over spherical harmonics
  $\sum_l \tfrac{2l+1}{4\pi}P_l(\cos\gamma)\,e^{-B\tau\,l(l+1)}$, with $B=\hbar^2/2I$ and
  $\gamma$ the angle between the two orientations. Both are described by the kernels in
  [How moves are built](moves.md).
- $S_V$ is the potential part of the action: the time integral of $V$ along the path,
  approximated from the slice energies. The primitive and extrapolated forms are the
  subject of [The actions](actions.md).
- The trial wavefunction appears only at the two ends of the path, $s=0$ and $s=M-1$. In
  the interior there is no information about $\Psi_T$.

The paths are *open* at the ends, where $\Psi_T$ closes them, and continuous everywhere
else; the library implements only this case (the ground state, $T=0$). The particles are
treated as distinguishable. This is exact for the ground state of bosons: it is nodeless
and symmetric, so the projection of any symmetric $\Psi_T$ stays symmetric, and no
permutation sampling is needed. Fermionic and excited states are out of scope.

Each particle has a translational degree of freedom, a linear-rotor one, or both. The free
propagator factorises over them; the potential and the trial function are what couple them.

## What is measured where

Different estimators are taken at different places on the path, because the path
distribution means different things at different slices.

**Diagonal (centre-slice) estimators.** The centre slice, at imaginary time $\beta/2$ from
both ends, is distributed as $\langle R|e^{-\beta H/2}\Psi_T\rangle^2$, which tends to
$|\Psi_0(R)|^2$. Any function of the coordinates only (pair correlation, radial density,
orientation histograms, polarisation, the potential energy) is averaged over this slice.
The built-in observables use the centre slice for this reason, and `CenterPotential` can
average over a small window of central slices. This is also why the number of slices
must make the centre a *block boundary* of the extrapolated action
(see [The actions](actions.md)): interior beads of an extrapolated block are not
distributed as $|\Psi_0|^2$.

**The mixed energy estimator.** The energy is taken at the ends of the path, where $\Psi_T$ sits:

$$
E_\text{mix}=\frac{\langle\Psi_T|H\,e^{-\beta H}|\Psi_T\rangle}{\langle\Psi_T|e^{-\beta H}|\Psi_T\rangle}
\;\xrightarrow{\beta\to\infty}\;E_0 ,
$$

which is the average of the local energy $E_L(R)=H\Psi_T(R)/\Psi_T(R)$ over the end slices.
$\Psi_T$ enters through $E_L$, so it must supply its derivatives
(see [Trial wavefunctions](../user-guide/trial-wavefunctions.md)). `MixedEnergy` averages
$E_L$ at the two ends and reports it together with the centre-slice potential
$V_c$ and the kinetic remainder $T=E_\text{mix}-V_c$, all per particle. The mixed
estimator is used for the energy only: other observables measured at the ends would give
the mixed distribution $\Psi_T\Psi_0$, not $|\Psi_0|^2$.

**Convergence in $\beta$.** The mixed energy has a path of length $\beta$ between its two
trial functions. A centre-slice average sees only $\beta/2$ of projection on each side, so it
generally converges more slowly. A $\beta$ that is long enough for the energy may be too
short for a structure function: check the observables you care about, not only the energy
(see [Choosing $\tau$ and $\beta$](../user-guide/time-grid-and-actions.md)).

## Two separate convergences

Two parameters have to be taken to their limits, and they are independent.

- $\beta\to\infty$ removes the dependence on $\Psi_T$. It is controlled by the physics
  (the gap) and is checked by repeating the run at larger $\beta$ at the same $\tau$.
- $\tau\to0$ removes the discretisation error of the action. Its rate depends on the
  action: $\tau^2$ for the primitive one, $\tau^6$ for the extrapolated one, when the
  potential is smooth.

The Monte Carlo itself adds only statistical error, which is estimated from the block
means with the tools in [Analysis](../user-guide/analysis.md).
