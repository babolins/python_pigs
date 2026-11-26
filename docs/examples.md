# Examples

Every script in `examples/` is a complete, runnable simulation with a physical setting
described in its docstring. Most compare the result with an exact or known value and print
error bars from `pigs.analysis`. Run one from the repository root:

```bash
uv run python examples/single_dipole.py            # full run, a few minutes at most
uv run python examples/single_dipole.py --quick    # short run, about 30 s
```

The scripts take no other arguments and write no files. The first simulation in each process
spends a few seconds compiling the Numba terms of the example, if it has any. Units are stated in each docstring: the
rotational constant $B=\hbar^2/2I$ and $\lambda=\hbar^2/2m$ are in the same energy units as
the potential, and energies are quoted per particle or per rotor where the printout says so.

This page lists the scripts that exist at the time of writing, from the simplest to the most
involved. Each entry gives the physics, what it demonstrates, and the full source.

## A single linear rotor in a field

**Physics.** $H=B\hat L^2-u\cos\theta$ with $B=1$, $u=2$. The smallest complete simulation.

**Demonstrates.** `ExternalField`, `FieldAlignedRotorTrial`, the `MixedEnergy`, `OrientationHistogram` and `Polarization` observables, error bars from `binning_analysis`, a checkpoint with `get_state`/`set_state` (the second half of the run is repeated exactly), and a comparison with exact diagonalisation in a truncated $l$ basis.

Run with `uv run python examples/single_dipole.py [--quick]`.

```{literalinclude} ../examples/single_dipole.py
:language: python
```

## Bosons in a harmonic trap

**Physics.** Non-interacting particles in a 3D isotropic trap, $H=\sum_i[-\lambda\nabla_i^2+kr_i^2/2]$ with $\lambda=1/2$, so $E_0=3N\omega/2$ with $\omega=\sqrt k$.

**Demonstrates.** `HarmonicTrap`, `ExponentialTrial` (deliberately not the exact Gaussian ground state, so the local energy fluctuates and $\beta$ matters), and the `PairCorrelation` and `RadialDensity` observables. `QuarticTrap` and `GaussianTrial` swap in the same way.

Run with `uv run python examples/harmonic_trap.py [--quick]`.

```{literalinclude} ../examples/harmonic_trap.py
:language: python
```

## Two coupled oscillators with an exact trial wavefunction

**Physics.** Two 1D particles in a trap, coupled by a spring: $E_0=(1+\eta)/2$ with $\eta=\sqrt{1+2\gamma^2}$.

**Demonstrates.** A user-written pair potential added to `HarmonicTrap` with `+`, `PairGaussianTrial`, and a small user observable. `GaussianTrial * PairGaussianTrial` is the exact ground state, so the local energy has zero variance; the run is then repeated with a deliberately poor trial wavefunction, which still converges to $E_0$ but with statistical noise.

Run with `uv run python examples/coupled_oscillators.py [--quick]`.

```{literalinclude} ../examples/coupled_oscillators.py
:language: python
```

## Bosons in a 1D periodic potential

**Physics.** Non-interacting particles on a periodic line with $V=v_0\cos^2(kx)$, compared with the exact single-particle ground state from a plane-wave basis.

**Demonstrates.** How to write your own components: a one-body potential, a `TrialWavefunction` with derivatives, and an observable (a density profile). Periodicity is the user's responsibility for one-body terms: both the potential and the trial wavefunction are periodic in $L$.

Run with `uv run python examples/periodic_potential.py [--quick]`.

```{literalinclude} ../examples/periodic_potential.py
:language: python
```

## Two interacting rotors in a field

**Physics.** $H=B(\hat L_1^2+\hat L_2^2)+\alpha\cos\theta_1\cos\theta_2-u(\cos\theta_1+\cos\theta_2)$.

**Demonstrates.** `CouplingTensor` (a $zz$ coupling between two rotors) added to `ExternalField`, and `FieldAlignedRotorTrial`. The exact energy comes from diagonalising $H$ in a product basis.

Run with `uv run python examples/coupled_rotors.py [--quick]`.

```{literalinclude} ../examples/coupled_rotors.py
:language: python
```

## Dipolar rotors in a trap

**Physics.** Rotors moving in a plane, polarised by a field perpendicular to it, with dipole-dipole interactions and a short-range core. There is no exact reference.

**Demonstrates.** The built-in `HarmonicTrap`, `ExternalField` and `DipoleDipole`, a user-written pair term added with `+`, `GaussianTrial * FieldAlignedRotorTrial`, a custom initial configuration, and the `PairCorrelation` and `Polarization` observables. The stiff core makes the gradient-based extrapolated action unreliable, so it uses `PrimitiveAction`.

Run with `uv run python examples/trapped_dipoles.py [--quick]`.

```{literalinclude} ../examples/trapped_dipoles.py
:language: python
```

## Dipolar rotors on a triangular lattice

**Physics.** Rotors pinned on a 2D triangular lattice in a periodic supercell, interacting through the dipole-dipole energy summed over all periodic images, polarised by a field.

**Demonstrates.** A rotor-only `System`, `pigs.potentials.dipolar_coupling_tensor` (Ewald summation) and `CouplingTensor`, a `FieldAlignedRotorTrial` with a tilted axis, and a small observable that cannot be derived from block means of `Polarization` (the mean of a magnitude is not the magnitude of the mean).

Run with `uv run python examples/triangular_lattice.py [--quick]`.

```{literalinclude} ../examples/triangular_lattice.py
:language: python
```

## Dipolar rotors on a periodic chain

**Physics.** Rotors on a ring of spacing 1 with a perpendicular field. The image sum has a closed form with the Hurwitz zeta function.

**Demonstrates.** Building the tensor of a `CouplingTensor` by hand when the image sum is known in closed form, checked against a direct sum, with a rotor-only `System`.

Run with `uv run python examples/dipolar_chain.py [--quick]`.

```{literalinclude} ../examples/dipolar_chain.py
:language: python
```

## Rotors on a deformed lattice with a striped trial wavefunction

**Physics.** Dipolar rotors on rows of a lattice interpolating between the square and the triangular lattice, with a trial wavefunction that has a staggered in-plane order.

**Demonstrates.** Species labels on the `System` that a trial term receives as `species_p`, a custom rotor trial wavefunction with sphere derivatives verified by `pigs.testing.check_trial`, and a staggered-polarisation user observable.

Run with `uv run python examples/striped_lattice.py [--quick]`.

```{literalinclude} ../examples/striped_lattice.py
:language: python
```

## Excitation spectrum of a rotor fluid

**Physics.** $N$ rotors in a periodic box with a soft repulsion and an anisotropic short-range coupling, in the isotropic phase.

**Demonstrates.** `RotationalPairCorrelation`, `RotationalStructureFactor` and `pigs.analysis.feynman_spectrum`, with jackknife errors over groups of blocks and checks that the isotropy assumption holds (vanishing polarisation, ideal-gas nematic order).

Run with `uv run python examples/rotor_fluid_spectrum.py [--quick]`.

```{literalinclude} ../examples/rotor_fluid_spectrum.py
:language: python
```
