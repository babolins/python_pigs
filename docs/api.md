# API reference

Everything documented here is public API; anything else, in particular `pigs._kernels`, is
internal. The classes are all importable from the top-level `pigs` package, and are grouped
as in `pigs.__all__`. For the ideas behind them see the [user guide](user-guide/concepts.md).

## System and boundaries

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: System

.. autoclass:: Translation

.. autoclass:: LinearRotor

.. autoclass:: OpenBoundary

.. autoclass:: PeriodicBox

```

## Time grid, path and actions

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: TimeGrid

.. autoclass:: Path

.. autoclass:: PathView

.. autoclass:: PrimitiveAction

.. autoclass:: ExtrapolatedAction

```

## Moves

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: SingleBead

.. autoclass:: Bisection

.. autoclass:: RigidMove

.. autoclass:: MoveSchedule

.. autoclass:: MoveStats

```

```{eval-rst}
.. currentmodule:: pigs

.. autofunction:: pigs.moves.default_schedule

```

## Potentials

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: Potential

.. autoclass:: CustomPotential

.. autoclass:: HarmonicTrap

.. autoclass:: QuarticTrap

.. autoclass:: ExternalField

.. autoclass:: DipoleDipole

.. autoclass:: CouplingTensor

```

### Lattice sums

Ewald sums of the dipolar interaction over a lattice (`pigs.potentials.lattice_sums`),
which build the matrix of a `CouplingTensor` for a pinned periodic lattice.

```{eval-rst}
.. currentmodule:: pigs

.. autofunction:: pigs.potentials.lattice_sums.dipolar_lattice_sum

.. autofunction:: pigs.potentials.lattice_sums.dipolar_coupling_tensor

```

## Trial wavefunctions

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: TrialWavefunction

.. autoclass:: ConstantTrial

.. autoclass:: GaussianTrial

.. autoclass:: ExponentialTrial

.. autoclass:: PairGaussianTrial

.. autoclass:: FieldAlignedRotorTrial

.. autoclass:: CustomTrial

```

## Observables

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: Observable

.. autoclass:: ObservableBase

.. autoclass:: MixedEnergy

.. autoclass:: CenterPotential

.. autoclass:: PairCorrelation

.. autoclass:: RadialDensity

.. autoclass:: Polarization

.. autoclass:: OrientationHistogram

.. autoclass:: RotationalPairCorrelation

.. autoclass:: RotationalStructureFactor

```

## Simulation and results

```{eval-rst}
.. currentmodule:: pigs

.. autoclass:: Simulation

.. autoclass:: BlockResult

.. autoclass:: BlockAccumulator

```

## Random number generators

```{eval-rst}
.. currentmodule:: pigs

.. autofunction:: default_rng

.. autofunction:: spawn_rngs

.. autofunction:: as_generator

```

## Analysis

Pure NumPy error analysis of block results (`pigs.analysis`).

```{eval-rst}
.. currentmodule:: pigs

.. autofunction:: pigs.analysis.binning_analysis

.. autofunction:: pigs.analysis.integrated_autocorrelation_time

.. autofunction:: pigs.analysis.jackknife

.. autofunction:: pigs.analysis.combine_replicas

.. autofunction:: pigs.analysis.feynman_spectrum

```

## Testing helpers

Contract checkers for user-written potentials and trial wavefunctions (`pigs.testing`).

```{eval-rst}
.. currentmodule:: pigs

.. autofunction:: pigs.testing.check_potential

.. autofunction:: pigs.testing.check_trial

```
