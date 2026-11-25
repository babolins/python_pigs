# Package layout

```
pyproject.toml
CMakeLists.txt            builds the C++ extension pigs._core (scikit-build-core, nanobind)
cpp/                     C++ engine sources (module.cpp: the nanobind module)
src/pigs/
  include/pigs/            C++ headers shipped with the package (version.h: PIGS_ABI_VERSION)
  __init__.py              public API re-exports (pigs.__all__)
  system.py                System: particles, species, DOF configuration
  path.py                  TimeGrid, Path (arrays), PathView (read-only view)
  boundary.py              OpenBoundary, PeriodicBox, and their compiled kernels
  rng.py                   default_rng, spawn_rngs, as_generator
  simulation.py            Simulation, BlockResult
  accumulators.py          BlockAccumulator: running block means of observables
  state.py                 get_state / set_state helpers, version tag, RNG state
  testing.py               check_potential, check_trial (contract checkers for users)
  _assembly.py             kernel assembly and pre-compilation checks for Simulation
  _validation.py           argument checks shared by the configuration classes
  dof/
    base.py                DegreeOfFreedom interface and the DOFKernels bundle
    translation.py         Translation
    linear_rotor.py        LinearRotor
    rotor_propagator.py    free-rotor propagator: table build and lookup
  action/
    base.py                Action interface and ActionKernels
    primitive.py           PrimitiveAction, and the coarse trapezoid shared by all actions
    extrapolated.py        ExtrapolatedAction (6th-order block weight)
  potentials/
    base.py                Potential, composition, CustomPotential
    library.py             built-in potentials
    kernels.py             energy-cache strategies and the delta / commit kernel factories
    lattice_sums.py        Ewald lattice sums (dipolar coupling tensors)
  trial/
    base.py                TrialWavefunction (Jastrow terms, composition), ConstantTrial, CustomTrial
    kernels.py             log_ratio and kinetic_local kernel factory
    library.py             built-in trial wavefunctions
  moves/
    base.py                Move interface, MoveState, MoveScratch, MoveStats, counters
    bisection.py           Bisection
    single_bead.py         SingleBead
    rigid.py               RigidMove
    schedule.py            MoveSchedule, the compiled sweep dispatcher, default_schedule
  observables/
    base.py                Observable protocol, ObservableBase
    energy.py              MixedEnergy, CenterPotential
    structure.py           PairCorrelation, RadialDensity
    orientation.py         Polarization, OrientationHistogram
    rotational.py          RotationalPairCorrelation (rotor channels of g(r))
    structure_factor.py    RotationalStructureFactor
    _harmonics.py          spherical harmonics and Clebsch-Gordan coefficients
  analysis/
    statistics.py          binning, autocorrelation time, jackknife, combining replicas
    spectrum.py            feynman_spectrum
  _kernels/
    geometry.py            rotations, sampling on the sphere, angles (atan2, safe acos)
tests/
  conftest.py              shared fixtures
  unit/                    fast tests, one file per module
  physics/                 regression tests against exact results (marked slow)
  helpers/                 statistical assertions, exact references, kernel harness
  test_docs_code.py        runs the python blocks of README.md and docs/
  test_examples.py         runs every example with --quick
examples/                  user-facing scripts, one system each
benchmarks/                performance comparisons and the deep-validation runner
docs/                      this documentation (Sphinx, MyST markdown)
```

## How the layers fit together

The top-level classes (`System`, `Simulation`, the potentials, trial functions and
observables) are plain Python objects that validate their input. `Simulation.__init__`
calls `_assembly.assemble`, which asks each component to build its compiled kernels in a
fixed order: DOF kernels, energy kernels, action kernels, trial kernels, each move's kernel,
and finally the schedule's `run_steps`, which closes over all of them (see
[Compilation](../how-it-works/compilation.md)). Components never import each other's
kernels directly. They receive them as arguments of a factory, which keeps the dependencies
one-way: `dof` and `action` know nothing of potentials, and potentials and trial functions
know nothing of moves.

Public API is whatever `pigs.__all__` and the `__all__` of the subpackages export;
everything with a leading underscore, including `pigs._kernels`, is internal.

## Test helpers

`tests/helpers/` holds code shared by the tests and is imported as `helpers`:

- `stats.py`: statistical assertions (z-tests with binning errors, binned $\chi^2$ and
  Kolmogorov-Smirnov tests, the Holm correction), each tested with a positive control;
- `reference.py`: exact reference solutions (see [Testing](testing.md));
- `harness.py`: builds a `Path` with compiled kernels without a `Simulation`, and
  `SharedSimulation`, a compiled simulation restored to its just-built state for each test;
- `physics.py`: potentials and trial terms that exist only for tests, and the shared
  physics systems;
- `allocations.py`, `replica_worker.py`, `sphere.py`: allocation counting, the process-pool
  worker of the concurrency tests, and independent sphere utilities.
