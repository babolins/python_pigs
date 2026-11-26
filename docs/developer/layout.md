# Package layout

```
pyproject.toml
CMakeLists.txt            builds the C++ extension pigs._core (scikit-build-core, nanobind)
cpp/                       the C++ engine (pigs._core), header-only logic plus nanobind bindings:
  engine.h                 Schedule: weighted moves and the sweep dispatch
  moves.h                  SingleBead, Bisection, RigidMove, generic over the DOF
  translation.h            Translation DOF       linear_rotor.h, rotor_propagator.*  LinearRotor DOF
  action.h                 PrimitiveAction, ExtrapolatedAction
  energy.h                 energy cache over physics plugins    trial.h  trial wavefunction
  boundary.h, geometry.h, rng.h   minimum image, rotations, NumPy bit generator
  bind_*.cpp, py_*.h, bindings.h, module.cpp   nanobind bindings (Engine and its components)
src/pigs/
  include/pigs/            C++ headers shipped with the package, for run-time compiled terms:
                           abi.h (plugin ABI), version.h (PIGS_ABI_VERSION), plugin.h,
                           potential.h, trial.h (term API), builtins.h (built-in terms),
                           boundary.h, vmath.h (SIMD math)
  __init__.py              public API re-exports (pigs.__all__)
  system.py                System: particles, species, DOF configuration
  path.py                  TimeGrid, Path (arrays), PathView (read-only view)
  boundary.py              OpenBoundary, PeriodicBox, and their Numba kernels (for @njit terms)
  rng.py                   default_rng, spawn_rngs, as_generator
  simulation.py            Simulation, BlockResult
  accumulators.py          BlockAccumulator: running block means of observables
  state.py                 get_state / set_state helpers, version tag, RNG state
  testing.py               check_potential, check_trial (contract checkers for users)
  _params.py               ownership of params; CppParams (named params of C++ terms)
  _cxx.py                  run-time compiler and cache for user C++ terms; ctypes mirror of abi.h
  _plugins.py              energy/trial plugins: Numba cfuncs, built-in and user C++ terms
  _cfunc_params.py         params of a Numba cfunc plugin (a double** context)
  _errmodel.py             numpy error model for the user's @njit functions
  _cpp.py                  builds the C++ Engine and its components from pigs objects
  _assembly.py             C++ engine assembly and pre-compilation checks for Simulation
  _validation.py           argument checks shared by the configuration classes
  dof/
    base.py                DegreeOfFreedom interface (configuration for the C++ DOF kernels)
    translation.py         Translation
    linear_rotor.py        LinearRotor
  action/
    base.py                Action interface (configuration for the C++ actions)
    primitive.py           PrimitiveAction
    extrapolated.py        ExtrapolatedAction (6th-order block weight)
  potentials/
    base.py                Potential, composition, CustomPotential
    library.py             built-in potentials (C++ terms, constructors and validation)
    kernels.py             energy-cache arrays and the Numba per-bead energy kernels (@njit terms)
    lattice_sums.py        Ewald lattice sums (dipolar coupling tensors)
  trial/
    base.py                TrialWavefunction (Jastrow terms, composition), ConstantTrial, CustomTrial
    kernels.py             Numba log_ratio and derivs kernels (@njit terms)
    library.py             built-in trial wavefunctions (C++ terms)
  moves/
    base.py                Move interface, MoveStats, counters
    bisection.py           Bisection
    single_bead.py         SingleBead
    rigid.py               RigidMove
    schedule.py            MoveSchedule, default_schedule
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
tests/
  conftest.py              shared fixtures
  unit/                    fast tests, one file per module
  physics/                 regression tests against exact results (marked slow)
  helpers/                 statistical assertions, exact references, engine harness, shared setups
  test_docs_code.py        runs the python blocks of README.md and docs/
  test_examples.py         runs every example with --quick
examples/                  user-facing scripts, one system each
benchmarks/                engine_vs_c/ (engine against hand-written C), sweep_overhead.py,
                           baseline.py, deep_validation.py, run_x86.sh
docs/                      this documentation (Sphinx, MyST markdown)
```

## How the layers fit together

The top-level classes (`System`, `Simulation`, the potentials, trial functions and
observables) are plain Python objects that validate their input. `Simulation.__init__`
calls `_assembly.assemble`, which builds the C++ `Engine` (`pigs._cpp.build_engine`): the
DOF, action, energy and trial objects, then the moves and the schedule, all owned by the
engine (see [Architecture](../how-it-works/architecture.md)). The Python classes only
configure; the physics of DOFs, actions and moves is in `cpp/`. The dependencies are
one-way: `dof` and `action` know nothing of potentials, and potentials and trial functions
know nothing of moves. Potentials and trials reach the engine as plugins
(`_plugins.py`, ABI in `abi.h`).

Public API is whatever `pigs.__all__` and the `__all__` of the subpackages export;
everything with a leading underscore, including `pigs._core`, is internal.

## Test helpers

`tests/helpers/` holds code shared by the tests and is imported as `helpers`:

- `stats.py`: statistical assertions (z-tests with binning errors, binned $\chi^2$ and
  Kolmogorov-Smirnov tests, the Holm correction), each tested with a positive control;
- `reference.py`: exact reference solutions (see [Testing](testing.md));
- `harness.py`: builds a `Path` and the C++ components or a one-move engine without a
  `Simulation`, and `SharedSimulation`, a simulation restored to its just-built state for
  each test;
- `physics.py`: potentials and trial terms that exist only for tests, and the shared
  physics systems;
- `replica_worker.py`, `sphere.py`: the process-pool worker of the concurrency tests, and
  independent sphere utilities.
