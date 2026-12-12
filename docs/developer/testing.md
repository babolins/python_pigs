# Testing

```bash
uv run pytest                  # everything
uv run pytest -m "not slow"    # the fast suite, which is what CI runs on every push
uv run pytest tests/unit/test_action.py -k extrapolated
```

The standalone C++ kernel unit tests (CTest) live in `cpp/tests/` and run in CI alongside the
lint/type checks:

```bash
uv run cmake -B build/cpp-tests -DPIGS_BUILD_CPP_TESTS=ON
cmake --build build/cpp-tests --target pigs_cpp_tests -j
ctest --test-dir build/cpp-tests --output-on-failure
```

Every change must also pass the other three checks that CI runs; see
[Conventions](conventions.md).

## The test-first loop

Work proceeds test first.

1. **Red.** Write the tests for the change, including its edge cases, and run them. Watch
   them fail *for the right reason*: a failing assertion about the behaviour, not a typo, and
   an import error only where the module does not exist yet.
2. **Green.** Write the minimum implementation that makes them pass.
3. **Refactor.** Clean up while the tests stay green, and run the whole fast suite before
   moving on.

A change is done when its tests pass, nothing that passed before fails, and the public
docstrings are accurate. A bug is fixed with a test that fails before the fix.

## Markers

There is one marker, `slow` (declared in `pyproject.toml`, and `--strict-markers` is on). It
marks the long-running tests: the physics regressions in `tests/physics`, the test that runs
the code in the documentation, and the test that runs the examples. A test without it
belongs to the *fast* suite, `pytest -m "not slow"`, which has to stay quick enough to run
before every commit. CI runs the fast suite on every push, and the slow one on pushes to
`main` and on demand.

## Statistical tests

Most physics tests are Monte Carlo tests, and four rules keep them both meaningful and
stable.

- **Fixed seeds.** Every stochastic test uses a fixed seed, so a run is deterministic and a
  failure means that the code changed, not that the luck did.
- **Strict thresholds.** The acceptance threshold is chosen *as if the seed were random*, at
  a per-assertion false-alarm rate $\alpha=10^{-4}$ ($|z|<3.9$). A test that makes many
  assertions applies a Holm-Bonferroni correction (`helpers.stats.holm`). Changing the seed
  or the random stream then almost never turns a correct implementation red.
- **Correlated samples are never treated as independent.** Errors come from independent
  replicas, from a binning analysis, or from configurations sampled more than five integrated
  autocorrelation times apart. A naive standard error of a Markov chain is too small, and
  a test built on it fails at random.
- **Each statistical helper has a positive control**: a deliberately wrong input that it must
  detect. A helper that cannot fail proves nothing.

The helpers are in `tests/helpers/stats.py`: `assert_mean_close` (a z-test with binning
errors), `assert_hist_matches` and `assert_counts_match` ($\chi^2$ tests that merge bins
until each expects at least 5 counts), `assert_same_distribution` (a two-sample
Kolmogorov-Smirnov or Welch test) and `holm`.

## Exact references

The reference solutions in `tests/helpers/reference.py` make most physics tests exact *at
finite $\tau$*: they describe the same discrete path distribution that `pigs` samples, so the
only allowed discrepancy is statistical and a sampling bug cannot hide behind a time-step
error.

| Reference | Exact for |
|---|---|
| Gaussian path covariance: for a harmonic potential, a Gaussian $\Psi_T$ and the primitive action, the discrete path density is a multivariate Gaussian with a known precision matrix | translations, primitive action, any $M$ and $\tau$ |
| One-dimensional transfer matrix on a grid: every action factorises over beads (the extrapolated block weight is a sum of three products), so marginals and the mixed energy are matrix products | 1D translations, and rotors in the $m=0$ sector, for both actions |
| Free-rotor correlations: $\langle P_l(u_s\cdot u_{s'})\rangle=e^{-Bl(l+1)\tau|s-s'|}$ | free rotors, any action |
| Exact diagonalisation in a Legendre ($m=0$) or a spherical-harmonic basis, or on a one-dimensional grid | continuum ground states ($\beta\to\infty$, $\tau\to0$): the dipole in a field, coupled rotors, the quartic oscillator |

The library is primarily validated against these exact references. Detailed-balance tests
check each move on a tiny system against an exact distribution, contract tests run the same
checks over every DOF, and `tests/golden/` cross-checks actions, estimators, and end-to-end
observables against stored reference data from the legacy Fortran `polarpigs` code (Layer 1
deterministic snapshots in the fast suite, Layer 3 statistical observables marked `slow`; see
`tests/golden/README.md`).

## Keeping the fast suite fast

Compilation is negligible in a production run but dominates the test suite, because CI runs
it on every push. The built-in components are precompiled; the time goes to Numba cfuncs for
`@njit` terms and to the C++ compiler for user C++ terms (seconds each, cached on disk for
the latter), not to sampling. So tests compile as few terms as possible.

- Build one setup per *distinct* configuration (DOF, cache strategy, action, system shape,
  potential and trial structure) and share it across the tests of a module with
  `functools.cache` or a module-scoped fixture.
- Share a compiled simulation by snapshot and restore: `helpers.harness.SharedSimulation`
  snapshots `get_state()` right after construction, and `fresh()` restores it (path, caches,
  counters, scales and generator, with an optional new seed), so tests do not depend on the
  order in which they run.
- Parameter values are runtime arguments, so vary them without recompiling (for move setups
  `setup.state._replace(trial_params=...)`; the plugins read parameters live).
- The engine does not own a path that must be rebuilt: start a test from a fresh path with
  the same compiled terms.
- Prefer hand-built paths to a `Simulation` for observables: write positions into the centre
  slice of a `Path` and measure. For an ideal gas the samples are exact and independent.
- A configuration that only repeats a code path that another test already compiles needs a
  reason to exist.

## Tests of the documentation and the examples

`tests/test_docs_code.py` runs the Python code in `README.md` and every page of `docs/`.
The convention for authors is:

- a fenced block whose info string is exactly `python` is **executed**; the blocks of one file
  run in order, in one shared namespace, so a later block may use names that an earlier one
  defined;
- a block fenced as `py` is shown but **not** run: use it for a fragment, pseudo-code, or a
  long production run;
- executed blocks must be short (a few seconds each, as the test is slow), and anything they
  write lands in a temporary directory.

`tests/test_examples.py` runs every `examples/*.py` with `--quick` and checks that the exit
code is zero. A new example only needs to accept `--quick` and finish in about half a minute
with it, compilation included.

Both tests are marked `slow`.
