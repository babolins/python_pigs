# Working in this repository

`pigs` is a Python/Numba library for Path Integral Ground State Monte Carlo. The design is
documented in `docs/` ("How it works"), and the working rules in the developer guide
(`docs/developer/`: layout, testing, conventions, benchmarks). Work test-first
(`docs/developer/testing.md`). Follow-up work is listed in README.md, "Roadmap and open
items".

## Before calling any change done

Run all five checks; they are what CI runs (.github/workflows/ci.yml):

```bash
uv run ruff check
uv run ruff format --check     # `uv run ruff format` to apply
uv run pyright
uv run pytest -m "not slow"
uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html
```

Fix failures rather than suppressing them. A `# noqa` or `# type: ignore` needs a reason
on the same line. Functions in `src/pigs` need annotated parameters and return types
(pyright only enforces the parameters).

## Notes

- Statistical tests use the helpers in `tests/helpers/stats.py` and the exact references
  in `tests/helpers/reference.py`; follow `docs/developer/testing.md` (fixed seeds,
  α = 1e-4, Holm correction, never treat correlated samples as independent).
- Code blocks fenced as ```python in README.md and `docs/` are executed by
  `tests/test_docs_code.py` (slow); fence fragments as ```py.
- The dev container's firewall blocks github.com, and there is no git remote: CI can only
  run after the user pushes from the host.

## Testing policy

We use TDD as a working loop (red → green → refactor), not as a mandate to
maximize test count. The goal is a small suite of tests that catch real bugs
and survive refactoring.

### Workflow
- New behavior: before writing test code, list the behaviors you intend to test
  (one line each) and wait for my approval.
- Bug fixes: always write a failing test that reproduces the bug first, then fix it.
- Refactor the tests too: after a feature is green, delete scaffolding tests that
  are now redundant with higher-level tests, and merge near-duplicates into a
  parametrized test. Report what you removed.
- Exploratory/spike code is exempt; once the design settles, rebuild it with tests.

### What a good test looks like here
- Tests go through public functions only. Never test underscore-prefixed helpers
  or internal call sequences.
- Prefer real collaborators. Mock only at boundaries: file I/O, time, environment.
  Never mock our own numerics.
- One behavior per test (multiple asserts are fine). The name states the behavior,
  e.g. `test_ho_energy_matches_exact_at_low_temperature`.
- Use `pytest.mark.parametrize` instead of copy-pasted tests.
- Do not write tests for array shapes, dtypes, dataclass fields, or other trivial
  facts unless that fact is the contract.
- Do not write tests to raise coverage. Coverage is a diagnostic, not a target.

### Physics/numerics tests (highest value; prefer these)
- Golden-master tests against the original Fortran, in three layers:
  1. Deterministic quantities (actions, estimators, acceptance probabilities)
     evaluated on stored path snapshots must match Fortran values to rtol≈1e-11.
     Compare physical quantities, not internal subroutine structure. These are fast.
  2. Moves take randomness via an injected `np.random.Generator`; test them with
     controlled draws or against exact distributions on small systems.
  3. End-to-end observables compared to stored Fortran mean ± error (z < 4,
     autocorrelation-corrected error bars). Mark `@pytest.mark.slow`.
  Where Python intentionally differs from Fortran, test against theory instead
  and document the deviation. Never loosen a tolerance to make a test pass.
- Exactly solvable limits: free particle, harmonic oscillator, classical/high-T limit.
- Invariants and symmetries: translation/rotation invariance, particle permutation
  symmetry, normalization.
- Convergence order (e.g. O(τ²) for the primitive approximation) and MC move
  correctness (detailed balance on small systems).
- Floats: use `np.testing.assert_allclose` with a deliberate `rtol`/`atol`, and
  comment on why that tolerance.
- Stochastic results: fix the seed via an injected `np.random.Generator` and assert
  within k standard errors (k≈4). No unseeded randomness in tests.

### Speed
- The default `pytest` run must stay fast. Mark anything taking more than ~1 s
  with `@pytest.mark.slow`; run slow tests via `pytest -m slow`.