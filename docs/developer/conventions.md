# Conventions

## The five checks

Every change has to pass the checks that CI runs (`.github/workflows/ci.yml`); their
configuration is in `pyproject.toml`.

```bash
uv run ruff check              # lint (`--fix` applies the safe fixes)
uv run ruff format --check     # formatting (`uv run ruff format` applies it)
uv run pyright                 # type check: src, tests and examples
uv run pytest -m "not slow"    # the fast tests
uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html   # the docs
```

Fix failures; do not suppress them. CI runs the tests on Python 3.10, 3.12 and 3.14, so the
code has to be valid on the oldest supported version (`requires-python = ">=3.10"`). Lines
are at most 100 columns.

## Annotations

Every function in `src/pigs` has annotated parameters and an annotated return type. Pyright
enforces the parameters in `src`; the return types are a convention that review enforces.
Tests and examples need not be annotated (but examples annotate their function signatures
because pyright checks them).

A `# noqa` or `# type: ignore` comment must give its reason on the same line, for example
`# noqa: B027 (default: no constraints)`. Pyright is configured to report a `type: ignore`
that is no longer needed.

## Docstrings

Docstrings are in NumPy style, and they are the source of the [API reference](../api.md):
Sphinx autodoc reads them through `napoleon`, so they have to render. In particular:

- write code in double backticks (two on each side), not single ones, which render as
  emphasis in reStructuredText;
- keep the section headings `Parameters`, `Returns`, `Raises`, `Notes`, each underlined with
  dashes, and leave a blank line before and after each list or code block;
- describe the physical meaning and the units of every parameter, state what is validated and
  which exception is raised for what (`ValueError` for a bad value, `TypeError` for a bad
  type);
- document an attribute with a `#:` comment above it, or in an `Attributes` section;
- a public docstring says what the code does today. It does not refer to design documents,
  steps of a plan or issue numbers.

Build the documentation with warnings as errors before submitting a change to a docstring:

```bash
uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html
```

## Hot-path code

- The hot path is C++ (`cpp/`, `src/pigs/include/pigs/`). Numba is only for user `@njit` terms,
  never with `cache=True` (see [Architecture](../how-it-works/architecture.md)).
- A kernel does not allocate: it takes caller-owned scratch buffers. Acceptance tests compare in log space against `rng.random()`, which is in
  $[0,1)$, and counters are `int64`.
- No mutable module-level state: everything belongs to a `Simulation`. What is shared is
  immutable, or built under a lock.
- Values that a user may scan are live parameters (`params`), read at call time, never
  compiled-in constants.

## Extending the library

- **A new move** needs detailed-balance tests (`tests/unit/test_moves_detailed_balance.py`)
  that compare the sampled distribution with an exact one on a small system. It is written
  once against the DOF kernels of the C++ engine (`cpp/moves.h` is generic over the DOF) and
  must work with every DOF.
- **A new DOF** is a C++ class with the kernels listed in `DegreeOfFreedom`
  (`pigs/dof/base.py`) that satisfies its three contracts, which have shared tests
  (`tests/unit/test_dof_contracts.py`), plus a Python configuration class and an entry in
  `pigs._cpp`. Every move then works with it.
- **A new action** is a C++ class (`cpp/action.h`) with a Python `Action` configuration class
  (`pigs/action/base.py`) that states its requirement on the number of slices in `validate`,
  and an entry in `pigs._cpp`.
- **A new built-in potential, trial or observable** validates its configuration against the
  system with the helpers in `pigs._validation`, follows the signatures of the existing ones,
  is exported in the `__all__` of its subpackage and of `pigs`, and has a test that passes
  `pigs.testing.check_potential` or `check_trial`. Optional parameters need a physical use;
  there are no options without one.
- **A new example** follows the layout of the existing ones in `examples/`: a module docstring
  with the Hamiltonian, the units and how to run it, module-level parameters, a
  `main(quick: bool)` and a `--quick` flag.

## Units and naming

- $\hbar=1$ and every other unit is the user's: lengths, energies and masses only need to be
  consistent. `lam` is $\hbar^2/2m$ (the kinetic constant of translation), `B` is
  $\hbar^2/2I$ (that of a rotor), and `beta` is in inverse energy.
- Imaginary time: `beta` is the total length of the path, `n_slices` is $M$ (always odd),
  `tau` is $\beta/(M-1)$, and slices are numbered from 0 to $M-1$ with the centre at
  $(M-1)/2$.
- Positions are `x` with shape `(M, N, d)`, orientations `u` with shape `(M, N, 3)` (a trailing
  dimension of 0 for an absent DOF), `p` is a particle, `s` a slice, `k` a bisection level.
- Names are `snake_case` for functions and variables, and `CamelCase` for classes. A
  quantity with a conventional symbol keeps it, even when it is a capital letter in a function
  that is otherwise `snake_case` (`B`, `L`, `M`, `N`); ruff's `E741` is disabled for `l`, which
  is the angular momentum quantum number.
- A name with a leading underscore is internal, and a module with one (`_core`, `_assembly`)
  is not part of the API.
