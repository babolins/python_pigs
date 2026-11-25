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
