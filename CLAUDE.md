# Working in this repository

`pigs` is a Python/Numba rewrite of a Fortran PIGS code. The design is in
ARCHITECTURE.md; the work proceeds step by step through IMPLEMENTATION_PLAN.md, test-first
(its §0.1); legacy findings (B1, N1, ...) refer to LEGACY_REVIEW.md. `legacy/` is
read-only reference code.

## Before calling any change done

Run all four checks; they are what CI runs (.github/workflows/ci.yml):

```bash
uv run ruff check
uv run ruff format --check     # `uv run ruff format` to apply
uv run pyright
uv run pytest -m "not slow"
```

Fix failures rather than suppressing them. A `# noqa` or `# type: ignore` needs a reason
on the same line. Functions in `src/pigs` need annotated parameters and return types
(pyright only enforces the parameters).

## Notes

- Statistical tests use the helpers in `tests/helpers/stats.py` and the exact references
  in `tests/helpers/reference.py`; follow IMPLEMENTATION_PLAN §0.2 (fixed seeds, α = 1e-4,
  Holm correction, never treat correlated samples as independent).
- The dev container's firewall blocks github.com, and there is no git remote: CI can only
  run after the user pushes from the host.
