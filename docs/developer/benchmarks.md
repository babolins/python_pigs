# Benchmarks

The `benchmarks/` directory in the repository holds the scripts and notes that measure the
performance and the long-run correctness of `pigs`. They are not part of the test suite and
are not run by CI.

- **Numba against hand-written C** (`benchmarks/numba_vs_c`). The compiled translation
  `Bisection` is timed against the same move written by hand in C, from the same
  equilibrated path, at several system sizes and boundary conditions. Numba restricts what
  user code can contain and needs manual tuning (see
  [Compilation](../how-it-works/compilation.md)), so this comparison is repeated whenever a
  hot path changes: new moves, the rotor DOF, pair trial terms or many-body potentials. If
  the gap grows or the tuning becomes a burden, the architecture can be revisited, for
  example with a C or C++ core for the move and energy loop.
- **Deep validation** (`benchmarks/deep_validation.py`). It reruns the exact comparisons of
  a physics test module with fresh seeds and many more sweeps, and reports the $z$-score of
  every compared component, pooled over seeds. It is for the long campaigns that do not fit
  in CI.
- **Speed against the reference Fortran implementation**
  (`benchmarks/README.md`). A comparison at equal numbers of Monte Carlo steps.

Benchmarks need a quiet machine: run one timed process at a time, and compare ratios from one
interleaved run, not absolute times between sessions.
