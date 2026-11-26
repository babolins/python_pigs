# Benchmarks

The `benchmarks/` directory in the repository holds the scripts and notes that measure the
performance and the long-run correctness of `pigs`. They are not part of the test suite and
are not run by CI.

- **Engine against hand-written C** (`benchmarks/engine_vs_c`). The C++ engine's translation
  `Bisection` is timed against the same move written by hand in C, from the same equilibrated
  path, for a Numba pair term, a user C++ pair term (batched and scalar form) and a fused
  C++ module, at several system sizes and boundary conditions, plus a Lennard-Jones case and
  the plugin call alone. Repeat it whenever a hot path changes: the move or energy loops, the
  plugin machinery, a new term kind.

  ```bash
  uv run python benchmarks/engine_vs_c/driver.py            # about 2 minutes
  uv run python benchmarks/engine_vs_c/driver.py --quick    # about 30 seconds
  benchmarks/run_x86.sh                                     # on an x86 host: everything, to
                                                            # benchmarks/results/<host>-<date>.md
  uv run python benchmarks/sweep_overhead.py                # Python cost per sweep, small N
  ```

  `run_x86.sh` also times the batched user term with xsimd switched off
  (`PIGS_CXXFLAGS=-DPIGS_NO_SIMD`) and microbenchmarks `vmath.h` against libm. The FMA
  question (`-ffp-contract=off` in `_core`, option `PIGS_FMA`) is answered in
  `benchmarks/README.md`.
- **Deep validation** (`benchmarks/deep_validation.py`). It reruns the exact comparisons of
  a physics test module with fresh seeds and many more sweeps, and reports the $z$-score of
  every compared component, pooled over seeds. It is for the long campaigns that do not fit
  in CI.
- **Speed against the reference Fortran implementation**
  (`benchmarks/README.md`). A comparison at equal numbers of Monte Carlo steps, measured
  before the C++ engine.

Benchmarks need a quiet machine: run one timed process at a time, and compare ratios from one
interleaved run, not absolute times between sessions.
