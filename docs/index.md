# pigs

Path Integral Ground State (PIGS) Monte Carlo for particles with translational and
rotational degrees of freedom, with a C++ engine and a Python interface. Potentials and trial wavefunctions are built in, or
written in C++ or as Numba `@njit` functions.

```{toctree}
:maxdepth: 2
:caption: Getting started

getting-started
examples
```

```{toctree}
:maxdepth: 2
:caption: User guide

user-guide/concepts
user-guide/systems
user-guide/time-grid-and-actions
user-guide/moves
user-guide/potentials
user-guide/trial-wavefunctions
user-guide/observables
user-guide/running
user-guide/analysis
```

```{toctree}
:maxdepth: 2
:caption: How it works

how-it-works/method
how-it-works/actions
how-it-works/moves
how-it-works/energy-cache
how-it-works/architecture
how-it-works/random-numbers-and-concurrency
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```

```{toctree}
:maxdepth: 2
:caption: Development

developer/layout
developer/building
developer/testing
developer/conventions
developer/benchmarks
```
