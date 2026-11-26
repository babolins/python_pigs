# Getting started

## Installation

`pigs` needs Python 3.10 or newer. It depends on NumPy, Numba and SciPy, and building it needs a C++20 compiler and CMake. Clone the
repository, then install it (this builds the C++ engine) with [uv](https://docs.astral.sh/uv/) (recommended):

```bash
git clone <repository-url> python_pigs
cd python_pigs
uv sync                # creates .venv with pigs (editable) and the development tools
uv run python examples/single_dipole.py --quick
```

or with pip:

```bash
pip install -e .
```

Building these docs needs the `docs` dependency group:
`uv run --group docs sphinx-build -W --keep-going -q -b html docs docs/_build/html`.

The engine is compiled when you install. Built-in potentials and trial wavefunctions need
nothing more; your own `@njit` functions are compiled by Numba the first time a simulation
uses them (a few seconds), and your own C++ terms by the system compiler (cached on disk).

## A first simulation

The smallest problem with a known answer is a single linear rotor in a field,
$H = B\,\mathbf L^2 - u\cos\theta$, with $B = 1$ and $u = 2$ (energies in units of $B$).
The ground state has $m = 0$, so the exact energy follows from diagonalising $H$ in the
basis of Legendre functions $|l\rangle$ with $l = 0, 1, \dots$: the diagonal is
$B\,l(l+1)$ and the matrix element of $\cos\theta$ between $l$ and $l+1$ is
$(l+1)/\sqrt{(2l+1)(2l+3)}$.

```python
import numpy as np
import pigs
from pigs.analysis import binning_analysis

system = pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=1.0))

sim = pigs.Simulation(
    system,
    potential=pigs.ExternalField(strength=2.0),  # V = -2 cos(theta)
    trial=pigs.FieldAlignedRotorTrial(a=1.0),  # Psi_T = exp(cos(theta))
    grid=pigs.TimeGrid(beta=8.0, n_slices=257),
    observables=[pigs.MixedEnergy()],
    rng=pigs.default_rng(seed=1),
)

sim.equilibrate(200, tune=True)
blocks = list(sim.run(n_blocks=128, sweeps_per_block=10))  # tiny; see the text

energy = np.array([b.means["energy"] for b in blocks])  # (block, 3): V_c, T, E per particle
sizes, errors = binning_analysis(energy[:, 2])
print(f"E0 = {energy[:, 2].mean():.3f} +- {errors[-1]:.3f}")

l = np.arange(30)
off = -2.0 * (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
h = np.diag(l * (l + 1.0)) + np.diag(off, 1) + np.diag(off, -1)
print(f"exact = {np.linalg.eigvalsh(h)[0]:.3f}")
```

What the pieces are:

- {py:class}`pigs.System` says what the particles are: here one rotor with
  $B = \hbar^2/2I = 1$ and no translation. See [Systems](user-guide/systems.md).
- `potential` and `trial` are the physics: the potential $V$ and the trial wavefunction
  $\Psi_T$ that sits at the two ends of the imaginary-time path. A good $\Psi_T$ lowers
  the variance and the $\beta$ needed. See [Concepts](user-guide/concepts.md).
- {py:class}`pigs.TimeGrid` fixes the projection time $\beta = 8$ and the number of
  slices $M = 257$, so the time step is $\tau = \beta/(M-1) = 1/32$. The default action
  needs $(M-1)$ divisible by 8. See
  [Time grid and actions](user-guide/time-grid-and-actions.md).
- `observables` is what is measured once per sweep. {py:class}`pigs.MixedEnergy` gives
  the energy per particle.
- `rng` is the random number generator; the same seed gives the same chain. See
  [Running](user-guide/running.md).

`equilibrate(200, tune=True)` runs 200 sweeps without measuring and adjusts the step
sizes of the moves that have one. `run` is a generator: it yields one
{py:class}`pigs.BlockResult` per block of `sweeps_per_block` sweeps, holding the mean of
every observable over the block. `energy` has one row per block and three columns, the
potential at the centre slice $V_c$, the kinetic energy $T = E - V_c$ and the energy
$E$, each **per particle**. Multiply by $N$ for totals.

## What the output means

The printed energy is a Monte Carlo estimate with a statistical error bar, and it
approaches the exact ground-state energy as $\beta \to \infty$ and $\tau \to 0$. The error
bar comes from {py:func}`pigs.analysis.binning_analysis`, which accounts for the
correlation between successive blocks: `errors` is the error of the mean as a function of
the bin size `sizes`, and the value where it levels off is the estimate. This run is
deliberately tiny (128 blocks of 10 sweeps, a few seconds) so that it also serves as a
test of these docs: expect an error bar of a few hundredths, and an exact value within
about two of them. A real study uses thousands of blocks, checks that the binning curve
has levelled off, and repeats the run at larger $\beta$ and smaller $\tau$ to confirm that
the result has converged.

## Where to go next

- [Examples](examples.md) lists complete scripts, each compared with an exact result:
  `uv run python examples/<name>.py --quick` runs one in seconds.
- [Concepts](user-guide/concepts.md) explains units, the estimators and when results are
  exact. Read it before trusting numbers.
- [Systems](user-guide/systems.md), [Time grid and actions](user-guide/time-grid-and-actions.md),
  [Moves](user-guide/moves.md) and [Running](user-guide/running.md) cover the choices in
  the constructor above. [Potentials](user-guide/potentials.md),
  [Trial wavefunctions](user-guide/trial-wavefunctions.md) and
  [Observables](user-guide/observables.md) cover writing your own physics.
- The [API reference](api.md) lists every public class and function.
