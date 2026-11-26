# Moves

The Monte Carlo update of a PIGS path is made of **moves**. Each move proposes a change
to the path of one particle in one degree of freedom (DOF), and accepts it with the
Metropolis probability. Every move is written once and works for translation and
rotation alike: a move names its DOF, and the DOF supplies the geometry.

## The moves

{py:class}`pigs.SingleBead`
: Moves one bead of one particle by a small random step. A local update, mainly useful
  for testing and as a reference; bisection is far more efficient.

{py:class}`pigs.Bisection`
: Multilevel bisection with early rejection. It picks a particle and a segment of
  $2^L$ links (`levels` $=L$), keeps its two end beads and rebuilds the interior by
  sampling the exact free-particle bridge, one level at a time. After each level the
  partial change is tested, so a bad proposal is rejected early at low cost. When the
  segment contains slice 0 or the last slice, those end beads are moved first (stage 0),
  with the trial wavefunction in the acceptance.

{py:class}`pigs.RigidMove`
: Applies one shift (translation) or rotation (rotor) to every bead of a particle's
  worldline. It leaves every link unchanged, so only the potential and the trial
  wavefunction decide, and it costs $O(NM)$ per attempt. It moves collective modes that
  local moves cross slowly (a whole worldline across a barrier, the global orientation
  of a rotor), and it is the only move that can move a particle with a zero kinetic
  constant.

Each takes a `dof` (`"translation"` or `"rotation"`), a `scale` and an optional `name`.
The meaning of `scale` differs:

- `Bisection.scale` multiplies the natural widths of the free-particle bridge. The
  default 1 samples the exact bridge and is the efficient choice. Smaller values keep
  the chain exact but mix very badly, larger ones collapse the acceptance. So it is not
  tuned, and the size of a bisection move is set by `levels`.
- `SingleBead.scale` multiplies the natural single-link width $\sqrt{\lambda\tau}$ (or
  $\sqrt{B\tau}$ for rotors).
- `RigidMove.scale` is an **absolute** width: a length for translation, an angle in
  radians for rotation, independent of $\tau$.

Move names default to `"Bisection(translation)"` and so on and must be unique within a
schedule; give a second move of the same kind and DOF a `name=`.

## Choosing levels

A bisection segment spans $2^L\tau$ of imaginary time. The wider the segment, the larger
the change proposed and the lower the acceptance, because the potential sees more of the
change at once. The number of levels should therefore depend on $\tau$ and on the
potential: with a small $\tau$ three or four levels are accepted most of the time; at
a large $\tau$ the same levels can be accepted only about 15% of the time (an
oscillator in 3D at $\tau = 0.125$ with three levels), and two levels do much better.
Practical rules:

- Start from the default (three levels, or fewer if the grid is short) and read the
  acceptance in `move_stats`. Aim for tens of percent overall; the per-stage numbers show
  at which level proposals die.
- If `equilibrate(..., tune=True)` warns that a bisection was accepted less than 10% of
  the time, use fewer `levels`.
- `levels` needs $M-1 \ge 2^L$.
- With periodic boundaries the width of the bridge must stay small against the box
  (`Simulation` warns beyond a quarter of the smallest length); see [Systems](systems.md).

## Move schedules

{py:class}`pigs.MoveSchedule` holds `(move, weight)` pairs. The weights are relative
selection probabilities (a weight of 0 means never), and `steps_per_sweep` is the number
of attempts per sweep.

```python
import pigs

moves = pigs.MoveSchedule(
    [
        (pigs.Bisection("translation", levels=3), 1.0),  # (move, relative weight)
        (pigs.Bisection("rotation", levels=3), 1.0),
        (pigs.RigidMove("translation", scale=0.2), 0.05),  # scale: absolute length
        (pigs.RigidMove("rotation", scale=0.3), 0.05),  # scale: absolute angle
    ],
    steps_per_sweep=None,  # None: automatic
)
```

A move's DOF must be present in the system. A DOF without any move in the schedule is
frozen (see [Systems](systems.md)).

### The default schedule

If you pass no `moves`, the simulation uses {py:func}`pigs.moves.default_schedule`: for
each DOF present, a `Bisection` with `levels = min(3, grid.max_level)` at weight 1, and
a `RigidMove` at weight $(2^L-1)/(9M)$, which gives rigid moves about 10% of the work
(an attempt costs $M$ bead updates against $2^L-1$ for a bisection). Move scales keep
their defaults and are meant to be tuned. This is a starting point, not a tuned choice.
Where the potential is nearly flat (free particles, weak fields), the rigid move is
accepted at any scale and tuning warns that its scale reached the upper bound. That is
harmless.

## Sweeps

A **sweep** is `steps_per_sweep` move attempts, run in one call into the C++ engine. With
`steps_per_sweep=None` the number is chosen so that every bead of every particle of every
DOF is proposed about once: each move reports how many of its attempts would cover all
(particle, bead) pairs of its DOF (for bisection $NM/(2^L-1)$, since an attempt proposes
$2^L-1$ interior beads; for a rigid move $N$), and the schedule takes the largest
resulting number of steps over the DOFs present, so the least-covered DOF is covered about
once and the others at least once.

```python
grid = pigs.TimeGrid(beta=8.0, n_slices=257)
system = pigs.System(n_particles=10, rotation=pigs.LinearRotor(B=1.0))
schedule = pigs.moves.default_schedule(system, grid)
print(schedule.names, schedule.resolve_steps_per_sweep(system.n_particles, grid))
```

The value actually used is `Simulation.steps_per_sweep`. Set `steps_per_sweep` explicitly
to decouple the cost of a sweep from the system size or to match a different mix. A sweep
is also the unit of measurement: observables are measured once per sweep, so the
correlation between samples depends on how much a sweep moves the path.

After every `check_interval` sweeps the simulation also recomputes its cached energies
(see [Running](running.md)).

## Step-size tuning

```py
sim.equilibrate(2000, tune=True)
```

adjusts the `scale` of every tuned move (`SingleBead` and `RigidMove`; not `Bisection`)
towards an acceptance of 0.5 (`target_acceptance`). The sweeps are split into up to 20
rounds. After each, a move with attempts in that round updates

$$
\text{scale} \leftarrow \operatorname{clip}\big(\text{scale}\,e^{a-a_\text{target}},\
s_0/100,\ 100\,s_0\big),
$$

with $a$ its acceptance in the round and $s_0$ the scale when `equilibrate` was called.
The scales are then **frozen**: they never change during production, because adapting
the step size while sampling would break detailed balance. Only another
`equilibrate(tune=True)` changes them, and `Simulation.scales` shows the current values.

Caveats:

- Tuning aims at an acceptance, not at the best decorrelation. An acceptance of 0.5 is a
  sensible default for local moves; for a rigid move in a flat potential it only says
  the scale is not limiting.
- A move whose scale ends at a bound with an acceptance on the wrong side of the target
  gets a `UserWarning`. It means the starting scale was off by more than a factor 100, or
  the move is not controlled by its scale. Fix the start, do not ignore it.
- Tuning runs while the path is still relaxing, in at most 20 rounds, so give it enough
  sweeps for each round to collect a meaningful acceptance. Tune again after you change
  parameters substantially.
- Bisection is never tuned. A poor bisection acceptance is cured by `levels`.
- `equilibrate` also zeroes the move counters, so statistics describe production only.

## Acceptance statistics

`Simulation.move_stats` and every `BlockResult.move_stats` map a move name to a plain
dict (the same data as {py:class}`pigs.MoveStats`):

```py
{
    "name": "Bisection(translation)",
    "attempts": ...,
    "accepts": ...,
    "negative_weights": ...,
    "coarse_dominated": ...,
    "acceptance": ...,
    "stage_attempts": [...],
    "stage_accepts": [...],
}
```

The counters are cumulative since construction or the last `equilibrate`, not per block.

- `acceptance` is `accepts / attempts`.
- `negative_weights` counts proposals rejected because the extrapolated action's weight
  was negative; see [Time grid and actions](time-grid-and-actions.md).
- `coarse_dominated` counts accepted proposals that the extrapolated action
  weighted mostly through its coarse term: a sign of a potential too steep for that action
  (see [Time grid and actions](time-grid-and-actions.md)).
- For a bisection with $L$ levels there are $L+1$ stages. Stage 0 is the move of the path
  ends and counts only the attempts whose segment contains an end; stage $l\ge2$
  attempts exactly the proposals that passed the previous stage (`stage_attempts[l] ==
  stage_accepts[l-1]`), stage 1 attempts all those that did not fail at stage 0, and the
  last stage's acceptances are the move's `accepts`. A falling per-stage acceptance shows which level
  is too ambitious.
- `SingleBead` and `RigidMove` have no stages (empty lists).

`MoveStats` can be rebuilt from a dict with `MoveStats.from_dict`, which is exact for
counts of any size.
