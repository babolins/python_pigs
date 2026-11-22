# Legacy PolarPIGS: How It Works, Design Choices, and Review

This document describes the Fortran code in [legacy/](legacy/), the starting point for the
Python re-implementation. It covers what the code computes, how it is structured, which
design choices are worth keeping, and which defects should not be carried forward.

**How this review was done.** I read the whole core and every problem definition, along with
the Python and shell tooling and the `feynman_spectrum` post-processor. I then compiled the
core against each of the 12 problem files with `gfortran`/`h5fc`. CMake could not be used
(see T7), so the files were compiled directly. I did not run any simulations, so none of the
findings below are confirmed by a run.

Severity labels used in §7: **High** means results can be silently wrong. **Medium** means
results are wrong in specific situations, or a diagnostic is wrong. **Low** means an edge
case, a cosmetic problem, or a trap that would matter only if the code were reused.

---

## 1. What the code computes

The code runs Path Integral Ground State (PIGS) Monte Carlo for $N$ particles. Each particle
has two degrees of freedom (DOF):

- a **translational** DOF $\mathbf r_i \in \mathbb R^d$, with $d \le 10$;
- a **linear-rotor orientation** $\hat n_i \in S^2$, stored as a unit 3-vector.

The Hamiltonian, in atomic units, is

$$
H=\sum_i\big[-\lambda\nabla_i^2 + B\,\mathbf L_i^2\big]
 +\sum_i V_\text{ext}(\mathbf r_i,\hat n_i;i)
 +\sum_{i<j}V_\text{int}(\mathbf r_i,\hat n_i,\mathbf r_j,\hat n_j;i,j),
$$

with $\lambda=\hbar^2/2m$ (`lambda`) and $B=\hbar^2/2I$ (`brot`). There is a single $\lambda$
and a single $B$ for all particles, so only one species is supported.

**Particles are distinguishable: there is no permutation sampling.** For bosons this is
valid for ground-state properties. The bosonic ground state is nodeless and is also the
ground state of the distinguishable-particle problem. Projecting any non-negative trial
function $\Psi_T$ that overlaps it converges to the right state.

As an option, the first `cutp` particles can have a **broken (cut) path** at the centre time
slice. This samples off-diagonal (reduced) density matrices; see §4.6 and §8.

---

## 2. Repository inventory

| File | Role |
|---|---|
| [main.f90](legacy/main.f90) | Program entry point. Also holds the `parameters` module (the `&PARAMS` namelist), input validation, initialisation, the equilibration and production loops, and HDF5 setup. |
| [data_structures.f90](legacy/data_structures.f90) | Defines the `simulation` type (paths, shadow paths, potential caches) and the `statistics` type (acceptance counters). |
| [sampling.f90](legacy/sampling.f90) | All Monte Carlo moves: bead, multilevel bisection and rigid, each in rotation and translation versions and in normal and cut versions (12 routines), plus helpers. 1845 lines. |
| [greens_function.f90](legacy/greens_function.f90) | Free-particle and free-rotor propagators (the rotor one as a lookup table), and the 2nd- and 6th-order potential actions. |
| [potential.f90](legacy/potential.f90) | Incremental ($\Delta V$) and full potential evaluation, including the cut-slice variants. |
| [utilities.f90](legacy/utilities.f90) | Minimum-image distance, rotation matrix and quaternion rotation, random axis and angle sampling, renormalisation of orientations. |
| [mersenne_twister.f90](legacy/mersenne_twister.f90) | Third-party MT19937 (NCEP 2005 adaptation), compiled with `-fdefault-real-8`. |
| [hdf5_utils.f90](legacy/hdf5_utils.f90) | Thin wrapper for chunked, append-one-row-per-block HDF5 datasets. |
| [input_output.f90](legacy/input_output.f90) | Log file and status line. |
| [constants.f90](legacy/constants.f90) | Defines `pi`. |
| `*.f90` problem files | Each defines a `problem_definition` module (§5.2). Exactly one is compiled in, selected with `-DPROBLEM=`. |
| [tests.f90](legacy/tests.f90) | A manual smoke-test program, not an automated test (T5). |
| [pptypes.py](legacy/pptypes.py), `polarpigs_sub.py.in`, `polarpigs_range.py.in` | Python 2.7 tools that turn JSON input into a namelist and submit jobs to SGE. |
| `polarpigs.sh.in`, `polarpigs_mpi.sh.in`, `setup_project.sh.in` | SGE job scripts and the project scaffold. |
| [polarpigs_analysis.py](legacy/polarpigs_analysis.py) | Loads HDF5 results across replicas and parameter sweeps, with binning and correlation helpers. |
| [feynman_spectrum/](legacy/feynman_spectrum/) | Stand-alone post-processor: rotationally resolved $g(r)$, then Bessel transform, then a Feynman (Bijl–Feynman) excitation spectrum. Uses GSL for Clebsch–Gordan coefficients and LAPACK. |
| `polarpigs.tar.gz` | An older snapshot of the same sources (redundant). |

### Problem definitions: status

The problem interface changed during development, and only some files were updated. I
compiled the core against every problem file to check which still work:

| Problem file | Compiles with current core | Physics |
|---|---|---|
| `problem_template` | yes | Empty template |
| `free_rotors` | yes | No potential (sampling test) |
| `single_dipole` | yes | $-u\cos\theta$ field, $\Psi_T=e^{a\cos\theta}$ |
| `int_rigid_rotors` | yes | 2 rotors, $\alpha\cos\theta_1\cos\theta_2$, OBDM histogram |
| `iso_harmonic_oscillator` | yes | 3D harmonic trap, $\Psi_T=e^{-a r}$ |
| `int_1d_harmonic_oscillators` | yes | 2 coupled 1D oscillators, exact pair $\Psi_T$, OBDM |
| `quartic_oscillator` | yes | $k\sum x^4$ |
| `triangular_lattice` | **no**: `ln_trial_wf` still has the old signature | Pinned 2D triangular lattice of dipoles; lattice sums precomputed into a tensor `smat` |
| `polarized_trapped_dipoles` | **no**: old interface throughout | 2D trapped dipoles |
| `periodic_potential` | **no**: old interface | |
| `lattice_model_1d` | **no**: old interface | |
| `deformed_square_lattice` | **no**: old interface | |

The old interface also had different *semantics*. Its `ln_trial_wf` returned $\ln\Psi_T$
itself, whereas the current core expects the log *ratio* of new to old. Porting a stale file
therefore requires changing what the function computes, not just updating its signature.

---

## 3. Build, configuration and run workflow

### 3.1 Build

- CMake selects the physics at configure time: `cmake .. -DPROBLEM=<file>.f90`. The result
  is one executable per problem.
- Three compile-time switches change the algorithm:
  - `-DWITH_2ND_ORDER` (macro `SECOND_ORDER`): use the primitive 2nd-order action everywhere
    instead of the 6th-order one.
  - `-DWITH_BEAD_MOVE` (`BEADMOVE`): use only single-bead moves, with no bisection and no
    rigid moves.
  - `-DWITH_MPI` (`MPI`): run independent replicas, one per MPI rank. There is no
    communication between ranks; MPI is used only as a launcher.

### 3.2 Input pipeline

```
input.json ──pptypes.inputFile()──► name_rank.input   (Fortran namelist file)
                                      &PARAMS   … core keys (list in pptypes.coreParams)
                                      &PROBVARS … every other key (problem-specific)
```

`main` reads `&PARAMS`. The problem's `init_problem` reopens the same file and reads
`&PROBVARS`. The JSON keys `jobs` and `tau` are used only by the submission scripts.

Core parameters:

| Key | Meaning | Default |
|---|---|---|
| `beta` | Total projection time $\beta$ | (required) |
| `nslice` | Number of beads $M$. Time step $\tau=\beta/(M-1)$. | (required) |
| `np`, `ndims` | Number of particles $N$ and spatial dimension $d$ | –, 3 |
| `lambda`, `brot` | $\hbar^2/2m$ and $\hbar^2/2I$ | (required) |
| `bilevel` | Number of bisection levels $L$; segments are $2^L$ links long | 3 |
| `nequi` | Equilibration sweeps | (required) |
| `nouter`, `nmoves` | Production blocks, and sweeps per block | (required) |
| `periodic`, `side(:)` | Periodic boundary conditions and box lengths | – |
| `t_fac`, `r_fac` | Multipliers on the proposal widths | 1, 1 |
| `prot_move` | Probability that a step moves rotations rather than translations | 0.5 |
| `r_only`, `t_only` | Freeze one of the two DOF | F, F |
| `cutp` | Number of cut particles (particles `1..cutp`); $\le 0$ means none | −1 |
| `conf_file` | Optional initial configuration: one classical configuration, copied to every slice | – |
| `seed` | Random seed; 0 means derive it from the clock | 0 |
| `check_freq` | How often (in sweeps) to renormalise orientations and recompute the potential | 500 |
| `diagnostics` | Also write the rotor propagator table and an echo of the input | F |
| `name`, `rank` | Prefix and run number used in output file names | – |

Constraints checked in `main`:

- $M$ must be odd. With the 6th-order action, $(M-1)/2$ must also be divisible by 4.
- $M \ge 2^L+1$. With a cut path, $M/2+1 \ge 2^L+1$.
- `polarpigs_range`'s `correctSliceNumber` rounds a requested $M$ up so that it meets these
  constraints.

### 3.3 Running

The command line is `polarpigs <param_file> [out_dir [array_index]]`.

- `rank += array_index`.
- Output files share the prefix `out_dir/<name>_<rank:010d>.<mpi_pid:03d>.`
- `polarpigs_sub` submits an SGE array job (`qsub -t 1-jobs`). Each task runs on scratch
  space and then moves its files into `./results`.
- `polarpigs_range` writes one input file per point of a parameter sweep. Their ranks are
  spaced by `step`, normally 1000, so rank = 1000·point + task. It chains the resulting
  arrays together with `-hold_jid`.

### 3.4 Outputs

| File / dataset | Contents |
|---|---|
| `*.h5` `energy_per_particle` (3 × nouter) | Block averages of $(V, T, E)/N$ (§4.7) |
| `*.h5` `rot_confs`, `trans_confs` (· × N × nouter) | A *snapshot* of the centre slice at the end of each block (not an average) |
| `*.h5` `rot_cut`, `trans_cut` | The same snapshot for the cut beads |
| `*.h5` `rot_path`, `trans_path` (· × N × M) | The whole path, overwritten every 10 blocks |
| `*.h5` problem datasets | Block averages, for example `gofr`, `cos_th`, `polarization`, `obdm_bins` |
| `*.log` | Timestamped log of warnings and events |
| `*.accr.txt` | Acceptance ratios by move type, particle, slice and bisection level, plus the fraction of negative 6th-order weights |
| `*.rot_gfn.csv`, `*.input` | Written only with `diagnostics`: the rotor propagator table and an echo of the namelist |

Fortran stores arrays column-major, so in h5py these datasets appear with their axes
reversed. For example, `trans_confs` has shape `(nouter, N, d)`.

---

## 4. Algorithms

### 4.1 Path and target distribution

Each particle $p$ has $M$ beads $s = 1..M$, with translational coordinates `x(d,N,M)` and
orientations `xrot(3,N,M)`. The two ends of every path are open: they carry $\Psi_T$ and
have no link to each other. Writing $R_s$ for all particle coordinates at slice $s$, the
sampled weight is

$$
\pi(X)\;\propto\;\Psi_T(R_1)\,\Psi_T(R_M)\prod_{s=1}^{M-1}\rho_0(R_s,R_{s+1};\tau)\;e^{-S_V[X]} .
$$

The centre slice is `cslice` $=(M+1)/2$. Diagonal observables are measured on it.

### 4.2 Propagators and actions ([greens_function.f90](legacy/greens_function.f90))

**Free translation.** The code uses
$\ln\rho_0 = -|\Delta\mathbf r|^2/(4\lambda\tau)$, with the minimum-image $\Delta\mathbf r$
under periodic boundaries. The normalisation is dropped because only ratios are needed.

**Free linear rotor.** The propagator is

$$\rho_\text{rot}(\cos\gamma;\tau)=\sum_{l}\frac{2l+1}{4\pi}P_l(\cos\gamma)\,e^{-B\tau\,l(l+1)} .$$

It is precomputed once per bisection level $k=0..L$, for a step of $2^{L-k}\tau$, as
$\ln|\rho|$ on 2000 evenly spaced points in $\cos\gamma\in[-1,1]$. The Legendre polynomials
come from Bonnet's recursion, and lookups interpolate linearly in $\cos\gamma$
(`lookup_gfn_rot`). Level $L$ is the physical step $\tau$.

**Primitive (2nd-order) potential action.** This is the trapezoid rule
$S_V=\tau\,[\tfrac12V_1+\sum_{s=2}^{M-1}V_s+\tfrac12V_M]$, implemented in `gfn_pot_2nd`. At a
coarse bisection level with spacing $n$, the same formula is used with $\tau\to n\tau$ on the
coarse beads only.

**6th-order action** (`gfn_pot_6th`). The path is split into blocks of 4 links. In each block
the code applies Richardson extrapolation to the trapezoid potential factor at steps $\tau$,
$2\tau$ and $4\tau$:

$$
w=\tfrac{64}{45}e^{-\tau a}-\tfrac49e^{-\tau b}+\tfrac1{45}e^{-\tau c},
$$

where

- $a=\tfrac{V_0+V_4}{2}+V_1+V_2+V_3$,
- $b=V_0+2V_2+V_4$,
- $c=2(V_0+V_4)$.

The free propagators compose exactly, so the coarser approximations can be evaluated on the
same fine path without adding beads. This is the multi-product or extrapolated propagator of
Zillich, Mayrhofer and Chin (JCP 132, 044103, 2010). Blocks are aligned to slice 1. The
constraint $(M-1)/2 \equiv 0 \pmod 4$ makes the centre slice a block boundary.

The weight $w$ can become negative. A proposal with a negative weight is rejected, and the
`nminus/ntried` fraction is reported. If the *old* configuration has a negative weight, the
program stops.

### 4.3 Potential bookkeeping (the shadow-path pattern)

- Every path array has a *trial* twin: `xt`, `xtrot` and `xtc`, `xtrotc`. Outside a move the
  twin is identical to the path.
- A move writes only into the trial arrays. `update_potential(p, s)` then computes
  $\Delta V$ for particle $p$ at slice $s$ as (new one-body + pair terms) − (old ones), and
  sets `vnew(s) = vold(s) + ΔV`. This costs $O(N)$ per bead.
- On acceptance, the trial values are copied into `x` and `vold`. On rejection, they are
  copied back the other way.
- Every `check_freq` sweeps, `renormalize` restores unit norms (quaternion rotations drift),
  and `reinit_potential` recomputes every $V_s$ from scratch at $O(N^2M)$ cost. It logs a
  warning if the incrementally updated value has drifted by more than $10^{-8}$ relative.

### 4.4 Monte Carlo moves ([sampling.f90](legacy/sampling.f90))

Each move acts on one DOF type (rotation or translation) of one randomly chosen particle.

**Multilevel bisection** (`bisectmove_r`/`_t`). This is Ceperley's algorithm, with the
transition-probability correction applied at every level.

1. Choose a segment of $2^L$ links, with start `sl_start` uniform in $[1, M-2^L]$.
2. **Level 0.** This runs only if the segment touches a path end (or, for a cut particle,
   the centre). The endpoint is displaced with a symmetric kernel. The acceptance includes
   the $\Psi_T$ ratio together with the coarse link and the coarse potential.
3. **Levels $l=1..L$.** Spacing is $n=2^{L-l}$. Each new midpoint is drawn around the
   average of its neighbours $\pm n$ away. The level is accepted with probability
   $\min\big(1,\exp[\Delta S_l-\Delta S_{l-1}+\ln T_l(\text{old})-\ln T_l(\text{new})]\big)$.
   Here $\Delta S_l$ is the log ratio, new over old, of the level-$l$ approximate weight:
   the free links at spacing $n$ plus the primitive potential with step $n\tau$. The
   **final level** uses the full action (6th order unless `SECOND_ORDER`).
4. The move stops at the first rejected level, which keeps rejections cheap. Because each
   level divides out the approximation used at the level before it, the product of the
   acceptances equals the exact Metropolis ratio for the final action.

**Proposal kernels:**

- **Translation midpoint.** Draw
  $\mathbf x'=\bar{\mathbf x}+\sigma\boldsymbol\xi$, with $\sigma=t_\text{fac}\sqrt{\lambda n\tau}$
  and $\bar{\mathbf x}$ the minimum-image midpoint. With `t_fac = 1` this is exactly the
  free-particle Brownian bridge, so the free part of the acceptance cancels.
- **Rotation midpoint.** Let $\bar n=(\hat n_a+\hat n_b)/|\hat n_a+\hat n_b|$. Rotate
  $\bar n$ by an angle $\theta=|\mathcal N(0,\sigma^2)|$, truncated at $\pi$, about a
  uniformly random axis perpendicular to $\bar n$ (`quat_rot`). Here
  $\sigma=r_\text{fac}\sqrt{Bn\tau}$. The density on the sphere is
  $\propto e^{-\theta^2/2\sigma^2}/\sin\theta$, which is why `transition_rot` includes
  $\ln\sin\theta$.
- **Endpoint moves and bead moves.** These use the same kernels, centred on the bead's old
  position. The kernels are symmetric, so no transition correction is needed.

**Rigid moves** (`rigidmove_r`/`_t`):

- Translation: shift the whole worldline by $\sigma\boldsymbol\xi$, with $\sigma=t_\text{fac}\sqrt{\lambda\tau}$.
- Rotation: apply one random rotation to every bead. The axis is uniform on the sphere and
  $\theta=|\mathcal N(0,\sigma^2)|$ with $\sigma=r_\text{fac}\sqrt{B\tau}$.

The kinetic action is invariant under both, so only the potential and the $\Psi_T$ ratio at
the two ends enter. Each rigid move costs $O(NM)$.

**Bead moves** (`beadmove_*`): pick a random particle and slice, then make a local update.
They are used only with `BEADMOVE`.

### 4.5 Move schedule ([main.f90:182-197](legacy/main.f90#L182-L197))

1. Compute $\text{times}=\lfloor 2M/(2^L-1)\rfloor+2$.
2. Each step picks rotations with probability `prot_move`, otherwise translations. It then
   performs a bisection move with probability times/(times+1), otherwise a rigid move.
3. One **sweep** is `ninner` $=10\,N\cdot\text{times}$ steps, doubled when both DOF are
   sampled.
4. Equilibration runs `nequi` sweeps. Production runs `nouter` blocks of `nmoves` sweeps,
   with the estimators evaluated after every sweep and averaged over each block.

### 4.6 Broken path (cut) implementation

- Each cut particle $p \le$ `cutp` has two centre beads:
  - the left half ends at `x(:,p,cslice)`;
  - the right half starts at an extra bead `xc(:,p)`, which is also at time $\beta/2$.
- Uncut particles have a single centre bead.
- Two centre-slice potentials are maintained:
  - $V_L$ = `vold(cslice)`, using the left beads of the cut particles;
  - $V_R$ = `vcold`, using `xc` for the cut particles and `x(cslice)` for all others.
- In the 2nd-order action the centre slice is weighted $\tfrac12V_L+\tfrac12V_R$. In the
  6th-order action, the block that ends at `cslice` uses $V_L$ and the block that starts
  there uses $V_R$.
- Every move has a `_cut` twin, selected when `ip <= cutp`:
  - bead and rigid moves choose the left or right half with probability ½ each;
  - bisection chooses a segment that lies entirely within $[1,\text{cslice}]$ or entirely
    within $[\text{cslice},M]$.
- The only off-diagonal estimator is problem-specific: a histogram of pairs (left centre
  bead, right centre bead), in `int_rigid_rotors` and `int_1d_harmonic_oscillators`.

I traced the acceptance ratios and action weights for all 6 cut variants and found them
self-consistent. The problems with the cut-path *formalism* lie elsewhere (§8).

### 4.7 Estimators

Each problem's `elocal` returns three numbers:

- $E_\text{mix}=\tfrac12[E_L(R_1)+E_L(R_M)]$, with
  $E_L=V+(-\lambda\nabla^2+B\mathbf L^2)\Psi_T/\Psi_T$. This is the mixed estimator at the
  two ends.
- $V_c=V(R_\text{cslice})$, which is exact for a diagonal operator at the centre.
- $T=E_\text{mix}-V_c$.

The output row is $(V_c,\;T,\;E_\text{mix})$. Every problem hand-codes this convention.
Other observables, such as $g(r)$, densities and polarisation, are accumulated by the
problem from the centre slice.

### 4.8 Random numbers

The generator is MT19937 with one global saved state (`random_number_f`, `random_gauss`,
`random_index_f`).

- Uniform draws are `y/(2^32−1)`, which lies on the **closed** interval [0, 1] with 32 bits
  of resolution.
- Gaussians come from Marsaglia's polar method.
- Indices come from a modulo reduction.

With `seed = 0`, the seed is
`abs(mod(clock*181*((rank+pid-83)*359), 104729))`, which the comment attributes to arXiv:1005.4117.

---

## 5. Code structure

### 5.1 Module dependencies

```
main ─┬─ parameters (namelist globals)
      ├─ sampling ──┬─ greens_function ── data_structures, constants
      │             ├─ potential ───────── problem_definition, data_structures
      │             ├─ utilities ───────── mersenne_twister, input_output
      │             └─ problem_definition  (ln_trial_wf)
      ├─ problem_definition ── hdf5_utils, data_structures, utilities
      └─ hdf5_utils, input_output, mersenne_twister
```

All state is either in `type(simulation)`, which is passed explicitly, or in module-level
`save` globals: the RNG, the rotor table, and each problem's parameters and accumulators.

### 5.2 Problem plug-in contract (current interface)

| Routine | Called by | Contract |
|---|---|---|
| `init_problem(param_file, ndims, np, nslice, periodic, side, cutp)` | main, once | Read `&PROBVARS`, validate, precompute, allocate |
| `init_path(sim)` | main, if no `conf_file` | Fill `sim%x` and `sim%xrot` |
| `vext(x, xrot, ndims, p, periodic, side)` | potential | One-body energy of particle `p`. Also intended for self-image terms. |
| `vint(x1, xrot1, x2, xrot2, ndims, p1, p2, periodic, side)` | potential | Pair energy. **Must be symmetric**: the full sum counts each pair once, but ΔV evaluates `vint(p, i)` for every `i`. |
| `ln_trial_wf(sim, p, slice)` | sampling | **Log ratio** $\ln\Psi_T(\text{new})-\ln\Psi_T(\text{old})$ for a change to particle `p` at end slice `slice`. Reads `sim%xt`/`sim%xtrot` (new) and `sim%x`/`sim%xrot` (old). |
| `elocal(sim, lambda, brot, out(3))` | main, every sweep | Return $(V_c, T, E)$ as in §4.7 |
| `init_output(h5file, …)` / `store_obs()` / `finalize_output()` | main | Create, append to and close the problem's HDF5 datasets |
| `init_collection()` / `collect_obs(sim, num)` | main | Reset and accumulate running block averages |
| `finalize_problem()` | main | Deallocate |

---

## 6. Design choices worth keeping

1. **Shadow path with incremental ΔV and periodic full recomputation.** Rejections cost
   almost nothing, and the drift check in `reinit_potential` is a cheap built-in
   consistency test.
2. **Multilevel bisection with early rejection, using a cheap approximation at the coarse
   levels.** Only the final level pays for the expensive action. This is correct for any
   intermediate approximation (§4.4) and so generalises to any final action.
3. **Free-rotor propagator tabulated as $\ln\rho$ against $\cos\gamma$.** For small $\tau$,
   $\ln\rho\approx-(1-\cos\gamma)/(2B\tau)$ near the peak, which is *linear* in $\cos\gamma$.
   Linear interpolation is therefore almost exact where nearly all the probability lies.
4. **Exact Brownian-bridge proposals for translations**, and a rotational analogue with a
   correct $1/\sin\theta$ Jacobian.
5. **6th-order action by extrapolation on the same fine path.** It is high order, needs no
   extra beads, and evaluates only potentials, with no gradients.
6. **Compile-time binding of the potential.** `vext` and `vint` can be inlined into the
   $O(N)$ ΔV loop, which is where nearly all the run time goes. This is the main reason
   the code is fast. A Python re-implementation must keep the equivalent property: compiled
   kernels that call compiled potentials, with no Python callback per pair.
7. **Particle indices passed to `vext`/`vint`.** This allows site-dependent or
   species-dependent couplings; `triangular_lattice` uses it for its precomputed
   `smat(:,:,p1,p2)` lattice-sum tensors.
8. **`ln_trial_wf` returns a ratio for a single-particle change.** Problems can compute only
   the part that changed, which matters for Jastrow-type $\Psi_T$.
9. **Rotations and translations sampled independently**, with `r_only`/`t_only` switches.
   This makes lattice-pinned rotor models cheap.
10. **One HDF5 row per block, and replicas as independent jobs.** This is simple, robust and
    embarrassingly parallel.

---

## 7. Problems found

### 7.1 Logic errors and bugs (core)

| # | Sev. | Where | Problem |
|---|---|---|---|
| B1 | **High** | [main.f90:143-146](legacy/main.f90#L143-L146) | **A user-supplied `seed` is not combined with `rank` or the MPI pid.** Every task in an array job, and every MPI rank, runs an identical Markov chain. Error bars computed across those "replicas" are then meaningless. |
| B2 | Medium | [main.f90:139](legacy/main.f90#L139) | **The automatic seed has only 104,729 possible values.** With 100 jobs there is roughly a 5% chance that two share a seed. When `rank+pid = 83` the formula gives seed 0, which MT silently maps to its default 4357 ([mersenne_twister.f90:185](legacy/mersenne_twister.f90#L185)), so every such job is identical, and the log reports "seed = 0". `clock*181` also overflows a signed integer. |
| B3 | Medium | [main.f90:344-353](legacy/main.f90#L344-L353), problems' `elocal`/`collect_obs` | **Diagonal centre-slice observables are biased in cut-path runs, and nothing warns about it.** With a cut, the left centre bead is distributed as $\Psi_0(x_L,R)\int\Psi_0(x_R,R)\,dx_R$, not $|\Psi_0|^2$. That biases $V_c$, the $T$ split, $g(r)$, polarisation and the `*_confs` snapshots. The total $E_\text{mix}$ at the ends is still asymptotically correct. |
| B4 | Medium | [data_structures.f90:14-21](legacy/data_structures.f90#L14-L21) | **Acceptance counters are 32-bit integers.** They overflow once a run exceeds $2^{31}\approx2\times10^9$ attempts. For example, $N=100$, $M\approx1000$, $L=3$ gives about $5.7\times10^5$ steps per sweep, so overflow is reached after about 3,700 sweeps. The reported acceptance ratios then become garbage. The counters also include equilibration. |
| B5 | Medium | [sampling.f90:1718-1722](legacy/sampling.f90#L1718-L1722), [1738-1749](legacy/sampling.f90#L1738-L1749) | **`acos(dot_product(...))` is not clamped to [−1, 1].** Rounding can push the argument just above 1, which yields NaN. Then `random < exp(NaN)` is false and the move is silently rejected. $\ln\sin\theta$ is also singular at $\theta=0$. These are rare rejections that depend on the configuration, so they cause a small violation of detailed balance. |
| B6 | Low | [mersenne_twister.f90:359-361](legacy/mersenne_twister.f90#L359-L361), [main.f90:191](legacy/main.f90#L191) | **Uniform draws include 1.0.** With `r_only`, `prot_move = 1`, so a draw of exactly 1.0 makes `random < 1` false and runs a *translation* move in a rotations-only simulation. This happens with probability $2^{-32}$ per step, which over $\sim10^{11}$ steps is tens of times per run. |
| B7 | Low | [greens_function.f90:207-210](legacy/greens_function.f90#L207-L210) | If the *old* configuration has a negative 6th-order block weight, the program stops. This is never checked for the initial configuration, or after `reinit_potential` corrects the cached values. |
| B8 | Low | [potential.f90:327](legacy/potential.f90#L327), [337](legacy/potential.f90#L337) | The drift check divides by $V$. When $V=0$ (free rotors) it gives NaN and never warns; when $V\approx0$ it gives spurious warnings. It should use an absolute plus relative tolerance. |
| B9 | Low | [main.f90](legacy/main.f90) | Input validation has gaps: `cutp > np` is checked twice, and the second check doesn't stop ([149-151](legacy/main.f90#L149-L151)). `side(1)=0` is accepted ([111](legacy/main.f90#L111)), which divides by zero under periodic boundaries, and `input_example.json` ships with `"side": 0`. `conf_file` and `name` are uninitialised if absent. |
| B10 | Low | [utilities.f90:224-227](legacy/utilities.f90#L224-L227) | `reshape` fills column-major, so `generate_rotation` returns $R^T$, a rotation by −θ. This is harmless here because θ is drawn symmetrically, but it is a trap for reuse. |
| B11 | Low | [sampling.f90](legacy/sampling.f90) (cut moves) | Statistics bookkeeping is wrong in places: the left and right centre beads share one slice counter, and rigid cut moves count attempts on every slice but acceptances on only half. This affects diagnostics only. |
| B12 | Low | [sampling.f90:1680-1688](legacy/sampling.f90#L1680-L1688) | The antipodal fallback in `rot_avg` draws random numbers, so the reverse transition probability can't be reproduced. The case has measure zero but should be handled deterministically. |

**Bugs in problem files:**

| # | Sev. | Where | Problem |
|---|---|---|---|
| B13 | Low | [iso_harmonic_oscillator.f90:215-225](legacy/iso_harmonic_oscillator.f90#L215-L225) | `store_obs` computes volume-normalised `gofr_temp`/`rdens_temp` but writes the raw `gofr`/`rdens`. |
| B14 | Low | 5 problem files (§2) | Don't compile against the current core, and `triangular_lattice`'s `ln_trial_wf` returns $\ln\Psi_T$ rather than a ratio. Any results reproduced from these files used an older core. |
| B15 | **High** (if these files produced published energies) | `kin()` in [polarized_trapped_dipoles.f90:90-102](legacy/polarized_trapped_dipoles.f90#L90-L102), [triangular_lattice.f90:70-74](legacy/triangular_lattice.f90#L70-L74), `deformed_square_lattice.f90`, `lattice_model_1d.f90`, `periodic_potential.f90` | **The local kinetic energy in the mixed energy estimator does not match the trial function these problems sample with.** Details are below the table. Sampling uses `ln_trial_wf`, which is correct, so the sampled distribution and every non-energy observable (polarisation, $g(r)$, $V_c$) are unaffected. Only $E$, and hence $T=E-V_c$, are biased, and the bias vanishes only when the trial parameters are 0. |
| B16 | Medium (biases published lattice energies) | [triangular_lattice.f90:206-245](legacy/triangular_lattice.f90#L206-L245) and `vext` at [:273-287](legacy/triangular_lattice.f90#L273-L287), [deformed_square_lattice.f90:235-272](legacy/deformed_square_lattice.f90#L235-L272) and [:309-323](legacy/deformed_square_lattice.f90#L309-L323) | **The self-image energy is counted twice.** `vtot` adds `vext` once per site, and `vext` contains $u_p^T\,\mathrm{smat}(p,p)\,u_p$ with $\mathrm{smat}(p,p)=\frac{C}{4\pi}\sum\nolimits'_R T(R)$. The energy per cell of a periodic array of dipoles has $\tfrac12\sum\nolimits'_R u_p^T T(R)\,u_p$ for each site, because each site–image pair is shared with the image cell. With the converged sums, the dipolar energy of a uniformly polarised state is 2.41% too high at N = 12 and 0.30% at N = 48 (the excess scales as $N^{-3/2}$), for polarisation along $z$ and in the plane alike. It has the opposite sign to the truncation error N6 (−0.66% and −0.33% on the tensor), so the two partly cancel in published results. Found in Phase 3 (by inspection, quantified with `pigs.potentials.dipolar_coupling_tensor`). |

**Details of B15**, verified by finite differences against the Laplacian of the actual
$\Psi_T$ (the correct `single_dipole` formula was used as a control and matched exactly):

- **Rotor terms.** `triangular_lattice` and `deformed_square_lattice` use
  $-B(a^2+b^2)$ for $\Psi_T=e^{c\cdot\hat n}$. That is the *flat-space* Laplacian of
  $e^{c\cdot\mathbf r}$. On the sphere the local kinetic energy is
  $B\,[2\,c\cdot\hat n-|c|^2+(c\cdot\hat n)^2]$. `lattice_model_1d` (using $-Ba^2/2$) and
  `polarized_trapped_dipoles` (using $-Ba^2$) use similar constants. Each is replaced by
  the same configuration-dependent expression.
- **Translational term.** In `polarized_trapped_dipoles` the constant is off by
  $\lambda b^2 d$ per particle, for $\Psi_T=e^{-b^2r^2}$.
- **`periodic_potential`.** It uses $1+a\sin(kx)$ in the denominator where
  $1+a\sin^2(kx)$ is needed.

### 7.2 Numerical and accuracy concerns

| # | Where | Concern |
|---|---|---|
| N1 | [greens_function.f90:233](legacy/greens_function.f90#L233), [250](legacy/greens_function.f90#L250) | **The rotor series cutoff is quadratically too large.** The code uses `lmax = ⌈500/(Bτ)⌉`, but $e^{-B\tau l(l+1)}<e^{-500}$ needs only $l\approx\sqrt{500/(B\tau)}$. For small $B\tau$ the table build is far slower than necessary (§7.3). In addition, for small $B\tau$ the alternating Legendre sum loses precision through cancellation, which leaves a noise floor of about $10^{-16}\times$ the peak in the tails, and `log(abs(·))` hides negative values. A better approach: a convergent log-domain evaluation, or the asymptotic small-τ form, with a check that $\rho > 0$. |
| N2 | `gfn_pot_6th` | Rejecting configurations with $w<0$ samples $\max(w,0)$. This bias is uncontrolled, although usually small, and is reported only as a fraction in `accr.txt`. |
| N3 | [utilities.f90:189-200](legacy/utilities.f90#L189-L200) | Periodic boundaries support only a minimum-image orthorhombic box, with every dimension periodic or none. There is no Ewald or lattice summation, so long-range dipolar interactions are truncated at the minimum image. `triangular_lattice` avoids this only because its particles are pinned to lattice sites. |
| N4 | [sampling.f90:1345](legacy/sampling.f90#L1345), [1514](legacy/sampling.f90#L1514) | The rigid-move step sizes are tied to the single-link widths $\sqrt{\lambda\tau}$ and $\sqrt{B\tau}$, which shrink as $M$ grows. Whole-path moves probably do very little. None of the step sizes, which are set by global `t_fac` and `r_fac`, are tuned automatically. |
| N5 | RNG | Uniform draws have only 32 bits of resolution and come from a 2005 MT adaptation with the old LCG initialisation. The generator is acceptable, but a modern counter-based or PCG generator with per-replica streams would be better. |
| N6 | [triangular_lattice.f90:206-245](legacy/triangular_lattice.f90#L206-L245), [deformed_square_lattice.f90:232](legacy/deformed_square_lattice.f90#L232) | **Dipolar lattice sums are truncated too early.** `smat` is a direct sum over periodic images out to `rcut = 50·nmax`. In 2D the neglected tail decays only as $2\pi/(A\,r_\text{cut})$, so the tensor is 0.66% too weak for N = 12 and 0.33% for N = 48 (measured against the converged sum $\sum'r^{-3}=11.034176$). The far images couple to the total polarisation, so the bias falls on the energy of polarised states. `deformed_square_lattice` picks `rcut` so that a *single term* is below `tolerance`, which leaves a far larger tail. Ewald summation fixes both (IMPLEMENTATION_PLAN step 3.4). Found in the Phase 2 review. |
| N7 | [greens_function.f90:186](legacy/greens_function.f90#L186), [200](legacy/greens_function.f90#L200) | **The 6th-order block weight overflows for large systems.** `exp(-tau*a)` is evaluated with whole-slice potentials, which grow with N; at τ = 0.01 the log-ratio is NaN once slice energies reach about ±2×10⁴. The coefficients sum to 1, so $e^{-\tau a}$ factors out exactly and only potential differences remain (IMPLEMENTATION_PLAN step 5.2). Found in the Phase 2 review. |

### 7.3 Performance

| # | Issue | Suggested fix |
|---|---|---|
| P1 | `update_potential` recomputes the *old* pair energies on every proposal, so it evaluates `vint` $2N$ times per bead instead of $N$. | Cache per-(particle, slice) energies $e_p(s)=\sum_j v_{pj}$. A proposal then needs $N$ evaluations. Updating the other particles' entries on acceptance needs the old $v_{pj}$ again, which costs another $N$ unless the full pair matrix is cached. The net saving is about $(1-\text{acceptance})\cdot N$ per proposal, or a full halving with an $O(MN^2)$ pair cache for small $N$. |
| P2 | Rotor table build costs $O(\text{bins}\cdot(L+1)\cdot\text{lmax})$ with the oversized lmax (N1). For example, $B\tau=10^{-4}$ gives about $4\times10^{10}$ iterations at start-up. | Fix lmax, or use the asymptotic form. |
| P3 | At every level, the free-propagator ratios recompute the old-path links as well as the new ones. | Cache the old link values (minor). |
| P4 | Diagonal observables use only the centre slice. | Optionally average over a window of central slices, after checking convergence in β. |
| P5 | Only particle 1 to `cutp` contribute to off-diagonal statistics. | Choose which particle is cut at random, or add open/close moves, to recover up to N× more statistics. |
| P6 | Rigid moves cost $O(NM)$ each and are likely to have a small acceptance and effect (N4). | Choose their frequency and step size by tuning. |
| P7 | The rotor proposal angle is half-normal, density $\propto e^{-\theta^2/2σ^2}/\sin\theta$ on the sphere, which does not match the free rotor bridge. The free part of a bridge's acceptance is about 0.57 at `r_fac = 1` and 0.74 at best. | A Gaussian step in the tangent plane (Rayleigh angle) is the small-τ propagator: 0.98 or more for $Bt\le0.1$ (done in `pigs`, Phase 2). |
| P8 | The bisection level-0 move steps the end bead around its old position ([sampling.f90:861-883](legacy/sampling.f90#L861-L883)), so the coarse free link enters the acceptance. | Draw the end bead from the free link around the other segment end: the link cancels, and on a 1D oscillator the end bead's autocorrelation time drops from 5.2 moves to 0.6 (IMPLEMENTATION_PLAN step 7.1). |

### 7.4 Architecture and extensibility

| # | Issue |
|---|---|
| A1 | **The physics is fixed at compile time.** There is one problem per executable, problem state lives in module globals, and parameters come from a namelist. Changing the potential means recompiling. This is the main limitation you want to remove. |
| A2 | **The move code is heavily duplicated.** There are 12 move routines in about 1,800 lines: {bead, bisection, rigid} × {rotation, translation} × {normal, cut}. The rotation and translation versions differ only in the proposal kernel, the free propagator, the midpoint rule and the transition density. The cut versions duplicate everything again. Adding a DOF type or a path topology multiplies the code. |
| A3 | **The cut topology is wired into the data structure and every routine.** It appears as `xc`, `xrotc`, `vcold`, `vcnew`, `vtot_cut`, `update_potential_cut` and `gfn_*_cut`, rather than as a single description of how beads are linked. |
| A4 | **Compile-time flags change the algorithm** (`SECOND_ORDER`, `BEADMOVE`). They should be runtime choices of action and move set. |
| A5 | **The problem interface mixes physics with bookkeeping.** Each problem defines the potential and $\Psi_T$, and also has to hand-write HDF5 handling, running averages and the mixed-estimator convention. |
| A6 | **The potential model is restricted.** It allows only one-body and pairwise terms, a single species, `ndims ≤ 10`, no neighbour lists, and linear rotors only (no quaternion or asymmetric-top DOF). |
| A7 | **There is no checkpoint or restart.** The path is written every 10 blocks, but the RNG state and counters are not saved, and `conf_file` reads only a single classical configuration. |
| A8 | **The RNG state is global**, so the code can't be thread-safe. Replicas are only possible as separate processes. |
| A9 | **No statistical analysis is done in-code.** Error bars come only from scatter between replicas in the analysis scripts. |

### 7.5 Tooling and repository hygiene

| # | Where | Problem |
|---|---|---|
| T1 | [feynman_spectrum/polar_feynman.f90:136-153](legacy/feynman_spectrum/polar_feynman.f90#L136-L153) | **Three real bugs, plus an inefficiency:** <br>(a) `li = l - ba` is computed *before* the `do l` loop, so every $l$ channel accumulates into one stale index; <br>(b) `f` is declared `double precision` but is assigned complex $Y_{lm}$ products, so the imaginary part is discarded at every multiplication; <br>(c) `bin = min(bin, nbins)` makes the following `cycle` dead code, so pairs beyond the range pile into the last bin; <br>(d) the `m` loop runs over all values even though the Clebsch–Gordan coefficient vanishes unless $m=m_1+m_2$. <br>The tool also assumes a cubic box. **Spectra produced with this tool should be treated as suspect.** |
| T2 | [polarpigs_range.py.in:86-92](legacy/polarpigs_range.py.in#L86-L92) | For integers, `range(low, high, diff)` excludes `high`, while the float branch includes it. An integer `number` uses Python 2 integer division for `diff`. The shipped `range_example.json` mixes `points` with range keys, so the script rejects it. |
| T3 | Python tools | Python 2.7 only (`iteritems`, `basestring`, `xrange`, `optparse`). h5py's `.value` was removed in h5py 3. |
| T4 | Shell and analysis | Tied to SGE, with the queue, wall time and parallel environment hard-coded. The analysis hard-codes `rankstep = 1000` and pid `000`. |
| T5 | [tests.f90](legacy/tests.f90) | Not a test: it has no assertions, needs a `test.in` that doesn't exist, and runs 2×10⁶ iterations of one move while printing values. **No regression tests exist.** |
| T6 | `feynman_spectrum/`, `polarpigs.tar.gz` | Compiled `.o`, `.mod` and executable files are committed, along with a tarball duplicating an older version of the source. |
| T7 | [CMakeLists.txt](legacy/CMakeLists.txt) | HDF5 library names are hard-coded, so configuration fails on Debian/Ubuntu, which names them `*_serial`. Requires CMake 2.8. |

---

## 8. Notes on the broken path, for the future implementation

What the legacy code does well:

- The action weights at the cut are correct: ½ + ½ in the 2nd-order action, and correct
  block assignment in the 6th-order action.
- The left and right halves are proposed independently with correct acceptance ratios.

Gaps that probably explain why the feature never felt finished:

1. **There is no normalisation.** A particle is cut for the whole run, so the
   (left, right) histogram is normalised to $\iint\rho_1(x,x')\,dx\,dx'$, not to
   $\operatorname{Tr}\rho_1$. A properly normalised one-body density matrix (OBDM) needs a
   way to relate it to the diagonal ensemble. Two options:
   - Open/close moves between closed and open configurations, as in worm-type schemes.
     The relative time spent open, or a normalising sum rule, then fixes the
     normalisation.
   - Separate diagonal and off-diagonal runs combined using a known reference value.
2. **Diagonal observables are contaminated** in cut runs (B3).
3. **Rotor OBDM in $\cos\theta$ bins only.** Integrating $\varphi$ and $\varphi'$
   separately keeps only the $m=0$ projection of $\rho_1(\Omega,\Omega')$. Expanding in
   spherical harmonics, or binning in the relative angle $\hat n\cdot\hat n'$, would keep
   more information.
4. **The cut particle is always particle 1** (P5), and nothing moves the two halves
   relative to each other other than local diffusion. Large separations are therefore
   sampled slowly.

A representation that keeps the broken path cheap to add later:

- Store $M+1$ slices, with the centre duplicated as $c_L$ and $c_R$ at the same imaginary
  time. Each copy carries an action weight of ½, which reproduces the legacy weighting.
- Give each particle a topology flag:
  - *closed*: its $c_L$ and $c_R$ beads are constrained to be equal, and every move updates
    both together;
  - *open*: the two beads are independent, and the link $c_L \to c_R$ is absent.
- Moves then ask a topology object for a bead's neighbours instead of branching on
  `ip <= cutp`. With every particle closed, the diagonal-only first version is just the
  special case of this representation, and no move code needs a second "cut" version.
- Open/close moves later become changes of topology plus a proposal for the open bead.

---

## 9. Implications for the re-implementation

These are the requirements this review supports.

1. **Compiled hot loop with pluggable compiled potentials.** The ΔV kernel and the move
   kernels must call potentials that are compiled too (for example Numba `@njit` functions
   or C++ functors), never Python callbacks per pair (§6.6). One-body and pair terms stay
   the basic building blocks. Particle indices or species labels should be passed through,
   and the pair-symmetry requirement should be enforced.
2. **Abstract the DOF.** Each DOF type (Euclidean translation, linear rotor, and later
   nonlinear rotors) should supply four things: a proposal kernel, $\ln\rho_0$ for one
   link, a midpoint/bridge rule, and the log transition density. One generic set of bead,
   bisection and rigid moves then serves every DOF (A2).
3. **Separate the action from the moves.** Make 2nd- and 6th-order runtime options, keep
   the coarse-then-final structure of the bisection, and handle negative weights explicitly
   (N2).
4. **Path topology as data** (§8), so that the broken path drops in later.
5. **Fixes to carry over:**
   - Per-replica RNG streams derived from (seed, replica id), for example with NumPy
     `SeedSequence` (B1, B2).
   - Half-open uniform draws (B6).
   - 64-bit counters (B4).
   - Clamped `acos` (B5).
   - Absolute plus relative drift tolerance (B8).
   - Correct rotor series cutoff (N1).
   - Energy cache to reduce ΔV cost (P1).
   - Checkpoint and restart, including the RNG state (A7).
6. **Separate physics from I/O.** Problems supply $V$, $\Psi_T$ (as log ratio and local
   energy) and observables. The framework owns estimator conventions, block averaging,
   HDF5 and configuration (A5).
7. **Validation suite from the legacy problems.** The seven problem files that compile have
   analytic or near-analytic references: free rotors, a single dipole, harmonic and quartic
   oscillators, and two coupled oscillators. Running the legacy binary on them would give
   regression targets.
