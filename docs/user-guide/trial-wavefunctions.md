# Trial wavefunctions

## What $\Psi_T$ does in PIGS

PIGS projects a trial wavefunction $\Psi_T$ onto the ground state by imaginary-time
evolution, $e^{-\beta H}\Psi_T$. The path has $M$ beads at imaginary times
$0,\tau,\dots,\beta$ and $\Psi_T$ sits at the two ends. As $\beta\to\infty$ the result
converges to the ground state for any $\Psi_T$ that overlaps with it, so the choice of
$\Psi_T$ does not change the answer you converge to. It changes how fast you get there:

- A good $\Psi_T$ shortens the $\beta$ needed for convergence, so shorter paths suffice.
- The energy is the mixed estimator, the average of the local energy $E_L=H\Psi_T/\Psi_T$
  at the two ends. Its variance is smaller the better $\Psi_T$ is, and it is zero for the
  exact ground state.
- Observables other than the energy are measured at the centre slice, the point farthest
  from $\Psi_T$, where the imperfections of $\Psi_T$ have had the longest to decay.

Always check convergence in $\beta$ (and in $\tau$). A trial wavefunction that is much
worse than the ground state can look converged while the path is still too short.

## The form of $\Psi_T$

A {py:class}`pigs.TrialWavefunction` is a Jastrow form with one-body and pair terms,
exactly like a potential:

$$
\ln\Psi_T=\sum_i f(\mathbf{x}_i,\mathbf{u}_i)+\sum_{i<j}w(\mathbf{x}_i-\mathbf{x}_j,\mathbf{u}_i,\mathbf{u}_j).
$$

The value functions have the same signatures as potential terms. Each term also needs a
function for its derivatives. From them the library computes the local kinetic energy,
including the cross terms between terms. With $F=\ln\Psi_T$ and the gradient $\mathbf G_i$
and Laplacian $L_i$ of $F$ with respect to the coordinates of particle $i$,

$$
\frac{\hat T\Psi_T}{\Psi_T}=\sum_i\Big[-\lambda_i\big(L_{x,i}+\lvert\mathbf G_{x,i}\rvert^2\big)
-B_i\big(L_{u,i}+\lvert\mathbf G_{u,i}\rvert^2\big)\Big],
$$

where the orientation derivatives are taken on the unit sphere (tangential gradient and
Laplace-Beltrami operator, so that $\hat L^2=-\nabla_S^2$). The local energy is this plus the
potential at the same end slice. A particle with $\lambda_i=0$ or $B_i=0$ contributes
nothing for that degree of freedom.

## Built-in trial wavefunctions

| Class | $\ln\Psi_T$ | Needs |
|---|---|---|
| {py:class}`~pigs.ConstantTrial` `()` | $0$ ($\Psi_T=1$) | nothing |
| {py:class}`~pigs.GaussianTrial` `(alpha)` | $-\alpha\sum_i\lvert\mathbf x_i\rvert^2$, $\alpha\ge0$ | translation, open boundary |
| {py:class}`~pigs.ExponentialTrial` `(alpha)` | $-\alpha\sum_i\lvert\mathbf x_i\rvert$, $\alpha\ge0$ | translation, open boundary, $d\ge2$ |
| {py:class}`~pigs.FieldAlignedRotorTrial` `(a, axis=None)` | $a\sum_i\hat{\mathbf n}\cdot\mathbf u_i$ (`axis` normalised, default $z$) | rotation |
| {py:class}`~pigs.PairGaussianTrial` `(c)` | $-c\sum_{i<j}\lvert\mathbf x_i-\mathbf x_j\rvert^2$, any finite $c$ | translation, open boundary |

- Every built-in is a term that combines with the others and with your own.
- `GaussianTrial(alpha)` is the exact ground state of a harmonic trap
  $V=k r^2/2$ for $\alpha=\sqrt{k/(8\lambda)}$.
- `ExponentialTrial(alpha)` has the hydrogen-like cusp: for $\alpha=Z/(2\lambda)$ it is the
  exact ground state of $-Z/r$ in 3D. Its local energy is $+\infty$ for a particle exactly
  at the origin. It is rejected in $d=1$, because the kink of $e^{-\alpha\lvert x\rvert}$ at
  the origin puts a delta function in $\nabla^2\Psi$ that the local kinetic energy cannot
  represent, which would bias the energy.
- `PairGaussianTrial(c)` pulls particles together for $c>0$ and pushes them apart for
  $c<0$ (a repulsive factor, to be combined with a one-body trap trial). With
  `GaussianTrial` it is the exact ground state of coupled harmonic oscillators: for two
  1D particles with $V=\sum_i x_i^2/2+\gamma^2(x_1-x_2)^2/2$, $\lambda=1/2$ and $m=1$,
  `GaussianTrial(0.5) * PairGaussianTrial((eta - 1) / 4)` with $\eta=\sqrt{1+2\gamma^2}$
  has the constant local energy $(1+\eta)/2$ at every configuration.

## Combining trial wavefunctions

Multiply trial wavefunctions with `*`, which adds their $\ln\Psi_T$. The factors may be built-in,
`@njit` or C++ terms. As for potentials, the `params` of a product is the tuple of the factors'
`params` in order. Change its values in
place or by assignment (copied into the existing arrays, so a built `Simulation` sees it):

```python
import numpy as np
import pigs

trial = pigs.GaussianTrial(0.4) * pigs.PairGaussianTrial(-0.05) * pigs.ConstantTrial()
print(len(trial.params))  # 2: ConstantTrial adds no term
```

## Writing your own

The one-body terms take `one_body(x, u, p, species_p, params)` and
`one_body_derivs(x, u, p, species_p, params, grad_x, grad_u) -> (lap_x, lap_u)`. The pair
terms take `pair(dr, ui, uj, i, j, species_i, species_j, params)` and
`pair_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj)
-> (lap_dr, lap_ui, lap_uj)`. The signatures are fixed even in 1D and even without a
rotor:

- **Derivative functions add** their gradients into buffers the library has zeroed
  (`grad_x[a] += ...`). Composed terms then chain without temporaries.
- **Return the Laplacians** as a tuple, `(lap_x, lap_u)` for one-body terms and
  `(lap_dr, lap_ui, lap_uj)` for pair terms. A degree of freedom that the term does not
  depend on returns `0.0`. This is also true without a rotor: return `0.0` for `lap_u`
  anyway, since the function signature does not change.
- **Pair terms** use $\mathbf{dr}=\mathbf x_i-\mathbf x_j$. The gradient you add to
  `grad_dr` is $\nabla_{\mathbf{dr}}w$, which is the gradient with respect to $\mathbf x_i$
  and minus the gradient with respect to $\mathbf x_j$. The returned `lap_dr` is the
  Laplacian with respect to either particle's position. The term must be symmetric under
  swapping the particles.
- **Rotor derivatives are taken on the sphere.** `grad_u` is the tangential gradient
  ($\mathbf c-(\mathbf c\cdot\mathbf u)\,\mathbf u$ for $f=\mathbf c\cdot\mathbf u$), and
  the returned Laplacian is the Laplace-Beltrami operator ($-2\,\mathbf c\cdot\mathbf u$).
  The flat-space gradient and Laplacian of the same expression are a common mistake.
- **Parameters** live in `params`, never in globals, for the reason given for potentials.
- **Division by zero gives `inf` or `nan`; it does not raise.** `pigs` recompiles the
  functions you pass in with Numba's `error_model="numpy"` (see
  [Compilation](../how-it-works/compilation.md#the-error-model)), and a move whose
  $\ln\Psi_T$ is not finite is rejected. A helper that you call and that divides (the
  McMillan factor's `r2**-3.5` is a division) should be declared
  `@njit(error_model="numpy")` itself. Declare `error_model` on your own function to opt out.

An anharmonic one-body term and a McMillan pair Jastrow
$w=-(b/r)^5$ (for which $\nabla w=5b^5r^{-7}\,\mathbf{dr}$ and
$\nabla^2w=-5(7-d)\,b^5r^{-7}$), multiplied together and checked:

```python
from numba import njit
import pigs.testing


@njit
def dot(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit
def quartic_log(x, u, p, species_p, params):
    r2 = dot(x, x)
    return -params[0] * r2 - params[1] * r2 * r2


@njit
def quartic_log_derivs(x, u, p, species_p, params, grad_x, grad_u):
    r2 = dot(x, x)
    d = x.shape[0]
    for a in range(d):
        grad_x[a] += (-2.0 * params[0] - 4.0 * params[1] * r2) * x[a]
    lap_x = -2.0 * params[0] * d - 4.0 * params[1] * (d + 2.0) * r2
    return lap_x, 0.0  # lap_u is 0.0 without a rotor


@njit
def mcmillan(dr, ui, uj, i, j, si, sj, params):
    return -((params[0] ** 2 / dot(dr, dr)) ** 2.5)


@njit
def mcmillan_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    b5 = params[0] ** 5
    r_7 = dot(dr, dr) ** -3.5
    for a in range(dr.shape[0]):
        grad_dr[a] += 5.0 * b5 * r_7 * dr[a]
    return -5.0 * (7.0 - dr.shape[0]) * b5 * r_7, 0.0, 0.0


anharmonic = pigs.TrialWavefunction(
    one_body=quartic_log, one_body_derivs=quartic_log_derivs, params=np.array([0.5, 0.02])
)
jastrow = pigs.TrialWavefunction(pair=mcmillan, pair_derivs=mcmillan_derivs, params=np.array([1.1]))
product = anharmonic * jastrow

cloud = pigs.System(n_particles=3, translation=pigs.Translation(ndim=3, lam=0.5))
pigs.testing.check_trial(product, cloud, pigs.default_rng(2))
```

A rotor term follows the same pattern with sphere derivatives. This one is
$f=\mathbf c\cdot\mathbf u$ with a free vector $\mathbf c$ in `params`:

```python
@njit
def tilt(x, u, p, species_p, params):
    return params[0] * u[0] + params[1] * u[1] + params[2] * u[2]


@njit
def tilt_derivs(x, u, p, species_p, params, grad_x, grad_u):
    c_u = params[0] * u[0] + params[1] * u[1] + params[2] * u[2]
    for a in range(3):
        grad_u[a] += params[a] - c_u * u[a]  # tangential gradient
    return 0.0, -2.0 * c_u  # Laplace-Beltrami value


rotors = pigs.System(n_particles=2, rotation=pigs.LinearRotor(B=1.0))
trial = pigs.TrialWavefunction(
    one_body=tilt, one_body_derivs=tilt_derivs, params=np.array([0.0, 0.5, 1.0])
)
pigs.testing.check_trial(trial, rotors, pigs.default_rng(1))
```

### Other options

- **Cutoff.** A pair term can have a `cutoff`, beyond which it and its derivatives are
  exactly zero. Make the term go smoothly to zero there, or the kink puts a singular part
  in the Laplacian that the local energy cannot represent.
- **Validators.** `TrialWavefunction(..., validator=f)` takes a function of the
  {py:class}`~pigs.System` that raises if the term does not fit it. `name=` labels the term
  in error messages.
- **Other trial forms.** For a trial wavefunction that is not one-body plus two-body, use
  {py:class}`pigs.CustomTrial` `(log_ratio, kinetic_local, params)` and supply the two
  compiled kernels yourself (see its docstring). It cannot be multiplied with other trial
  wavefunctions.

## Writing terms in C++

`TrialWavefunction.from_cpp(source, params, cutoff=...)` takes C++ source for a struct whose
fields are the parameters, registered with `PIGS_TRIAL(Name, field, ...)`, and compiles it
when a simulation (or `check_trial`) first needs it. It multiplies with `@njit` and built-in
terms like any other. The functions are the scalar ones (a trial acts on the end slices
only): `double one_body(const pigs::Bead&) const` with `pigs::Laplacians
one_body_derivs(const pigs::Bead&, double* grad_x, double* grad_u) const`, and
`double pair(const pigs::Pair<double>&) const` with `pigs::PairLaplacians
pair_derivs(const pigs::Pair<double>&, double* grad_dr, double* grad_ui, double* grad_uj)
const`. The conventions are those of the Numba functions above: the derivative functions add
into the gradient buffers and return the Laplacians (`{lap_x, lap_u}`, `{lap_dr, lap_ui,
lap_uj}`), and `dr` is `q.dr` (`q.r2` is its square norm).

```python
quartic = pigs.TrialWavefunction.from_cpp(
    """
    struct Quartic {
        double a;
        double one_body(const pigs::Bead& b) const {
            double s = 0.0;
            for (int k = 0; k < b.d; ++k) s += b.x[k] * b.x[k] * b.x[k] * b.x[k];
            return -a * s;
        }
        pigs::Laplacians one_body_derivs(const pigs::Bead& b, double* grad_x,
                                         double* grad_u) const {
            double lap = 0.0;
            for (int k = 0; k < b.d; ++k) {
                grad_x[k] += -4.0 * a * b.x[k] * b.x[k] * b.x[k];
                lap += -12.0 * a * b.x[k] * b.x[k];
            }
            return {lap, 0.0};
        }
    };
    PIGS_TRIAL(Quartic, a)
    """,
    {"a": 0.02},
)
trap_trial = pigs.GaussianTrial(0.4) * quartic
pigs.testing.check_trial(trap_trial, pigs.System(2, pigs.Translation(1, 0.5)), pigs.default_rng(2))
quartic.params["a"] = 0.05
```

`params` is a {py:class}`pigs.CppParams` (field name to float64 array), as for potentials; the
built-in trials have the fields `alpha` (`GaussianTrial`, `ExponentialTrial`), `c`
(`PairGaussianTrial`) and `a`, `axis` (`FieldAlignedRotorTrial`). Compilation, the cache and
{py:class}`pigs.CompileError` are described under
[Building](../developer/building.md#compiler-and-cache-for-c-terms).

### Checking a trial wavefunction

{py:func}`pigs.testing.check_trial` `(trial, system, rng)` calls `trial.validate(system)`
and then, on random configurations, checks that the local kinetic energy is finite, that
moving two particles one after the other gives the same `log_ratio` in either order (which
fails for a pair term that is not symmetric), that `log_ratio` is 0 for a null move and antisymmetric for a
move and its reverse, and that the kinetic energy from your derivatives matches a
finite-difference Laplacian of $\ln\Psi_T$ (along geodesics on the sphere for rotors). It
raises `AssertionError` naming the configuration and the two values. This catches most
algebra mistakes, such as the flat-space rotor derivatives above, or a forgotten factor in
a Laplacian.

It cannot see a kink or cusp in $\Psi_T$: finite differences at generic points miss the
singular part of the Laplacian there. Make sure the function is smooth where the particles
can go.

## Periodic boxes

Boundary conditions apply to translations. In a periodic box:

- `GaussianTrial`, `ExponentialTrial` and `PairGaussianTrial` raise `ValueError` at
  simulation construction: a function of the wrapped position (or the minimum-image
  separation) is not smooth at the box edge (at $L/2$ for a separation), so the trial and its
  kinetic energy would be wrong. `GaussianTrial` and `ExponentialTrial` are also centred on the
  origin.
- {py:class}`~pigs.FieldAlignedRotorTrial` and {py:class}`~pigs.ConstantTrial` depend on
  orientations only and work in any boundary.
- A pair term of your own must have a `cutoff` of at most half the shortest periodic box
  length, and must go smoothly to zero there.
- A one-body term of your own receives wrapped absolute positions and must be periodic in
  the box length; the library does not check this. See the trial wavefunction of
  `examples/periodic_potential.py` for a periodic one-body term.
