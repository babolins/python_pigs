# Analysis

`pigs.analysis` holds the statistics you need to turn block means into numbers with error
bars, and the Bijl-Feynman spectrum of a rotor fluid. It is plain NumPy: it works on any
array of samples, not only on `pigs` output.

## Error analysis

Monte Carlo samples are correlated in time, so the naive error
$\sqrt{\mathrm{var}/n}$ underestimates the uncertainty. The block means that
`Simulation.run` yields are still correlated, because a block of a few sweeps is often
shorter than the correlation time. Use one of these:

| Function | Use |
|---|---|
| {py:func}`~pigs.analysis.binning_analysis` `(series, min_bins=32)` | error of the mean against bin size; the plateau is the error estimate |
| {py:func}`~pigs.analysis.integrated_autocorrelation_time` `(series)` | $\tau_\text{int}$ with Sokal's automatic window; error $=\sqrt{2\tau_\text{int}\,\mathrm{var}/n}$ |
| {py:func}`~pigs.analysis.jackknife` `(estimator, samples, n_blocks=None)` | estimate and error of a nonlinear function of means (a ratio, a fit) |
| {py:func}`~pigs.analysis.combine_replicas` `(means, errors)` | inverse-variance combination of independent replicas |

All four work along axis 0 and treat further axes as independent components, so a
multi-component observable such as `g_r` or `RadialDensity` is analysed per bin in one call.
Inputs must be finite.

```python
import numpy as np
from pigs.analysis import (
    binning_analysis,
    combine_replicas,
    integrated_autocorrelation_time,
    jackknife,
)

rng = np.random.default_rng(1)


def correlated_series(n, phi=0.9):  # AR(1): tau_int = 1/2 + phi / (1 - phi) = 9.5
    x = np.empty(n)
    x[0] = rng.normal()
    noise = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    return x


e = correlated_series(4096)  # stands in for the block means of the energy
sizes, errors = binning_analysis(e)  # errors[k] belongs to bins of sizes[k] samples
print(np.c_[sizes, errors.round(4)][-4:])  # the plateau is the error estimate
tau_int = integrated_autocorrelation_time(e)
print(tau_int, np.sqrt(2 * tau_int * e.var() / len(e)))

# A nonlinear function of means, from 32 blocks much longer than tau_int:
pair = np.stack([e, correlated_series(4096)], axis=1)
ratio, ratio_err = jackknife(
    lambda s: s[:, 0].mean() / (1 + s[:, 1].mean() ** 2), pair, n_blocks=32
)

# Independent replicas, each with its own error:
reps = [correlated_series(2048) for _ in range(4)]
mean, err = combine_replicas([r.mean() for r in reps], [binning_analysis(r)[1].max() for r in reps])
```

### How to read a binning analysis

At level $k$ the series is cut into bins of $2^k$ consecutive samples and the error is
estimated from the scatter of the bin means. For a correlated series the error grows with
the bin size and levels off once bins are much longer than $\tau_\text{int}$; the plateau
(here about 0.065, for $\tau_\text{int}=9.5$) is the error. The level-0 value is the naive
error and is too small by a factor of $\sqrt{2\tau_\text{int}}$. The default `min_bins=32`
stops the analysis at 32 bins, so the series needs at least 32 samples and a plateau needs
well over $32\,\tau_\text{int}$ of them.

Practical guidance:

- **Measure the correlation time and choose block length from it.** A block mean over
  several $\tau_\text{int}$ of sweeps is nearly independent of the next. If the binning
  errors are still rising at the largest bin sizes, the run is too short for a reliable
  error: run longer or use independent replicas.
- **Use hundreds of blocks, not tens.** The binning analysis and the autocorrelation time
  both need many blocks to see the plateau. Sokal suggests a series longer than
  $1000\,\tau_\text{int}$ for a reliable $\tau_\text{int}$.
- **Short runs underestimate errors.** With few, short blocks every estimate is dominated by
  the unseen long-time correlations: the error comes out too small and the quoted
  uncertainty is too confident. In one test, a run of 64 blocks of 20 sweeps came out
  6 quoted standard errors away from the exact result. If a result is
  several sigma from an exact value, suspect the error bar first.
- **Jackknife needs uncorrelated samples.** Use block means with blocks much longer than
  $\tau_\text{int}$, or choose `n_blocks` so that every jackknife block is.
- **Every component has its own correlation time.** The energy can decorrelate faster than
  a structural observable such as a density profile, so check the slow ones, not only the
  energy.
- **Replicas.** Independent replicas (different `replica` in `default_rng`) give a check that
  does not rely on a plateau: the scatter between replicas. {py:func}`~pigs.analysis.combine_replicas` weights each by
  $1/\text{error}^2$.

### Ergodicity: a right energy is not enough

An error bar measures sampling noise within the part of configuration space the run
visited. It cannot tell you that the run never left a region. Particles stuck in their
initial wells of a deep periodic potential, for example, can give a plausible energy with a
badly wrong density. **Energies can look right while the configurations are not
ergodic.** Compare structural observables (density profiles, $g(r)$, orientation
histograms) between independent replicas with different starting configurations, and with
an exact or independent result where you have one. Disagreement between replicas is
a reliable sign of poor mixing. Agreement of the energy alone is not a sign of anything.

Always check convergence in both $\beta$ and $\tau$. With `PrimitiveAction` the time-step
error scales as $\tau^2$, and with `ExtrapolatedAction` as $\tau^6$ or better.

## Rotational structure and the Bijl-Feynman spectrum

For a fluid of linear rotors the collective modes carry an angular momentum $l$ on top of
the wave vector $\mathbf k$. {py:class}`~pigs.RotationalPairCorrelation` and
{py:class}`~pigs.RotationalStructureFactor` measure the correlations in real and reciprocal
space, and {py:func}`pigs.analysis.feynman_spectrum` turns the latter into excitation
energies.

### Definitions

**Rotational pair correlation.** For every ordered pair $i\ne j$, with
$\mathbf r_{ij}=\mathbf x_i-\mathbf x_j$ (minimum image), $r=\lvert\mathbf r_{ij}\rvert$ and
$\hat{\mathbf r}=\mathbf r_{ij}/r$, the observable `g_rot` is the histogram in $r$ of

$$
(4\pi)^{3/2}\,\Phi_{l_1l_2l}(\mathbf u_i,\mathbf u_j,\hat{\mathbf r}),\qquad
\Phi_{l_1l_2l}(\mathbf a,\mathbf b,\mathbf c)=\sum_{m_1m_2}
\langle l_1m_1\,l_2m_2|\,l,\,m_1{+}m_2\rangle\,
Y_{l_1m_1}^*(\mathbf a)\,Y_{l_2m_2}^*(\mathbf b)\,Y_{l,m_1+m_2}(\hat{\mathbf c}),
$$

divided by $N(N-1)$ and the shell volume (and by $V$ in a fully periodic box, as for
$g(r)$), so that the channel $g_{000}$ is exactly $g(r)$. $Y_{lm}$ are spherical harmonics
with the Condon-Shortley phase and $\langle\cdot|\cdot\rangle$ are Clebsch-Gordan
coefficients. Each channel is invariant under a global rotation of positions and
orientations. Values are complex in general: `means["g_rot"][0]` is the real part and
`[1]` the imaginary part, indexed by channel in the order of `observable.channels`. For an
ideal gas every channel except $(0,0,0)$ averages to zero, so the others measure the
correlations that interactions create. Examples: $\Phi_{110}\propto-\mathbf u_i\cdot\mathbf
u_j$ (relative alignment) and $\Phi_{112}\propto 3(\mathbf u_i\cdot\hat{\mathbf r})(\mathbf
u_j\cdot\hat{\mathbf r})-\mathbf u_i\cdot\mathbf u_j$ (the dipolar angular structure).

**Rotational structure factor.** With harmonic indices $a=(l_a,m_a)$, $l_a\le l_{\max}$, the
rotational density at wave vector $\mathbf k$ is

$$
\rho_{lm}(\mathbf k)=\sum_{i=1}^N e^{-i\mathbf k\cdot\mathbf x_i}\,Y_{lm}(R_{\mathbf k}\mathbf u_i),
$$

where $R_{\mathbf k}$ is a rotation taking $\hat{\mathbf k}$ to the $z$ axis, so that $m$ is the
angular momentum about $\mathbf k$. The observable is

$$
S_{ab}(k)=\frac1N\,\big\langle\rho_a(\mathbf k)^*\rho_b(\mathbf k)\big\rangle\,\delta_{m_am_b},
$$

measured at the centre slice and averaged over all allowed wave vectors
$\mathbf k=2\pi(n_1/L_1,n_2/L_2,n_3/L_3)\ne0$ of each of the `n_shells` smallest distinct
$\lvert\mathbf k\rvert$ (6, 12, 8, 6, 24 vectors for the first five shells of a cubic box).
Elements with $m_a\ne m_b$ depend on how $R_{\mathbf k}$ is fixed about $z$ and vanish on
average in an isotropic fluid, so the observable sets them to zero. The matrix is
Hermitian and positive semi-definite. For $l_{\max}=0$ it is $S_{00}=S(k)/4\pi$ with the
ordinary structure factor $S(k)$; an ideal gas gives $S_{ab}=\delta_{ab}/4\pi$.

The system must be 3D with every dimension periodic.

**Bijl-Feynman spectrum.** The single-mode approximation takes $\sum_a c_a\rho_a(\mathbf
k)\lvert0\rangle$ as a trial excited state. Minimising the energy over $c$ gives the
generalised eigenproblem

$$
F\,\mathbf c = E\,S\,\mathbf c,\qquad
F_{ab}=\delta_{ab}\,\frac{\lambda k^2+B\,l_a(l_a+1)}{4\pi},
$$

per shell, with $\lambda=\hbar^2/2m$ and $B=\hbar^2/2I$. For $l_{\max}=0$ this is the
Bijl-Feynman formula $E(k)=\lambda k^2/S(k)$, and for an ideal gas it returns the free
energies $\lambda k^2+B\,l(l+1)$. The $n_h=(l_{\max}+1)^2$ eigenvalues per shell are the
branches.

### Workflow

1. Add the two observables to the simulation and run many blocks.
2. Average the block means, `m = np.mean([b.means["s_k_rot"] for b in blocks], axis=0)`.
   The result is a **real** array of shape `(2, n_shells, n_h, n_h)`.
3. Make the complex matrix, `s = m[0] + 1j * m[1]`, shape `(n_shells, n_h, n_h)`.
4. Call `feynman_spectrum(s, structure_factor.k, lam, B)`. The shell radii `k` come from the
   observable (keep a reference to it). The result has shape `(n_shells, n_h)`, ascending
   within each shell.

```python
import pigs
from pigs.analysis import feynman_spectrum

system = pigs.System(
    n_particles=4,
    translation=pigs.Translation(ndim=3, lam=0.5, boundary=pigs.PeriodicBox(4.0)),
    rotation=pigs.LinearRotor(B=1.0),
)
s_k = pigs.RotationalStructureFactor(n_shells=2, l_max=1)
sim = pigs.Simulation(
    system,
    potential=pigs.Potential(),  # free rotors: only to show the workflow
    trial=pigs.ConstantTrial(),
    grid=pigs.TimeGrid(beta=0.25, n_slices=9),
    observables=[s_k],
    rng=pigs.default_rng(3),
    initial=lambda system, rng: (rng.uniform(0, 4.0, (4, 3)), rng.normal(size=(4, 3))),
)
sim.equilibrate(20, tune=True)
blocks = list(sim.run(n_blocks=8, sweeps_per_block=5))

m = np.mean([b.means["s_k_rot"] for b in blocks], axis=0)  # real, (2, n_shells, n_h, n_h)
s = m[0] + 1j * m[1]
print(s_k.k, s_k.n_vectors)  # shell radii |k| and the vectors averaged in each
print(feynman_spectrum(s, s_k.k, lam=0.5, B=1.0).round(2))

# The exact ideal-gas matrix, delta_ab / 4 pi, gives the free energies lam k^2 + B l (l + 1):
ideal = np.tile(np.eye(4) / (4 * np.pi), (2, 1, 1))
print(feynman_spectrum(ideal, s_k.k, lam=0.5, B=1.0).round(2))
```

### Caveats

- **Isotropy.** $F$ is diagonal only for an orientationally isotropic fluid, with a uniform
  single-particle orientation distribution. In a polarised or ordered phase (for example in
  a strong field) the exact $F$ is not diagonal and depends on the angle between
  $\mathbf k$ and the polar axis. The result is then wrong, not merely approximate.
- **Only the box's $k$ shells.** $E(k)$ exists at the wave vectors $2\pi(n_1/L_1,\ldots)$
  allowed by the periodic box. A finer $k$ grid needs a larger box.
- **A single configuration gives a singular matrix.** For one configuration and one wave
  vector $S$ is a rank-one outer product, and a shell average has rank at most the number
  of its vectors, so the matrix of a single configuration cannot be inverted.
  {py:func}`~pigs.analysis.feynman_spectrum` needs a positive definite matrix and raises a
  `LinAlgError` otherwise. Use block means over many configurations. Near-null directions
  of a noisy $S$ give meaningless energies.
- **A single-mode energy.** It is an upper bound on the lowest excitation of the density
  mode, not an exact excitation energy.
- **Shapes.** `s` must be `(n_shells, n_h, n_h)` with $n_h=(l_{\max}+1)^2$ a perfect square,
  and `k` of shape `(n_shells,)`; otherwise `ValueError`. `s` is made Hermitian before use.
