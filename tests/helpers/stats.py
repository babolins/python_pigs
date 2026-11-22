"""Statistical assertions for Monte Carlo tests (IMPLEMENTATION_PLAN §0.2).

Conventions shared by every helper:

- ``alpha`` is the false-alarm rate *as if the seed were random*; the default 1e-4
  corresponds to |z| < 3.89. Tests use fixed seeds, so a run is deterministic, but the
  strict threshold means changing the seed almost never turns a correct implementation red.
- Vector-valued tests apply a Holm–Bonferroni correction across components. A test that
  makes ``n`` separate helper calls passes ``alpha=DEFAULT_ALPHA / n`` to each
  (Bonferroni), so the test as a whole keeps its false-alarm rate.
- Correlated samples are never treated as independent: :func:`assert_mean_close` uses a
  binning error for time series, or treats axis 0 as independent replicas. The histogram
  and two-sample tests assume independent samples; thin correlated chains by more than
  ~5 integrated autocorrelation times first.
- Each helper returns a small result record on success and raises ``AssertionError`` with a
  readable diagnosis on failure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats

DEFAULT_ALPHA = 1e-4

#: Significance used by the automated blocking method to decide that blocks have become
#: uncorrelated (Jonsson 2018).
_BLOCKING_SIGNIFICANCE = 0.01
#: A series counts as correlated when its estimated 2*tau_int exceeds this ...
_CORRELATED = 2.0
#: ... and then the chosen block must be at least this many times 2*tau_int long. Both were
#: calibrated on AR(1) series: series that pass have errors within ~5% of the truth.
_PLATEAU_FACTOR = 2.5

# Gauss–Legendre rule used to integrate a pdf over each histogram bin.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def z_critical(alpha: float = DEFAULT_ALPHA) -> float:
    """Two-sided critical |z| for a per-assertion false-alarm rate ``alpha``."""
    return float(stats.norm.isf(alpha / 2))


def holm(pvalues, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Holm–Bonferroni step-down procedure.

    Returns a boolean array, ``True`` where the null hypothesis is rejected, controlling the
    family-wise error rate at ``alpha``.
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    m = p.size
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


# ------------------------------------------------------------------------ binning


@dataclass(frozen=True)
class BinningResult:
    """Standard error of the mean of a correlated series, from blocking analysis."""

    error: float
    #: Blocking level chosen (block size ``2**level``).
    level: int
    #: Number of blocks at that level; the error has about ``n_blocks - 1`` degrees of
    #: freedom.
    n_blocks: int


def binning_analysis(x, *, min_blocks: int = 32) -> BinningResult:
    """Automated blocking analysis (Flyvbjerg–Petersen with Jonsson's stopping rule).

    The series is repeatedly halved by averaging neighbouring pairs. At each level ``k`` the
    lag-1 autocorrelation of the blocks is measured; the chosen level is the first one from
    which all remaining levels are jointly consistent with uncorrelated blocks
    (M. Jonsson, Phys. Rev. E 98, 043304, 2018). An odd trailing element is dropped at each
    level, so no more than one sample per level is lost.

    Raises ``ValueError`` if the blocks only become uncorrelated with fewer than
    ``min_blocks`` left: the error estimate would then be too uncertain to test against.
    """
    y = np.asarray(x, dtype=float).ravel()
    if y.size < 2 * min_blocks:
        raise ValueError(f"binning analysis needs at least {2 * min_blocks} samples")

    size_list: list[int] = []
    variance_list: list[float] = []
    ratios: list[float] = []
    while y.size >= 2:
        d = y - y.mean()
        s = np.mean(d * d)
        gamma = np.sum(d[:-1] * d[1:]) / y.size
        size_list.append(y.size)
        variance_list.append(float(s))
        ratios.append(gamma / s if s > 0 else 0.0)
        half = y.size // 2
        y = 0.5 * (y[0 : 2 * half : 2] + y[1 : 2 * half : 2])

    sizes = np.array(size_list)
    variances = np.array(variance_list)
    # m[k] = sum_{j >= k} n_j rho_j^2 is ~ chi^2 with (levels - k) dof if blocks at levels
    # >= k are uncorrelated.
    terms = sizes * np.array(ratios) ** 2
    m = np.cumsum(terms[::-1])[::-1]
    dof = np.arange(len(sizes), 0, -1)
    threshold = stats.chi2.isf(_BLOCKING_SIGNIFICANCE, dof)
    # The last level always passes: with 2 blocks the lag-1 ratio is exactly -1/2, so
    # m[-1] = 0.5 is below the chi^2_1 threshold.
    level = int(np.argmax(m < threshold))
    if sizes[level] < min_blocks:
        raise ValueError(
            f"series too short for binning: blocks only decorrelate at size {2**level} "
            f"({sizes[level]} blocks < {min_blocks}); run longer or use replicas"
        )
    # Jonsson's rule stops as soon as the residual correlation is insignificant, which
    # leaves the error biased low by a few per cent (~7% at rho = 0.9). One more level
    # halves the bias at the cost of fewer error degrees of freedom.
    if level + 1 < len(sizes) and sizes[level + 1] >= min_blocks:
        level += 1
    n = sizes[level]
    error = float(np.sqrt(variances[level] / (n - 1))) if variances[level] > 0 else 0.0

    # Consistency check: the error implies 2*tau_int = n_samples * error^2 / var. The block
    # length must be well beyond it, or the plateau was never reached (this happens when
    # the series is only a few dozen correlation times long and the lag-1 test has no
    # power at the levels that matter).
    if variances[0] > 0:
        two_tau = sizes[0] * error**2 / (variances[0] * sizes[0] / (sizes[0] - 1))
        if two_tau > _CORRELATED and 2**level < _PLATEAU_FACTOR * two_tau:
            raise ValueError(
                f"series too short for binning: block size {2**level} is not much longer "
                f"than the estimated 2*tau_int = {two_tau:.1f}; run longer or use replicas"
            )
    return BinningResult(error=error, level=level, n_blocks=int(n))


def binning_error(x, *, min_blocks: int = 32) -> float:
    """Standard error of the mean of a (possibly correlated) series; see
    :func:`binning_analysis`."""
    return binning_analysis(x, min_blocks=min_blocks).error


# --------------------------------------------------------------------- mean test


@dataclass(frozen=True)
class MeanTest:
    """Outcome of :func:`assert_mean_close`; arrays for vector-valued samples."""

    mean: np.ndarray
    error: np.ndarray
    expected: np.ndarray
    z: np.ndarray
    pvalue: np.ndarray
    #: Degrees of freedom of each error estimate (blocks − 1, or replicas − 1).
    dof: np.ndarray


def assert_mean_close(
    samples,
    expected,
    alpha: float = DEFAULT_ALPHA,
    *,
    replicas: bool = False,
    rtol: float = 1e-12,
    atol: float = 0.0,
) -> MeanTest:
    """Assert that the mean of ``samples`` is consistent with ``expected``.

    Parameters
    ----------
    samples
        Shape ``(n, *shape)``. By default axis 0 is a time series (possibly correlated) and
        the error comes from :func:`binning_analysis`. With ``replicas=True`` axis 0 indexes
        independent estimates (e.g. per-replica means) and the error is their standard
        error.
    expected
        Broadcastable to ``shape``.
    alpha
        Family-wise false-alarm rate; Holm-corrected across components.
    rtol, atol
        Agreement to within ``atol + rtol * |expected|`` always passes. This is how
        zero-variance samples (e.g. the local energy with the exact trial function) are
        compared exactly instead of dividing by zero. Use ``atol`` when ``expected`` is 0.

    The test statistic ``z = (mean - expected) / error`` is referred to a Student-t
    distribution with the error's degrees of freedom, which compensates for the
    uncertainty of the error estimate itself.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim == 0 or x.shape[0] < 2:
        raise ValueError("need at least 2 samples along axis 0")
    n = x.shape[0]
    flat = x.reshape(n, -1)
    mean = flat.mean(axis=0)
    if replicas:
        error = flat.std(axis=0, ddof=1) / np.sqrt(n)
        dof = np.full(mean.shape, n - 1)
    else:
        results = [binning_analysis(flat[:, c]) for c in range(flat.shape[1])]
        error = np.array([r.error for r in results])
        dof = np.array([max(r.n_blocks - 1, 1) for r in results])
    target = np.broadcast_to(np.asarray(expected, dtype=float), x.shape[1:]).ravel()

    diff = mean - target
    exact = np.abs(diff) <= atol + rtol * np.abs(target)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(error > 0, diff / np.where(error > 0, error, 1.0), np.inf * np.sign(diff))
    z = np.where(exact, 0.0, z)
    pvalue = np.where(exact, 1.0, 2 * stats.t.sf(np.abs(z), dof))
    reject = holm(pvalue, alpha)

    result = MeanTest(
        mean=_shape_like(mean, x.shape[1:]),
        error=_shape_like(error, x.shape[1:]),
        expected=_shape_like(target, x.shape[1:]),
        z=_shape_like(z, x.shape[1:]),
        pvalue=_shape_like(pvalue, x.shape[1:]),
        dof=_shape_like(dof, x.shape[1:]),
    )
    if reject.any():
        kind = "replica" if replicas else "binning"
        lines = [
            (
                f"mean differs from expected (alpha={alpha:g}, {kind} errors, "
                f"Holm-corrected over {reject.size} component(s)):"
            )
        ]
        for c in np.flatnonzero(reject):
            where = f"component {np.unravel_index(c, x.shape[1:])}: " if x.ndim > 1 else ""
            note = "  [zero variance: compared exactly]" if error[c] == 0 else ""
            lines.append(
                f"  {where}mean={mean[c]:.12g} expected={target[c]:.12g} "
                f"error={error[c]:.3g} z={z[c]:.3g} p={pvalue[c]:.3g}{note}"
            )
        raise AssertionError("\n".join(lines))
    return result


def _shape_like(a: np.ndarray, shape: tuple[int, ...]):
    return a.reshape(shape) if shape else a[0]


# ---------------------------------------------------------------- histogram tests


@dataclass(frozen=True)
class ChiSquareTest:
    """Outcome of a χ² goodness-of-fit test after bin merging."""

    statistic: float
    dof: int
    pvalue: float
    n_groups: int
    min_expected: float


def merge_bins(expected, observed, min_expected: float = 5.0):
    """Merge adjacent bins, left to right, until each group expects ``>= min_expected``.

    A short remainder at the right end is merged into the last group. Returns
    ``(expected, observed)`` for the groups. Any partition of the cells is a valid χ²
    test, so merging non-adjacent cells (such as a combined tail bin) is also allowed.
    """
    e_in = np.asarray(expected, dtype=float)
    o_in = np.asarray(observed)
    e_out, o_out = [], []
    e_acc, o_acc = 0.0, 0
    for e, o in zip(e_in, o_in, strict=True):
        e_acc += e
        o_acc += o
        if e_acc >= min_expected:
            e_out.append(e_acc)
            o_out.append(o_acc)
            e_acc, o_acc = 0.0, 0
    if e_acc > 0 or o_acc > 0:
        if e_out:
            e_out[-1] += e_acc
            o_out[-1] += o_acc
        else:
            e_out.append(e_acc)
            o_out.append(o_acc)
    return np.array(e_out), np.array(o_out)


def assert_counts_match(
    counts,
    probs,
    alpha: float = DEFAULT_ALPHA,
    *,
    min_expected: float = 5.0,
    ddof: int = 0,
) -> ChiSquareTest:
    """χ² test that ``counts`` are a multinomial sample with cell probabilities ``probs``.

    Cells are merged (:func:`merge_bins`) until each expects at least ``min_expected``
    counts. A count in a cell of zero probability fails outright. ``ddof`` is the number of
    parameters fitted to the data.
    """
    counts = np.asarray(counts)
    probs = np.asarray(probs, dtype=float)
    if counts.shape != probs.shape:
        raise ValueError("counts and probs must have the same shape")
    if np.any(probs < 0) or abs(probs.sum() - 1.0) > 1e-6:
        raise ValueError(f"probs must be non-negative and sum to 1 (sum={probs.sum():.9g})")
    probs = probs / probs.sum()
    n = counts.sum()

    impossible = (probs == 0) & (counts > 0)
    if impossible.any():
        cells = np.flatnonzero(impossible).tolist()
        raise AssertionError(f"histogram has counts in cells with zero expected count: {cells}")
    keep = probs > 0
    expected, observed = merge_bins(n * probs[keep], counts[keep], min_expected)
    dof = len(expected) - 1 - ddof
    if dof < 1:
        raise ValueError(f"too few samples for a chi-square test ({len(expected)} group(s))")
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    pvalue = float(stats.chi2.sf(statistic, dof))
    result = ChiSquareTest(statistic, dof, pvalue, len(expected), float(expected.min()))
    if pvalue < alpha:
        worst = np.argsort(-((observed - expected) ** 2 / expected))[:3]
        detail = ", ".join(f"group {g}: obs={observed[g]} exp={expected[g]:.1f}" for g in worst)
        raise AssertionError(
            f"histogram does not match the distribution: chi2={statistic:.1f}, dof={dof}, "
            f"p={pvalue:.3g} < alpha={alpha:g}; largest deviations: {detail}"
        )
    return result


def assert_hist_matches(
    samples,
    dist,
    bins,
    alpha: float = DEFAULT_ALPHA,
    *,
    kind: str = "cdf",
    normalize: bool = False,
    min_expected: float = 5.0,
) -> ChiSquareTest:
    """χ² test of independent ``samples`` against a distribution, over the bin ``edges``.

    Parameters
    ----------
    dist
        With ``kind="cdf"``: a callable CDF or anything with a ``.cdf`` method (such as a
        frozen ``scipy.stats`` distribution). With ``kind="pdf"``: a callable density or
        anything with a ``.pdf`` method; it is integrated over each bin by Gauss–Legendre
        quadrature.
    bins
        Bin edges. Mass outside ``[bins[0], bins[-1]]`` forms one extra tail cell, so the
        tails are tested too.
    normalize
        Only for ``kind="pdf"``: rescale the density to integrate to 1 over the binned
        range (for densities known up to a constant, such as ``exp(log_density)``). The
        support is then the binned range, and any sample outside it fails.
    """
    x = np.asarray(samples, dtype=float).ravel()
    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("bins must be strictly increasing edges")

    if kind == "cdf":
        cdf = _method(dist, "cdf")
        f = np.asarray(cdf(edges), dtype=float)
        p_in = np.diff(f)
        p_tail = f[0] + (1.0 - f[-1])
    elif kind == "pdf":
        pdf = _method(dist, "pdf")
        p_in = _integrate_bins(pdf, edges)
        if normalize:
            p_in = p_in / p_in.sum()
            p_tail = 0.0
        else:
            p_tail = max(1.0 - p_in.sum(), 0.0)
    else:
        raise ValueError("kind must be 'cdf' or 'pdf'")

    counts_in, _ = np.histogram(x, edges)
    outside = x.size - counts_in.sum()
    if outside and p_tail == 0:
        raise AssertionError(
            f"{outside} sample(s) outside [{edges[0]:g}, {edges[-1]:g}], where the "
            "distribution has no mass"
        )
    counts = np.append(counts_in, outside)
    probs = np.append(p_in, p_tail)
    return assert_counts_match(counts, probs, alpha, min_expected=min_expected)


def _method(dist, name: str) -> Callable:
    return getattr(dist, name) if hasattr(dist, name) else dist


def _integrate_bins(pdf: Callable, edges: np.ndarray) -> np.ndarray:
    lo, hi = edges[:-1, None], edges[1:, None]
    half = 0.5 * (hi - lo)
    pts = 0.5 * (hi + lo) + half * _GL_NODES[None, :]
    vals = np.asarray(pdf(pts.ravel()), dtype=float).reshape(pts.shape)
    return (half[:, 0]) * (vals @ _GL_WEIGHTS)


# ------------------------------------------------------------ symmetry of a table


@dataclass(frozen=True)
class SymmetryTest:
    """Outcome of :func:`assert_symmetric_counts` (Bowker's test)."""

    statistic: float
    dof: int
    pvalue: float


def assert_symmetric_counts(
    table, alpha: float = DEFAULT_ALPHA, *, min_pair_count: int = 10
) -> SymmetryTest:
    """Bowker's test that a square table of counts ``table[i, j]`` is symmetric.

    Use it for detailed-balance checks: if ``old`` is drawn from a density that is uniform
    on a region and ``new`` from a proposal ``T(old -> new)``, the binned pairs
    ``(old, new)`` that stay in the region have a symmetric joint distribution exactly
    when ``T`` is symmetric. The pairs must be independent.

    The statistic ``sum_{i<j} (n_ij - n_ji)^2 / (n_ij + n_ji)`` is χ² with one degree of
    freedom per pair used. Pairs with ``n_ij + n_ji < min_pair_count`` are left out:
    given its total, ``n_ij`` is binomial with p = 1/2 under symmetry, so selecting pairs
    by their totals does not bias the test.
    """
    t = np.asarray(table)
    if t.ndim != 2 or t.shape[0] != t.shape[1]:
        raise ValueError(f"table must be square, got shape {t.shape}")
    upper = np.triu_indices(t.shape[0], k=1)
    a, b = t[upper].astype(float), t.T[upper].astype(float)
    use = a + b >= min_pair_count
    if not use.any():
        raise ValueError(f"no pair of cells has at least {min_pair_count} counts")
    statistic = float(np.sum((a[use] - b[use]) ** 2 / (a[use] + b[use])))
    dof = int(use.sum())
    pvalue = float(stats.chi2.sf(statistic, dof))
    if pvalue < alpha:
        contrib = np.where(use, (a - b) ** 2 / np.maximum(a + b, 1), 0)
        worst = np.argsort(-contrib)[:3]
        detail = ", ".join(
            f"({upper[0][w]},{upper[1][w]}): {int(a[w])} vs {int(b[w])}" for w in worst
        )
        raise AssertionError(
            f"table is not symmetric: chi2={statistic:.1f}, dof={dof}, p={pvalue:.3g} < "
            f"alpha={alpha:g}; largest asymmetries: {detail}"
        )
    return SymmetryTest(statistic, dof, pvalue)


# ------------------------------------------------------------ two-sample tests


@dataclass(frozen=True)
class TwoSampleTest:
    statistic: float
    pvalue: float
    method: str


def assert_same_distribution(
    a, b, alpha: float = DEFAULT_ALPHA, *, method: str = "ks"
) -> TwoSampleTest:
    """Two-sample test that independent samples ``a`` and ``b`` share a distribution.

    ``method="ks"``: two-sample Kolmogorov–Smirnov (sensitive to any difference in shape).
    ``method="welch"``: Welch's t-test on the means (more powerful for a shift; use it to
    compare per-replica means from two codes). Two zero-variance samples are compared
    exactly.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if method == "ks":
        ks = stats.ks_2samp(a, b)
        statistic, pvalue = float(ks.statistic), float(ks.pvalue)
    elif method == "welch":
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            same = np.isclose(a[0], b[0], rtol=1e-12, atol=0.0)
            statistic, pvalue = (0.0, 1.0) if same else (np.inf, 0.0)
        else:
            welch = stats.ttest_ind(a, b, equal_var=False)
            statistic, pvalue = float(welch.statistic), float(welch.pvalue)
    else:
        raise ValueError("method must be 'ks' or 'welch'")
    if pvalue < alpha:
        raise AssertionError(
            f"samples differ ({method}): statistic={statistic:.4g}, p={pvalue:.3g} < "
            f"alpha={alpha:g}; means {a.mean():.6g} vs {b.mean():.6g}"
        )
    return TwoSampleTest(statistic, pvalue, method)
