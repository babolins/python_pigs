"""Rotational pair correlations of linear rotors (3D translation plus orientation)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from pigs._validation import as_count, need_rotation
from pigs.observables._harmonics import clebsch_gordan, harmonic_index, spherical_harmonics
from pigs.observables.base import ObservableBase
from pigs.observables.structure import _bind_geometry, _check_r_max, _shell_volumes

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System

_FOUR_PI_32 = (4.0 * math.pi) ** 1.5


def _channel_list(l_max: int) -> list[tuple[int, int, int]]:
    """All ``(l1, l2, l)`` with ``l1, l2 <= l_max`` and ``|l1 - l2| <= l <= l1 + l2``."""
    return [
        (l1, l2, l)
        for l1 in range(l_max + 1)
        for l2 in range(l_max + 1)
        for l in range(abs(l1 - l2), l1 + l2 + 1)
    ]


def _coupling_terms(
    channels: list[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten the ``(m1, m2)`` sums of all channels into term arrays.

    Returns ``(offsets, i1, i2, i3, cg)``: the terms of channel ``k`` are the slice
    ``offsets[k]:offsets[k + 1]``; ``i1, i2, i3`` are the harmonic indices of
    ``(l1, m1)``, ``(l2, m2)``, ``(l, m1 + m2)`` and ``cg`` the Clebsch-Gordan coefficient.
    """
    offsets = [0]
    i1: list[int] = []
    i2: list[int] = []
    i3: list[int] = []
    cg: list[float] = []
    for l1, l2, l in channels:
        for m1 in range(-l1, l1 + 1):
            for m2 in range(-l2, l2 + 1):
                m = m1 + m2
                if abs(m) > l:
                    continue
                i1.append(harmonic_index(l1, m1))
                i2.append(harmonic_index(l2, m2))
                i3.append(harmonic_index(l, m))
                cg.append(clebsch_gordan(l1, m1, l2, m2, l, m))
        offsets.append(len(cg))
    return (
        np.array(offsets),
        np.array(i1),
        np.array(i2),
        np.array(i3),
        np.array(cg, dtype=np.float64),
    )


class RotationalPairCorrelation(ObservableBase):
    r"""Rotational pair correlations ``g_{l1 l2 l}(r)`` of linear rotors, centre slice.

    For every ordered pair of particles :math:`i \neq j` let
    :math:`\mathbf{r}_{ij} = \mathbf{x}_i - \mathbf{x}_j` (minimum image),
    :math:`r = |\mathbf{r}_{ij}|` and :math:`\hat{\mathbf{r}} = \mathbf{r}_{ij} / r`. The
    observable is the histogram in :math:`r` of

    .. math::

        (4\pi)^{3/2} \, \Phi_{l_1 l_2 l}(\mathbf{u}_i, \mathbf{u}_j, \hat{\mathbf{r}}),
        \qquad
        \Phi_{l_1 l_2 l}(\mathbf{a}, \mathbf{b}, \mathbf{c}) =
        \sum_{m_1 m_2} \langle l_1 m_1 l_2 m_2 | l, m_1 + m_2 \rangle\,
        Y_{l_1 m_1}^*(\mathbf{a})\, Y_{l_2 m_2}^*(\mathbf{b})\, Y_{l, m_1 + m_2}(\mathbf{c}),

    where :math:`\mathbf{u}_i` is the orientation of particle :math:`i` (the ``l1``
    index belongs to particle :math:`i`, ``l2`` to :math:`j`), :math:`Y_{lm}` are the
    spherical harmonics and :math:`\langle \cdot | \cdot \rangle` the Clebsch-Gordan
    coefficients (Condon-Shortley phase). Each channel is invariant under a global
    rotation of all positions and orientations. A pair at zero distance has no bond
    direction; it contributes the average over directions of :math:`Y_{lm}(\hat{\mathbf{r}})`,
    so only channels with ``l = 0`` see it. The values are complex in general; the
    result separates real and imaginary parts.

    The distances are binned into ``n_bins`` equal bins on ``[0, r_max]`` (pairs beyond
    ``r_max`` are dropped) and each bin is divided by the ordered-pair count and the shell
    volume, as for :class:`~pigs.PairCorrelation` but with ``N (N - 1)`` ordered pairs:

    - **every dimension periodic**: divide by ``N (N - 1) * shell / V`` with ``V`` the box
      volume, so that for an ideal gas ``g_000 = 1``;
    - **otherwise**: divide by ``N (N - 1) * shell`` (the pair-distance density).

    The channel ``(0, 0, 0)`` is exactly :class:`~pigs.PairCorrelation` (zero imaginary
    part). For uncorrelated positions and orientations (an ideal gas) every other channel
    averages to zero, so the observable measures the rotational correlations that remain
    in an interacting system. It is the input to rotational structure analysis.

    Only the centre slice is measured. :meth:`bind` raises ``ValueError`` unless the
    system has three translational dimensions and a rotor, for ``N < 2``, and if
    ``r_max`` exceeds half the smallest periodic box length. :meth:`measure` raises
    ``RuntimeError`` before :meth:`bind`.

    Parameters
    ----------
    r_max : float
        Largest distance, finite and > 0.
    n_bins : int, default 100
        Number of distance bins (>= 1).
    l_max : int, default 2
        Largest angular momentum ``l1``, ``l2`` of the channels (>= 0).

    Attributes
    ----------
    channels : list of tuple of int
        The channels ``(l1, l2, l)`` with ``0 <= l1, l2 <= l_max`` and
        ``|l1 - l2| <= l <= l1 + l2``, in the order of nested loops over ``l1``, ``l2``,
        ``l`` (outermost first); 19 channels for ``l_max = 2``.
    shape : tuple of int
        ``(2, n_channels, n_bins)``: index 0 holds the real parts, index 1 the imaginary
        parts.
    """

    name = "g_rot"

    def __init__(self, r_max: float, n_bins: int = 100, l_max: int = 2) -> None:
        self.r_max = _check_r_max(r_max)
        self.n_bins = as_count(n_bins, "n_bins", 1)
        self.l_max = as_count(l_max, "l_max", 0)
        self.channels = _channel_list(self.l_max)
        self.shape = (2, len(self.channels), self.n_bins)
        self._edges = np.linspace(0.0, self.r_max, self.n_bins + 1)
        self._terms = _coupling_terms(self.channels)
        #: ``(norm, (i, j))`` from :meth:`bind`: normalisation per bin and pair indices.
        self._bound: tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def bin_edges(self) -> np.ndarray:
        """``n_bins + 1`` edges from 0 to ``r_max`` (a copy)."""
        return self._edges.copy()

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        periodic = _bind_geometry("RotationalPairCorrelation", self.r_max, system)
        need_rotation(system, "RotationalPairCorrelation")
        if system.ndim != 3:
            raise ValueError(f"RotationalPairCorrelation needs 3D, got {system.ndim}D")
        n = system.n_particles
        if n < 2:
            raise ValueError("RotationalPairCorrelation needs at least 2 particles")
        shell = _shell_volumes(self._edges, 3)
        translation = system.translation
        assert translation is not None
        if periodic.all():
            shell = shell / float(np.prod(translation.boundary.box_lengths(3)))
        i, j = np.nonzero(~np.eye(n, dtype=bool))  # ordered pairs i != j
        self._bound = (n * (n - 1) * shell, (i, j))

    def measure(self, view: PathView) -> np.ndarray:
        if self._bound is None:
            raise RuntimeError("RotationalPairCorrelation.measure called before bind")
        norm, (i, j) = self._bound
        x, u = view.center()
        d = view.displacement(x[i], x[j])
        r = np.linalg.norm(d, axis=-1)
        # np.histogram semantics: [0, r_max] with the last bin closed
        keep = r <= self.r_max
        bins = np.minimum(np.searchsorted(self._edges, r, side="right") - 1, self.n_bins - 1)
        offsets, i1, i2, i3, cg = self._terms
        y_u = spherical_harmonics(self.l_max, u)
        # The coupled l reaches 2 l_max. Coincident particles (the default initial
        # configuration puts all of them at the origin) have no bond direction: use the
        # average of Y_lm over directions, delta_l0 Y_00, which keeps g_000 = g(r).
        r_kept = r[keep]
        coincident = r_kept == 0.0
        rhat = d[keep] / np.where(coincident, 1.0, r_kept)[:, None]
        y_r = spherical_harmonics(2 * self.l_max, rhat)
        y_r[coincident] = 0.0
        y_r[coincident, 0] = 1.0 / math.sqrt(4.0 * math.pi)
        terms = cg * np.conj(y_u[i[keep]][:, i1]) * np.conj(y_u[j[keep]][:, i2]) * y_r[:, i3]
        phi = _FOUR_PI_32 * np.add.reduceat(terms, offsets[:-1], axis=1)  # (pairs, channels)
        n_channels = len(self.channels)
        flat = (np.arange(n_channels) * self.n_bins)[None, :] + bins[keep][:, None]
        out = np.empty(self.shape)
        for part, values in enumerate((phi.real, phi.imag)):
            counts = np.bincount(
                flat.ravel(), weights=values.ravel(), minlength=n_channels * self.n_bins
            )
            out[part] = counts.reshape(n_channels, self.n_bins) / norm
        return out
