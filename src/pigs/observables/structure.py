"""Structural observables, normalised by the observable itself (legacy B13).

Both histogram distances ``r`` into ``n_bins`` equal bins on ``[0, r_max]`` (distances
beyond ``r_max`` are dropped) and divide each bin by its shell volume
``V_d(r_hi) - V_d(r_lo)``, with ``V_d(r) = pi**(d/2) / Gamma(d/2 + 1) * r**d`` the volume of
a ``d``-ball (``d = system.ndim``). Distances are minimum-image
(``view.displacement``). Under a periodic dimension, :meth:`bind` raises ``ValueError``
if ``r_max`` exceeds half the smallest periodic box length (shells beyond it are cut by
the box). :meth:`bind` also raises without a translational DOF, and :meth:`measure`
raises ``RuntimeError`` before :meth:`bind`. The constructors check
that ``r_max`` is finite and > 0 (``ValueError`` naming ``r_max``) and pass ``n_bins``
through ``as_count(n_bins, "n_bins", 1)``; ``shape == (n_bins,)``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from pigs._validation import as_count, finite_scalar, need_translation
from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System


def _check_r_max(r_max: float) -> float:
    r_max = finite_scalar(r_max, "r_max")
    if r_max <= 0.0:
        raise ValueError(f"r_max must be > 0, got {r_max}")
    return r_max


def _shell_volumes(edges: np.ndarray, ndim: int) -> np.ndarray:
    ball = math.pi ** (ndim / 2) / math.gamma(ndim / 2 + 1) * edges**ndim
    return np.diff(ball)


def _bind_geometry(who: str, r_max: float, system: System) -> np.ndarray:
    """Check the translational DOF and the box; return the periodic-dimension mask."""
    need_translation(system, who)
    translation = system.translation
    assert translation is not None  # need_translation raised otherwise
    boundary = translation.boundary
    if r_max > boundary.min_periodic_length / 2:
        raise ValueError(
            f"{who}: r_max = {r_max} exceeds half the smallest periodic box length "
            f"({boundary.min_periodic_length / 2})"
        )
    return boundary.periodic_dims(system.ndim)


def _histogram(r: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.histogram(r, bins=edges)[0].astype(np.float64)


class PairCorrelation(ObservableBase):
    """Pair correlation ``g(r)``, averaged over the ``2 * window + 1`` central slices.

    Each unordered pair ``i < j`` is counted once per slice. With ``n_pairs = N (N-1) / 2``
    and ``shell`` the shell volumes:

    - **every dimension periodic**: ``g = counts / (n_pairs * shell / V)`` with ``V`` the
      box volume, so ``g -> 1`` for an ideal gas;
    - **otherwise** (open or partly open, e.g. a trapped cloud): ``g = counts / (n_pairs *
      shell)``, the pair-distance density: ``sum(g * shell)`` is the fraction of pairs
      closer than ``r_max`` (1 if all are). This is the legacy normalisation with B13
      fixed.

    :meth:`bind` raises ``ValueError`` for ``N < 2`` (no pairs) and if ``2 * window + 1``
    exceeds the number of slices.
    """

    name = "g_r"

    def __init__(self, r_max: float, n_bins: int = 100, window: int = 0) -> None:
        self.r_max = _check_r_max(r_max)
        self.n_bins = as_count(n_bins, "n_bins", 1)
        self.window = as_count(window, "window", 0)
        self.shape = (self.n_bins,)
        self._edges = np.linspace(0.0, self.r_max, self.n_bins + 1)
        #: ``(norm, (i, j))`` from :meth:`bind`: the normalisation and the pair indices.
        self._bound: tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def bin_edges(self) -> np.ndarray:
        """``n_bins + 1`` edges from 0 to ``r_max`` (a copy)."""
        return self._edges.copy()

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        periodic = _bind_geometry("PairCorrelation", self.r_max, system)
        if system.n_particles < 2:
            raise ValueError("PairCorrelation needs at least 2 particles (no pairs otherwise)")
        if 2 * self.window + 1 > grid.n_slices:
            raise ValueError(
                f"window {self.window} needs {2 * self.window + 1} slices, "
                f"the path has {grid.n_slices}"
            )
        n = system.n_particles
        n_slices = 2 * self.window + 1
        shell = _shell_volumes(self._edges, system.ndim)
        translation = system.translation
        assert translation is not None
        if periodic.all():
            volume = float(np.prod(translation.boundary.box_lengths(system.ndim)))
            shell = shell / volume
        i, j = np.triu_indices(n, k=1)
        self._bound = (n_slices * (n * (n - 1) / 2) * shell, (i, j))

    def measure(self, view: PathView) -> np.ndarray:
        if self._bound is None:
            raise RuntimeError("PairCorrelation.measure called before bind")
        norm, (i, j) = self._bound
        x, _ = view.slices(self.window)
        r = np.linalg.norm(view.displacement(x[:, i], x[:, j]), axis=-1)
        return _histogram(r.ravel(), self._edges) / norm


class RadialDensity(ObservableBase):
    """One-body density at the centre slice as a function of ``r = |x - center|``
    (minimum image): ``counts / shell``, so ``sum(rho * shell)`` is the number of
    particles closer than ``r_max`` (``N`` if all are).

    ``center`` defaults to the origin; :meth:`bind` raises ``ValueError`` if its length
    is not ``system.ndim``.
    """

    name = "radial_density"

    def __init__(self, r_max: float, n_bins: int = 100, center: np.ndarray | None = None) -> None:
        self.r_max = _check_r_max(r_max)
        self.n_bins = as_count(n_bins, "n_bins", 1)
        self.center = None if center is None else np.array(center, dtype=np.float64)
        self.shape = (self.n_bins,)
        self._edges = np.linspace(0.0, self.r_max, self.n_bins + 1)
        #: ``(origin, shell volumes)`` from :meth:`bind`.
        self._bound: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def bin_edges(self) -> np.ndarray:
        """``n_bins + 1`` edges from 0 to ``r_max`` (a copy)."""
        return self._edges.copy()

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        _bind_geometry("RadialDensity", self.r_max, system)
        origin = np.zeros(system.ndim) if self.center is None else self.center
        if origin.shape != (system.ndim,):
            raise ValueError(
                f"center must have length {system.ndim} (system.ndim), got shape {origin.shape}"
            )
        self._bound = (origin, _shell_volumes(self._edges, system.ndim))

    def measure(self, view: PathView) -> np.ndarray:
        if self._bound is None:
            raise RuntimeError("RadialDensity.measure called before bind")
        origin, shell = self._bound
        x, _ = view.center()
        r = np.linalg.norm(view.displacement(x, origin), axis=-1)
        return _histogram(r, self._edges) / shell
