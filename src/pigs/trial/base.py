"""Trial wavefunction containers.

A :class:`TrialWavefunction` is a Jastrow form with one- and two-body terms,
``ln Psi = sum_i f(x_i, u_i) + sum_{i<j} w(dr_ij, u_i, u_j)``. It mirrors
:class:`~pigs.potentials.base.Potential`: the value functions have the same signatures as
potential terms, and each comes with a function giving its derivatives. All must be
``@numba.njit``-compilable::

    one_body(x, u, p, species_p, params) -> float
        f for particle p: x has length d (0 if translation is absent), u length 3 (or 0).
    one_body_derivs(x, u, p, species_p, params, grad_x, grad_u) -> (lap_x, lap_u)
        ADDS grad_x f (length d) to grad_x and the tangential gradient grad_S f on the unit
        sphere (length 3, perpendicular to u) to grad_u; returns the Laplacian nabla_x^2 f
        and the Laplace-Beltrami operator nabla_S^2 f.
    pair(dr, ui, uj, i, j, species_i, species_j, params) -> float
        w for the pair (i, j); dr = x_i - x_j (minimum image). Must be symmetric:
        w(dr, ui, uj, i, j, si, sj) == w(-dr, uj, ui, j, i, sj, si).
    pair_derivs(dr, ui, uj, i, j, species_i, species_j, params,
                grad_dr, grad_ui, grad_uj) -> (lap_dr, lap_ui, lap_uj)
        ADDS grad_dr w to grad_dr (so grad_{x_i} w = grad_dr, grad_{x_j} w = -grad_dr) and
        the tangential gradients with respect to ui and uj to grad_ui and grad_uj; returns
        nabla_dr^2 w (= nabla_{x_i}^2 w = nabla_{x_j}^2 w) and the Laplace-Beltrami
        operators with respect to ui and uj.

The derivative functions add into their gradient buffers (``+=``), which the caller has
zeroed, so composed terms chain without temporaries; a single term may also assign.

The library builds the compiled ``log_ratio`` and ``kinetic_local`` kernels from these
(:func:`pigs.trial.kernels.make_trial_kernels`), adds the potential at the end slice to
form the local energy, and owns the mixed-estimator convention.
:class:`CustomTrial` supplies those two kernels directly, for trial wavefunctions that
are not one- plus two-body.

Terms can also be written in C++ (:meth:`TrialWavefunction.from_cpp`), and the built-in trial
wavefunctions are C++ terms; they have named parameters
(:class:`~pigs._params.CppParams`) and no Python-callable functions, and multiply with
``@njit`` terms.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple, cast

from numba import njit
from numba.core.dispatcher import Dispatcher

from pigs._cxx import PIGS_TRIAL_TERM, CppTerm, parse_source
from pigs._errmodel import numpy_error_model
from pigs._params import CppParams, get_params, set_params
from pigs.potentials.base import (
    _check_dispatcher,
    _select,
    _sum_one_body,
    _sum_pair,
    _zero_one_body,
    _zero_pair,
)
from pigs.system import System


class TrialTerm(NamedTuple):
    """One term of a :class:`TrialWavefunction`: the user's functions and the pair cutoff.
    The parameters live in :attr:`TrialWavefunction.params`. A C++ term has ``cpp`` set and
    no functions."""

    one_body: Callable | None
    one_body_derivs: Callable | None
    pair: Callable | None
    pair_derivs: Callable | None
    cutoff: float
    name: str | None
    validator: Callable[[System], None] | None
    cpp: CppTerm | None = None


def _one_body_term(f: Callable, df: Callable, index: int | None) -> tuple[Callable, Callable]:
    select = _select(index)

    @njit(nogil=True, forceinline=True)
    def one_body(x: Any, u: Any, p: Any, species_p: Any, params: Any) -> float:
        return f(x, u, p, species_p, select(params))

    @njit(nogil=True, forceinline=True)
    def derivs(
        x: Any, u: Any, p: Any, species_p: Any, params: Any, grad_x: Any, grad_u: Any
    ) -> tuple[float, float]:
        return df(x, u, p, species_p, select(params), grad_x, grad_u)

    return one_body, derivs


def _pair_term(
    f: Callable, df: Callable, cutoff: float, index: int | None
) -> tuple[Callable, Callable]:
    select = _select(index)
    cutoff_sq = cutoff * cutoff
    bounded = math.isfinite(cutoff)

    @njit(nogil=True, forceinline=True)
    def beyond(dr: Any) -> bool:
        if not bounded:
            return False
        r_sq = 0.0
        for a in range(dr.shape[0]):
            r_sq += dr[a] * dr[a]
        return r_sq > cutoff_sq

    @njit(nogil=True, forceinline=True)
    def pair(
        dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
    ) -> float:
        if beyond(dr):
            return 0.0
        return f(dr, ui, uj, i, j, species_i, species_j, select(params))

    @njit(nogil=True, forceinline=True)
    def derivs(
        dr: Any,
        ui: Any,
        uj: Any,
        i: Any,
        j: Any,
        species_i: Any,
        species_j: Any,
        params: Any,
        grad_dr: Any,
        grad_ui: Any,
        grad_uj: Any,
    ) -> tuple[float, float, float]:
        if beyond(dr):
            return 0.0, 0.0, 0.0
        return df(dr, ui, uj, i, j, species_i, species_j, select(params), grad_dr, grad_ui, grad_uj)

    return pair, derivs


def _sum_one_body_derivs(a: Callable, b: Callable) -> Callable:
    @njit(nogil=True, forceinline=True)
    def derivs(
        x: Any, u: Any, p: Any, species_p: Any, params: Any, grad_x: Any, grad_u: Any
    ) -> tuple[float, float]:
        lx_a, lu_a = a(x, u, p, species_p, params, grad_x, grad_u)
        lx_b, lu_b = b(x, u, p, species_p, params, grad_x, grad_u)
        return lx_a + lx_b, lu_a + lu_b

    return derivs


def _sum_pair_derivs(a: Callable, b: Callable) -> Callable:
    @njit(nogil=True, forceinline=True)
    def derivs(
        dr: Any,
        ui: Any,
        uj: Any,
        i: Any,
        j: Any,
        species_i: Any,
        species_j: Any,
        params: Any,
        grad_dr: Any,
        grad_ui: Any,
        grad_uj: Any,
    ) -> tuple[float, float, float]:
        r_a, ui_a, uj_a = a(
            dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
        )
        r_b, ui_b, uj_b = b(
            dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
        )
        return r_a + r_b, ui_a + ui_b, uj_a + uj_b

    return derivs


@njit(nogil=True, forceinline=True)
def _zero_one_body_derivs(
    x: Any, u: Any, p: Any, species_p: Any, params: Any, grad_x: Any, grad_u: Any
) -> tuple[float, float]:
    return 0.0, 0.0


@njit(nogil=True, forceinline=True)
def _zero_pair_derivs(
    dr: Any,
    ui: Any,
    uj: Any,
    i: Any,
    j: Any,
    species_i: Any,
    species_j: Any,
    params: Any,
    grad_dr: Any,
    grad_ui: Any,
    grad_uj: Any,
) -> tuple[float, float, float]:
    return 0.0, 0.0, 0.0


def _chain(
    kernels: list[Callable], zero: Callable, add: Callable[[Callable, Callable], Callable]
) -> Callable:
    if not kernels:
        return zero
    result = kernels[0]
    for k in kernels[1:]:
        result = add(result, k)
    return result


def _combine(terms: tuple[TrialTerm, ...]) -> tuple[Dispatcher, Dispatcher, Dispatcher, Dispatcher]:
    """Combined ``(one_body, one_body_derivs, pair, pair_derivs)`` of a flat tuple of terms.

    Term ``k`` of a product receives ``params[k]``; the kernels are chained pairwise as in
    :func:`pigs.potentials.base._combine`.
    """

    def index(k: int) -> int | None:
        return None if len(terms) == 1 else k

    ones = [
        _one_body_term(
            numpy_error_model(t.one_body), numpy_error_model(t.one_body_derivs), index(k)
        )
        for k, t in enumerate(terms)
        if t.one_body is not None and t.one_body_derivs is not None
    ]
    pairs = [
        _pair_term(numpy_error_model(t.pair), numpy_error_model(t.pair_derivs), t.cutoff, index(k))
        for k, t in enumerate(terms)
        if t.pair is not None and t.pair_derivs is not None
    ]
    return cast(
        tuple[Dispatcher, Dispatcher, Dispatcher, Dispatcher],
        (
            _chain([o[0] for o in ones], _zero_one_body, _sum_one_body),
            _chain([o[1] for o in ones], _zero_one_body_derivs, _sum_one_body_derivs),
            _chain([p[0] for p in pairs], _zero_pair, _sum_pair),
            _chain([p[1] for p in pairs], _zero_pair_derivs, _sum_pair_derivs),
        ),
    )


def _compose(terms: tuple[TrialTerm, ...], params: tuple[Any, ...]) -> TrialWavefunction:
    """The product of ``terms`` whose ``params`` are these arrays (shared, not copied)."""
    result = TrialWavefunction()
    result._set_terms(terms, None)
    result._params = params if len(terms) > 1 else (params[0] if terms else None)
    return result


class TrialWavefunction:
    """Jastrow trial wavefunction with one- and two-body terms (see the module docstring).

    Parameters
    ----------
    one_body, one_body_derivs
        One-body term ``f`` and its derivatives; both or neither.
    pair, pair_derivs
        Pair term ``w`` and its derivatives; both or neither.
    params
        Runtime parameters passed to every function of this term: ``None``, a float64
        array (other numeric values are converted), or a tuple of such arrays.
    name
        Optional label (used in diagnostics).
    cutoff
        Range of the pair term (``inf`` if unbounded); beyond it the term and its
        derivatives are exactly zero. Under periodic boundaries :meth:`validate` requires
        ``cutoff <= L_min / 2`` (minimum image). A pair term that does not go smoothly to
        zero at its cutoff has a kink there, which the local energy cannot represent.
    validator
        Optional ``validator(system)`` that raises if the term does not fit the system.

    Notes
    -----
    ``A * B`` multiplies two trial wavefunctions (adds their ``ln Psi``); as for
    :class:`~pigs.potentials.base.Potential`, the product's ``params`` is the flat tuple
    of each term's ``params``. ``TrialWavefunction()`` has no terms and ``Psi = 1``.

    Attributes
    ----------
    terms
        Flat tuple of :class:`TrialTerm`.
    params
        For one term, that term's ``params``; for a product, the flat tuple of each
        term's ``params``. Change values in place or by assignment (copied into the existing
        buffers; a different structure raises ``ValueError``): nothing recompiles and a
        built ``Simulation`` sees the change. ``A * B`` references the terms' own arrays.
    name
        Label, or ``None``.
    has_one_body, has_pair
        Whether any ``@njit`` term has a one-body or pair function.
    one_body, one_body_derivs, pair, pair_derivs
        Combined compiled kernels of the ``@njit`` terms (C++ terms have none) with the user
        signatures, taking the combined
        :attr:`params`: values and Laplacians are summed over terms, gradients are all
        added into the buffers. The pair kernels apply each term's cutoff. Without such a
        term they return zero (and add nothing).
    """

    def __init__(
        self,
        one_body: Callable | None = None,
        one_body_derivs: Callable | None = None,
        pair: Callable | None = None,
        pair_derivs: Callable | None = None,
        params: Any = None,
        name: str | None = None,
        cutoff: float = float("inf"),
        *,
        validator: Callable[[System], None] | None = None,
    ) -> None:
        for f, df, what in ((one_body, one_body_derivs, "one_body"), (pair, pair_derivs, "pair")):
            if (f is None) != (df is None):
                raise ValueError(f"{what} and {what}_derivs must be given together")
            for g, label in ((f, what), (df, what + "_derivs")):
                if g is not None:
                    _check_dispatcher(g, label)
        if math.isnan(cutoff) or cutoff <= 0:
            raise ValueError(f"cutoff must be > 0, got {cutoff}")
        if math.isfinite(cutoff) and pair is None:
            raise ValueError(f"a finite cutoff needs a pair term, got cutoff={cutoff} and no pair")
        if one_body is None and pair is None:
            terms: tuple[TrialTerm, ...] = ()
        else:
            terms = (
                TrialTerm(one_body, one_body_derivs, pair, pair_derivs, cutoff, name, validator),
            )
        self._set_terms(terms, name)
        self.params = params

    def _set_terms(self, terms: tuple[TrialTerm, ...], name: str | None) -> None:
        self.terms = terms
        self.name = name
        self.has_one_body = any(t.one_body is not None for t in terms)
        self.has_pair = any(t.pair is not None for t in terms)
        self.one_body, self.one_body_derivs, self.pair, self.pair_derivs = _combine(terms)

    def _term_params(self) -> tuple[Any, ...]:
        """Current ``params`` of each term."""
        if len(self.terms) == 1:
            return (self.params,)
        return tuple(self.params) if self.terms else ()

    def __mul__(self, other: TrialWavefunction) -> TrialWavefunction:
        """The product wavefunction (``ln Psi`` of both)."""
        if not isinstance(other, TrialWavefunction):
            return NotImplemented
        return _compose(self.terms + other.terms, self._term_params() + other._term_params())

    @classmethod
    def from_cpp(
        cls,
        source: str,
        params: dict[str, Any] | None = None,
        *,
        cutoff: float = float("inf"),
        name: str | None = None,
        validator: Callable[[System], None] | None = None,
    ) -> TrialWavefunction:
        """A trial wavefunction term written in C++, compiled the first time a simulation
        (or :func:`pigs.testing.check_trial`) needs it and cached on disk.

        ``source`` defines one struct registered with ``PIGS_TRIAL(Name, fields...)`` (see
        the user guide, "Writing terms in C++"); ``params`` maps each field name to a float64
        scalar or array and becomes a :class:`~pigs._params.CppParams`. ``cutoff`` and the
        other arguments are as for :class:`TrialWavefunction`.

        Raises
        ------
        ValueError
            If ``source`` does not register exactly one ``PIGS_TRIAL`` struct, or (when
            compiled) the fields do not match the keys of ``params``.
        """
        result = TrialWavefunction()
        result._init_cpp(parse_source(source, PIGS_TRIAL_TERM), params, cutoff, name, validator)
        return result

    def _init_cpp(
        self,
        term: CppTerm,
        params: dict[str, Any] | None,
        cutoff: float,
        name: str | None,
        validator: Callable[[System], None] | None,
    ) -> None:
        """Make this (empty) trial the single C++ ``term``."""
        if math.isnan(cutoff) or cutoff <= 0:
            raise ValueError(f"cutoff must be > 0, got {cutoff}")
        self._set_terms((TrialTerm(None, None, None, None, cutoff, name, validator, term),), name)
        self._params = CppParams(params)

    def _njit_part(self) -> TrialWavefunction | None:
        """The product of the ``@njit`` terms only (``self`` if all are; ``None`` if none),
        sharing their params."""
        keep = [k for k, t in enumerate(self.terms) if t.cpp is None]
        if not keep:
            return None
        if len(keep) == len(self.terms):
            return self
        params = self._term_params()
        return _compose(tuple(self.terms[k] for k in keep), tuple(params[k] for k in keep))

    _params: Any
    params = property(get_params, set_params)

    def validate(self, system: System) -> None:
        """Check the trial against ``system``; raises ``ValueError`` (or whatever a term's
        validator raises).

        Each term's own validator runs first (so its specific message wins). Then, with a
        translational DOF, every pair term needs ``cutoff <= L_min / 2``, so under
        :class:`~pigs.boundary.PeriodicBox` an unbounded one is rejected. (User C++ terms are
        compiled here, if that has not happened yet, to find out whether they have a pair
        term.)
        """
        from pigs._plugins import term_infos

        infos = term_infos(self, "trial", system)
        for k, t in enumerate(self.terms):
            label = f"trial term {k}" + (f" ({t.name!r})" if t.name else "")
            if t.validator is not None:
                t.validator(system)
            info = infos[k]
            has_pair = t.pair is not None or (info is not None and info["has_pair"])
            if system.translation is not None and has_pair:
                half = system.translation.boundary.min_periodic_length / 2
                if t.cutoff > half:
                    raise ValueError(
                        f"{label}: pair term has cutoff {t.cutoff} > L_min/2 = {half}; "
                        "give it a cutoff <= L_min/2"
                    )


class ConstantTrial(TrialWavefunction):
    """``Psi_T = 1``: no terms."""

    def __init__(self) -> None:
        super().__init__(name="ConstantTrial")


class CustomTrial:
    """Escape hatch for trial wavefunctions that are not one- plus two-body: the user
    supplies the two compiled kernels directly (both ``@njit``, else ``TypeError``)::

        log_ratio(x_end, u_end, p, xp, up, species, params, work) -> float
            ln Psi(new) - ln Psi(old) when particle p of the end slice (x_end (N, d),
            u_end (N, 3)) moves to (xp, up); work is scratch of length d.
        kinetic_local(x_end, u_end, lam, B, species, params) -> float
            sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi, L^2 = -nabla_S^2.

    It cannot be multiplied with other trial wavefunctions.
    """

    def __init__(
        self,
        log_ratio: Callable,
        kinetic_local: Callable,
        params: Any = None,
        name: str | None = None,
        *,
        validator: Callable[[System], None] | None = None,
    ) -> None:
        _check_dispatcher(log_ratio, "log_ratio")
        _check_dispatcher(kinetic_local, "kinetic_local")
        self.log_ratio = log_ratio
        self.kinetic_local = kinetic_local
        self.params = params
        self.name = name
        self.validator = validator

    _params: Any
    params = property(get_params, set_params)

    def validate(self, system: System) -> None:
        """Run the validator, if any."""
        if self.validator is not None:
            self.validator(system)
