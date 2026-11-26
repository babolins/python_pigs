"""Potential definitions.

User functions must be ``@numba.njit``-compilable and have these signatures::

    one_body(x, u, p, species_p, params) -> float
    pair(dr, ui, uj, i, j, species_i, species_j, params) -> float

``x``/``u`` are the position (length d) and orientation (length 3, or 0 if absent) of one
particle; ``dr`` is the minimum-image displacement ``x_i - x_j`` supplied by the boundary.
``pair`` must be symmetric under ``i <-> j`` (checked by
:func:`pigs.testing.check_potential`, not on every call). ``params`` is
``None``, a float64 array, or a tuple of float64 arrays (other numeric values are
converted; anything else raises ``TypeError``); it is passed at runtime, so changing
values (in place, ``params[0] = 2.0``, or by assignment, which copies into the existing
buffers) does not trigger recompilation.

A :class:`Potential` exposes combined compiled kernels ``one_body`` and ``pair`` with the
same signatures, taking the potential's ``params``; the energy layer
(:mod:`pigs.potentials.kernels`) calls those, never the user functions directly.

Terms can also be written in C++ (:meth:`Potential.from_cpp`, :meth:`CustomPotential.from_cpp`)
and the built-in potentials are C++ terms. Such a term has named parameters
(:class:`~pigs._params.CppParams`) and no Python-callable ``one_body`` / ``pair``; one
potential may mix ``@njit``, built-in and user C++ terms.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, cast

from numba import njit
from numba.core.dispatcher import Dispatcher

from pigs._cxx import PIGS_CUSTOM_POTENTIAL, PIGS_POTENTIAL_TERM, CppTerm, parse_source
from pigs._errmodel import numpy_error_model
from pigs._params import CppParams, get_params, set_params
from pigs.system import System


class PotentialTerm(NamedTuple):
    """One term of a :class:`Potential`: the user's functions and how to treat them. The
    parameters are not part of a term: :attr:`Potential.params` is their only home. A C++
    term has ``cpp`` set and no ``one_body`` / ``pair``."""

    one_body: Callable | None  # a numba Dispatcher
    pair: Callable | None
    cutoff: float
    images: Literal["minimum", "included"]
    name: str | None
    validator: Callable[[System], None] | None
    cpp: CppTerm | None = None


def _check_dispatcher(f: object, what: str) -> None:
    if not isinstance(f, Dispatcher):
        raise TypeError(
            f"{what} must be a numba @njit function, got {getattr(f, '__qualname__', f)!r}"
            f" ({type(f).__name__})"
        )


def _select(index: int | None) -> Callable:
    """Compiled ``params -> params[index]``; the identity for ``index=None``.

    ``index`` is a closure constant, so indexing a heterogeneous tuple compiles.
    """
    if index is None:
        return njit(nogil=True, forceinline=True)(lambda params: params)
    return njit(nogil=True, forceinline=True)(lambda params: params[index])


def _one_body_term(f: Callable, index: int | None) -> Callable:
    select = _select(index)

    @njit(nogil=True, forceinline=True)
    def one_body(x: Any, u: Any, p: Any, species_p: Any, params: Any) -> float:
        return f(x, u, p, species_p, select(params))

    return one_body


def _pair_term(f: Callable, cutoff: float) -> Callable:
    """A pair term as a kernel taking the term's own ``params``."""
    cutoff_sq = cutoff * cutoff
    bounded = math.isfinite(cutoff)

    @njit(nogil=True, forceinline=True)
    def pair(
        dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
    ) -> float:
        if bounded:
            r_sq = 0.0
            for a in range(dr.shape[0]):
                r_sq += dr[a] * dr[a]
            if r_sq > cutoff_sq:
                return 0.0
        return f(dr, ui, uj, i, j, species_i, species_j, params)

    return pair


def _sum_one_body(a: Callable, b: Callable) -> Callable:
    @njit(nogil=True, forceinline=True)
    def one_body(x: Any, u: Any, p: Any, species_p: Any, params: Any) -> float:
        return a(x, u, p, species_p, params) + b(x, u, p, species_p, params)

    return one_body


def _sum_pair(a: Callable, b: Callable) -> Callable:
    @njit(nogil=True, forceinline=True)
    def pair(
        dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
    ) -> float:
        return a(dr, ui, uj, i, j, species_i, species_j, params) + b(
            dr, ui, uj, i, j, species_i, species_j, params
        )

    return pair


def _sum_pair_split(a: Callable, b: Callable) -> Callable:
    """Sum of two pair kernels; their ``params`` come as a 2-tuple ``(pa, pb)``."""

    @njit(nogil=True, forceinline=True)
    def pair(
        dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
    ) -> float:
        return a(dr, ui, uj, i, j, species_i, species_j, params[0]) + b(
            dr, ui, uj, i, j, species_i, species_j, params[1]
        )

    return pair


def _sum_select(a: Callable, b: Callable) -> Callable:
    return njit(nogil=True, forceinline=True)(lambda params: (a(params), b(params)))


@njit(nogil=True, forceinline=True)
def _zero_one_body(x: Any, u: Any, p: Any, species_p: Any, params: Any) -> float:
    return 0.0


@njit(nogil=True, forceinline=True)
def _zero_pair(
    dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
) -> float:
    return 0.0


class _Combined(NamedTuple):
    """The compiled kernels of a flat tuple of terms (:func:`_combine`)."""

    one_body: Dispatcher
    pair: Dispatcher
    pair_split: Dispatcher
    pair_params: Dispatcher


def _combine(terms: tuple[PotentialTerm, ...]) -> _Combined:
    """Combined kernels of a flat tuple of terms.

    Term ``k`` of a sum receives ``params[k]``. Each term gets its own small kernel, and
    the kernels are chained pairwise: Numba compiles that without its experimental
    first-class-function support, which a tuple of dispatchers would need.

    The pair kernel is built in two parts: ``pair_split`` takes the parameters that
    ``pair_params(params)`` selects (the pair terms' own, as nested 2-tuples for a sum),
    and ``pair`` is their composition. A caller looping over pairs selects once, outside
    the loop: indexing a tuple of arrays inside the per-pair kernel costs atomic reference
    counting on every pair.
    """

    def index(k: int) -> int | None:
        return None if len(terms) == 1 else k

    one_body = _zero_one_body
    for k, t in enumerate(terms):
        if t.one_body is not None:
            term = _one_body_term(numpy_error_model(t.one_body), index(k))
            one_body = term if one_body is _zero_one_body else _sum_one_body(one_body, term)
    pair_split, pair_params = _zero_pair, _select(None)
    for k, t in enumerate(terms):
        if t.pair is not None:
            term, select = _pair_term(numpy_error_model(t.pair), t.cutoff), _select(index(k))
            if pair_split is _zero_pair:
                pair_split, pair_params = term, select
            else:
                pair_split, pair_params = (
                    _sum_pair_split(pair_split, term),
                    _sum_select(pair_params, select),
                )

    @njit(nogil=True, forceinline=True)
    def pair(
        dr: Any, ui: Any, uj: Any, i: Any, j: Any, species_i: Any, species_j: Any, params: Any
    ) -> float:
        return pair_split(dr, ui, uj, i, j, species_i, species_j, pair_params(params))

    return _Combined(*(cast(Dispatcher, f) for f in (one_body, pair, pair_split, pair_params)))


def _compose(terms: tuple[PotentialTerm, ...], params: tuple[Any, ...]) -> Potential:
    """The potential of ``terms`` whose ``params`` are these arrays (shared, not copied)."""
    result = Potential()
    result._set_terms(terms, None)
    result._params = params if len(terms) > 1 else (params[0] if terms else None)
    return result


class Potential:
    """One-body plus pairwise potential built from user ``@njit`` functions (or C++ terms:
    :meth:`from_cpp`).

    Parameters
    ----------
    one_body
        One-body term, or ``None``.
    pair
        Pair term, or ``None``.
    params
        Runtime parameters passed to both functions: ``None``, a float64 array (other
        numeric values are converted), or a tuple of such arrays.
    name
        Optional label (used in diagnostics).
    cutoff
        Range of the pair term (``inf`` if unbounded). Only for ``images="minimum"`` and
        a pair function. The combined ``pair`` kernel returns exactly ``0.0`` beyond it,
        without calling the user function.
    images
        How the pair term treats periodic images. ``"minimum"`` (default): a short-range
        term evaluated at the minimum image only, so :meth:`validate` rejects it if
        ``cutoff > L_min / 2`` (which includes an unbounded term in a periodic box).
        ``"included"``: the pair function is periodic in ``dr`` and already sums every
        image (for example a table built by :mod:`pigs.potentials.lattice_sums`), so no
        cutoff applies and :meth:`validate` never rejects it, under any boundary (with an
        open boundary there are no images, so the declaration holds vacuously).
        Long-range interactions are split into a short-range minimum-image part and an
        image-summed long-range part, composed with ``+``.
    validator
        Optional ``validator(system)`` that raises if the potential does not fit the
        system (called by :meth:`validate`).

    One-body terms receive wrapped absolute positions, so under periodic boundaries they
    must be periodic in the box length. ``Potential()`` has no terms and V = 0.

    Attributes
    ----------
    terms
        Flat tuple of :class:`PotentialTerm`; ``(A + B) + C`` has three.
    params
        For one term, that term's ``params`` (a :class:`~pigs._params.CppParams` for a C++
        term: ``pot.params["eps"] = 2.0``); for a sum, the flat tuple of each term's
        ``params`` in order (term ``k`` receives ``params[k]``). Change values in place
        (``pot.params[0] = 2.0``) or by assignment (``pot.params = (3.0, 4.0)``, copied into
        the existing buffers; a different structure raises ``ValueError``): nothing
        recompiles and a built ``Simulation`` sees the change. ``A + B`` references the
        terms' own arrays, so ``A.params[0] = 2`` also changes the sum.
    name
        Label, or ``None``.
    has_one_body, has_pair
        Whether any ``@njit`` term has a one-body or pair function.
    one_body, pair
        Combined compiled kernels of the ``@njit`` terms with the user signatures, taking the
        combined :attr:`params`. They return ``0.0`` if no ``@njit`` term has such a function.
        C++ terms (built-in or from :meth:`from_cpp`) have no such kernels.
    pair_params, pair_split
        ``pair(..., params)`` is ``pair_split(..., pair_params(params))``. The energy
        kernels select once per particle and loop with ``pair_split``, which avoids
        indexing the ``params`` tuple for every pair.
    """

    def __init__(
        self,
        one_body: Callable | None = None,
        pair: Callable | None = None,
        params: Any = None,
        name: str | None = None,
        cutoff: float = float("inf"),
        images: Literal["minimum", "included"] = "minimum",
        *,
        validator: Callable[[System], None] | None = None,
    ) -> None:
        for f, what in ((one_body, "one_body"), (pair, "pair")):
            if f is not None:
                _check_dispatcher(f, what)
        if images not in ("minimum", "included"):
            raise ValueError(f"images must be 'minimum' or 'included', got {images!r}")
        if math.isnan(cutoff) or cutoff <= 0:
            raise ValueError(f"cutoff must be > 0, got {cutoff}")
        if math.isfinite(cutoff) and (images == "included" or pair is None):
            raise ValueError(
                "a finite cutoff needs a pair function with images='minimum', got "
                f"images={images!r} and pair={'None' if pair is None else 'given'}"
            )
        if one_body is None and pair is None:
            terms: tuple[PotentialTerm, ...] = ()
        else:
            terms = (PotentialTerm(one_body, pair, cutoff, images, name, validator),)
        self._set_terms(terms, name)
        self.params = params

    def _set_terms(self, terms: tuple[PotentialTerm, ...], name: str | None) -> None:
        self.terms = terms
        self.name = name
        self.has_one_body = any(t.one_body is not None for t in terms)
        self.has_pair = any(t.pair is not None for t in terms)
        self.one_body, self.pair, self.pair_split, self.pair_params = _combine(terms)

    def _term_params(self) -> tuple[Any, ...]:
        """Current ``params`` of each term."""
        if len(self.terms) == 1:
            return (self.params,)
        return tuple(self.params) if self.terms else ()

    def __add__(self, other: Potential) -> Potential:
        """Compose two potentials into one whose kernels sum both."""
        if not isinstance(other, Potential):
            return NotImplemented
        return _compose(self.terms + other.terms, self._term_params() + other._term_params())

    @classmethod
    def from_cpp(
        cls,
        source: str,
        params: dict[str, Any] | None = None,
        *,
        cutoff: float = float("inf"),
        images: Literal["minimum", "included"] = "minimum",
        name: str | None = None,
        validator: Callable[[System], None] | None = None,
    ) -> Potential:
        """A potential written in C++, compiled the first time a simulation (or
        :func:`pigs.testing.check_potential`) needs it and cached on disk.

        ``source`` defines one struct registered with ``PIGS_POTENTIAL(Name, fields...)``
        (see the user guide, "Writing terms in C++"); ``params`` maps each field name to a
        float64 scalar or array and becomes a :class:`~pigs._params.CppParams`. The other
        arguments are as for :class:`Potential`.

        Raises
        ------
        ValueError
            If ``source`` does not register exactly one ``PIGS_POTENTIAL`` struct, or (when
            compiled) the fields do not match the keys of ``params``.
        """
        result = Potential()
        result._init_cpp(
            parse_source(source, PIGS_POTENTIAL_TERM), params, cutoff, images, name, validator
        )
        return result

    def _init_cpp(
        self,
        term: CppTerm,
        params: dict[str, Any] | None,
        cutoff: float,
        images: Literal["minimum", "included"],
        name: str | None,
        validator: Callable[[System], None] | None,
    ) -> None:
        """Make this (empty) potential the single C++ ``term``."""
        if images not in ("minimum", "included"):
            raise ValueError(f"images must be 'minimum' or 'included', got {images!r}")
        if math.isnan(cutoff) or cutoff <= 0:
            raise ValueError(f"cutoff must be > 0, got {cutoff}")
        if math.isfinite(cutoff) and images == "included":
            raise ValueError("a finite cutoff needs images='minimum'")
        self._set_terms((PotentialTerm(None, None, cutoff, images, name, validator, term),), name)
        self._params = CppParams(params)

    def _njit_part(self) -> Potential | None:
        """The potential of the ``@njit`` terms only (``self`` if all are; ``None`` if none),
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
    #: Always pairwise (one-body plus pair terms): every cache strategy applies.
    pairwise = True

    def validate(self, system: System) -> None:
        """Check the potential against ``system``; raises ``ValueError`` (or whatever a
        term's validator raises).

        With a translational DOF, every ``images="minimum"`` pair term needs
        ``cutoff <= L_min / 2``, so under :class:`~pigs.boundary.PeriodicBox` an unbounded
        one is rejected. Then each term's own validator runs. (User C++ terms are compiled
        here, if that has not happened yet, to find out whether they have a pair term.)
        """
        from pigs._plugins import term_infos

        infos = term_infos(self, "energy", system)
        for k, t in enumerate(self.terms):
            label = f"potential term {k}" + (f" ({t.name!r})" if t.name else "")
            info = infos[k]
            has_pair = t.pair is not None or (info is not None and info["has_pair"])
            if system.translation is not None and has_pair and t.images == "minimum":
                half = system.translation.boundary.min_periodic_length / 2
                if t.cutoff > half:
                    raise ValueError(
                        f"{label}: minimum-image pair term has cutoff {t.cutoff} > L_min/2 = "
                        f"{half}; give it a cutoff <= L_min/2, or images='included' if the "
                        "pair function already sums all images"
                    )
            if t.validator is not None:
                t.validator(system)


class CustomPotential:
    """Escape hatch for potentials that are not one-body + pairwise (many-body terms,
    neighbour lists). Long-range pair interactions do not need it: see ``images`` in
    :class:`Potential`.

    The user supplies the two kernels the energy cache needs directly (both must be
    ``@njit`` functions, else ``TypeError``)::

        particle_energy(x_s, u_s, p, xp, up, species, params, pair_out) -> float
        slice_energy(x_s, u_s, species, params, e_out) -> float

    ``particle_energy`` returns the energy of particle ``p`` at proposed coordinates
    ``(xp, up)`` with all other particles at slice arrays ``(x_s, u_s)``, and writes the
    per-partner contributions into ``pair_out`` (needed to update the cache on
    acceptance). ``slice_energy`` returns the total slice energy and fills per-particle
    energies into ``e_out``. It cannot be added to a :class:`Potential`.

    The ``"particle"`` and ``"pair"`` cache strategies assume that ``pair_out[j]`` is the
    whole change in particle ``j``'s energy when ``p`` moves, which holds for pairwise
    interactions only; a genuinely many-body potential must use ``cache="none"``, which
    needs only ``particle_energy(new) - particle_energy(old) == ΔV``.

    Pass ``pairwise=False`` for such a many-body potential: the cache strategies
    ``"particle"`` and ``"pair"`` are then rejected by the C++ engine (``cache="none"`` only).
    :meth:`from_cpp` builds the same thing from C++ source.
    """

    def __init__(
        self,
        particle_energy: Callable,
        slice_energy: Callable,
        params: Any = None,
        name: str | None = None,
        pairwise: bool = True,
    ) -> None:
        _check_dispatcher(particle_energy, "particle_energy")
        _check_dispatcher(slice_energy, "slice_energy")
        self.particle_energy = particle_energy
        self.slice_energy = slice_energy
        self.pairwise = pairwise
        self.params = params
        self.name = name
        self.cpp: CppTerm | None = None
        self.validator: Callable[[System], None] | None = None

    @classmethod
    def from_cpp(
        cls,
        source: str,
        params: dict[str, Any] | None = None,
        *,
        pairwise: bool = True,
        name: str | None = None,
        validator: Callable[[System], None] | None = None,
    ) -> CustomPotential:
        """A many-body potential written in C++ (``PIGS_CUSTOM_POTENTIAL(Name, fields...)``,
        see the user guide), compiled on first use. ``particle_energy`` and ``slice_energy``
        are then C++ members, not Python attributes. Other arguments as for
        :meth:`Potential.from_cpp`; ``pairwise`` as above.

        Raises
        ------
        ValueError
            If ``source`` does not register exactly one ``PIGS_CUSTOM_POTENTIAL`` struct.
        """
        result = cls.__new__(cls)
        result.particle_energy = result.slice_energy = None
        result.pairwise = pairwise
        result._params = CppParams(params)
        result.name = name
        result.cpp = parse_source(source, PIGS_CUSTOM_POTENTIAL)._replace(not_pairwise=not pairwise)
        result.validator = validator
        return result

    _params: Any
    params = property(get_params, set_params)

    def validate(self, system: System) -> None:
        """Run the validator, if any (the kernels are the user's responsibility)."""
        if self.cpp is not None:
            from pigs._plugins import term_infos

            term_infos(self, "energy", system)  # compiles, checks the params keys
        if self.validator is not None:
            self.validator(system)
