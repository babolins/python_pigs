"""Run-time compilation of user C++ terms and the ctypes mirror of ``pigs/abi.h`` (internal).

A user term is C++ source defining a struct registered with ``PIGS_POTENTIAL``,
``PIGS_CUSTOM_POTENTIAL`` or ``PIGS_TRIAL``. All user terms of one potential (or trial) are
compiled into ONE shared module, specialised for the spatial dimension and the kind of
boundary (open / periodic) of the system, and cached on disk.

* compiler: ``$PIGS_CXX``, else ``$CXX``, else ``c++``; flags ``-std=c++20 -O3 -march=native
  -fPIC -shared -fvisibility=hidden -I<pigs/include>`` (and ``-I`` xsimd's directory if it is
  not installed there, as in editable installs) plus ``$PIGS_CXXFLAGS``;
* cache directory: ``$PIGS_CACHE_DIR``, else ``$XDG_CACHE_HOME/pigs``, else ``~/.cache/pigs``;
  a module's file name is the SHA-256 of the generated source, the digest of the pigs headers,
  the compiler (path and ``--version``) and the flags.
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import numpy as np

    from pigs._params import CppParams

ABI_VERSION = 3  # pigs/include/pigs/version.h
INCLUDE_DIR = Path(__file__).parent / "include"
_BASE_FLAGS = (
    "-std=c++20",
    "-O3",
    "-march=native",
    "-Wno-psabi",
    "-fPIC",
    "-shared",
    "-fvisibility=hidden",
)

PIGS_POTENTIAL_TERM, PIGS_CUSTOM_POTENTIAL, PIGS_TRIAL_TERM = 0, 1, 2


class CompileError(RuntimeError):
    """The system compiler rejected user C++ (the message has the command, the compiler's
    output and the path of the generated source)."""


# ------------------------------------------------------------------ ctypes mirror of abi.h

_f64p = ctypes.POINTER(ctypes.c_double)


class EnergyTermStruct(ctypes.Structure):
    """``PigsEnergyTerm``."""

    _fields_ = (
        ("abi_version", ctypes.c_int32),
        ("has_pair", ctypes.c_int32),
        ("pairwise", ctypes.c_int32),
        ("ctx", ctypes.c_void_p),
        ("particle_energy", ctypes.c_void_p),
        ("slice_energy", ctypes.c_void_p),
    )


class TrialTermStruct(ctypes.Structure):
    """``PigsTrialTerm``."""

    _fields_ = (
        ("abi_version", ctypes.c_int32),
        ("ctx", ctypes.c_void_p),
        ("log_ratio", ctypes.c_void_p),
        ("derivs", ctypes.c_void_p),
        ("kinetic_local", ctypes.c_void_p),
    )


class _Field(ctypes.Structure):
    _fields_ = (("name", ctypes.c_char_p), ("ndim", ctypes.c_int32))


class _TermInfo(ctypes.Structure):
    _fields_ = (
        ("name", ctypes.c_char_p),
        ("kind", ctypes.c_int32),
        ("has_one_body", ctypes.c_int32),
        ("has_pair", ctypes.c_int32),
        ("pairwise", ctypes.c_int32),
        ("n_fields", ctypes.c_int32),
        ("fields", ctypes.POINTER(_Field)),
    )


class _TermParams(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.POINTER(_f64p)),
        ("shape", ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))),
    )


class _Setup(ctypes.Structure):
    _fields_ = (
        ("abi_version", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("box", _f64p),
        ("n_terms", ctypes.c_int32),
        ("params", ctypes.POINTER(_TermParams)),
        ("cutoffs", _f64p),
    )


# ------------------------------------------------------------------------------ the source


class CppTerm(NamedTuple):
    """A term written in C++: a built-in (``source`` is ``None``) or user source."""

    name: str  # the struct's name
    source: str | None
    images_included: bool = False  # a pair term that already sums the periodic images
    not_pairwise: bool = False  # a many-body CustomPotential


_REGISTER = re.compile(r"\bPIGS_(POTENTIAL|CUSTOM_POTENTIAL|TRIAL)\s*\(\s*(\w+)")
_KINDS = {"POTENTIAL": PIGS_POTENTIAL_TERM, "CUSTOM_POTENTIAL": PIGS_CUSTOM_POTENTIAL}
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include\b[^\n]*$", re.MULTILINE)


def parse_source(source: str, kind: int) -> CppTerm:
    """The :class:`CppTerm` of ``source``, which must register exactly one struct of ``kind``
    (``PIGS_POTENTIAL_TERM``, ``PIGS_CUSTOM_POTENTIAL`` or ``PIGS_TRIAL_TERM``). Raises
    ``ValueError`` otherwise."""
    found = _REGISTER.findall(_COMMENTS.sub("", source))
    macro = {PIGS_POTENTIAL_TERM: "PIGS_POTENTIAL", PIGS_CUSTOM_POTENTIAL: "PIGS_CUSTOM_POTENTIAL"}
    wanted = macro.get(kind, "PIGS_TRIAL")
    if len(found) != 1 or _KINDS.get(found[0][0], PIGS_TRIAL_TERM) != kind:
        raise ValueError(
            f"the C++ source must register exactly one struct with {wanted}(Name, fields...); "
            f"found {[f'PIGS_{m}({n})' for m, n in found]}"
        )
    return CppTerm(found[0][1], source)


def _translation_unit(terms: list[CppTerm], family: str, ndim: int, periodic: bool) -> str:
    """The module source: the pigs header, each user source in its own namespace (its
    ``#include`` lines hoisted above), then the export macro."""
    includes: list[str] = []
    bodies = []
    for k, term in enumerate(terms):
        assert term.source is not None
        includes += [m.group(0).strip() for m in _INCLUDE.finditer(term.source)]
        text = _INCLUDE.sub("", term.source)  # blank lines keep the line numbers
        bodies.append(f'namespace pigs_user_{k} {{\n#line 1 "term{k}.cpp"\n{text}\n}}\n')

    def wrapped(k: int, t: CppTerm) -> str:
        name = f"pigs_user_{k}::{t.name}"
        if t.images_included:
            name = f"pigs::IncludedImages<{name}>"
        return f"pigs::NotPairwise<{name}>" if t.not_pairwise else name

    names = ", ".join(wrapped(k, t) for k, t in enumerate(terms))
    boundary = "pigs::Periodic" if periodic else "pigs::Open"
    export = f"PIGS_EXPORT_{family.upper()}_MODULE({ndim}, {boundary}, {names})"
    return "\n".join(["#include <pigs/plugin.h>", *dict.fromkeys(includes), *bodies, export, ""])


# ---------------------------------------------------------------------------- the compiler


def _compiler() -> list[str]:
    command = os.environ.get("PIGS_CXX") or os.environ.get("CXX") or "c++"
    return shlex.split(command)


@functools.cache
def _xsimd_dir() -> Path:
    """The directory containing ``xsimd/xsimd.hpp``: the package's include directory (where the
    build installs xsimd), else the one the extension was built against (editable installs)."""
    if (INCLUDE_DIR / "xsimd" / "xsimd.hpp").is_file():
        return INCLUDE_DIR
    import importlib

    built = Path(importlib.import_module("pigs._core").build_info()["xsimd_include"])
    if not (built / "xsimd" / "xsimd.hpp").is_file():
        raise CompileError(
            f"xsimd headers not found in {INCLUDE_DIR} or {built}: reinstall pigs "
            "(see docs/developer/building.md)"
        )
    return built


def _flags() -> list[str]:
    includes = dict.fromkeys([INCLUDE_DIR, _xsimd_dir()])  # in order, without duplicates
    return [
        *_BASE_FLAGS,
        *(f"-I{d}" for d in includes),
        *shlex.split(os.environ.get("PIGS_CXXFLAGS", "")),
    ]


def cache_dir() -> Path:
    """The directory of the compiled modules (see the module docstring)."""
    if os.environ.get("PIGS_CACHE_DIR"):
        return Path(os.environ["PIGS_CACHE_DIR"])
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "pigs"
    return Path.home() / ".cache" / "pigs"


@functools.cache
def _headers_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(INCLUDE_DIR.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(INCLUDE_DIR)).encode())
            digest.update(path.read_bytes())
    # xsimd outside the package (editable installs): its version identifies it.
    digest.update((_xsimd_dir() / "xsimd" / "config" / "xsimd_config.hpp").read_bytes())
    return digest.hexdigest()


@functools.cache
def _compiler_id(command: tuple[str, ...]) -> str:
    path = shutil.which(command[0])
    if path is None:
        raise CompileError(
            f"C++ compiler {command[0]!r} not found: install one or set $PIGS_CXX (or $CXX)"
        )
    version = subprocess.run([*command, "--version"], capture_output=True, text=True, check=False)
    return f"{path}\n{version.stdout}"


_LOADED: dict[str, ctypes.CDLL] = {}


def _build(tu: str) -> ctypes.CDLL:
    """The shared library of the translation unit ``tu``: loaded from the in-process cache or
    the disk cache, compiled if needed. Raises :class:`CompileError`."""
    command, flags = _compiler(), _flags()
    key = hashlib.sha256(
        "\0".join([tu, _headers_digest(), _compiler_id(tuple(command)), *flags]).encode()
    ).hexdigest()[:32]
    if key not in _LOADED:
        directory = cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        library = directory / f"pigs_{key}.so"
        with open(directory / f"pigs_{key}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one compilation per key, across processes
            if not library.exists():
                _compile(command, flags, tu, directory, library)
        _LOADED[key] = ctypes.CDLL(str(library))
    return _LOADED[key]


def _compile(command: list[str], flags: list[str], tu: str, directory: Path, library: Path) -> None:
    source = library.with_suffix(".cpp")
    source.write_text(tu)
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=library.stem + ".", suffix=".tmp.so")
    os.close(fd)
    full = [*command, *flags, str(source), "-o", temporary]
    try:
        result = subprocess.run(full, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise CompileError(
                f"compiling C++ terms failed.\ncommand: {shlex.join(full)}\n"
                f"{result.stderr[-3000:]}\nsource saved as {source}"
            )
        os.replace(temporary, library)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    source.unlink()


# ------------------------------------------------------------------------------ the module


class ModulePlugin:
    """A plugin made by a compiled module: ``address`` of its ``PigsEnergyTerm`` or
    ``PigsTrialTerm``, ``family`` (``"energy"`` | ``"trial"``) and, for energy, ``has_pair``
    and ``pairwise``. Releases its context on deletion."""

    def __init__(
        self, module: Module, family: str, struct: Any, keepalive: tuple[Any, ...]
    ) -> None:
        self._module, self._struct, self._keepalive = module, struct, keepalive
        self.family = family
        self.address: int = ctypes.addressof(struct)
        self.has_pair = bool(getattr(struct, "has_pair", False))
        self.pairwise = bool(getattr(struct, "pairwise", True))

    def __del__(self) -> None:
        self._module.lib.pigs_free_ctx(ctypes.c_void_p(self._struct.ctx))


class Module:
    """A compiled module: its terms (``name``, ``kind``, ``has_one_body``, ``has_pair``,
    ``pairwise``, ``fields`` = ``[(name, ndim), ...]``) and the plugin it makes."""

    def __init__(self, lib: ctypes.CDLL, family: str) -> None:
        self.lib, self.family = lib, family
        lib.pigs_module_abi_version.restype = ctypes.c_int32
        if lib.pigs_module_abi_version() != ABI_VERSION:
            raise CompileError("the compiled module has a different ABI version (clear the cache)")
        pointer = ctypes.POINTER(_TermInfo)()
        lib.pigs_module_terms.argtypes = [ctypes.POINTER(ctypes.POINTER(_TermInfo))]
        lib.pigs_module_terms.restype = ctypes.c_int32
        count = lib.pigs_module_terms(ctypes.byref(pointer))
        self.terms = [
            {
                "name": t.name.decode(),
                "kind": t.kind,
                "has_one_body": bool(t.has_one_body),
                "has_pair": bool(t.has_pair),
                "pairwise": bool(t.pairwise),
                "fields": [
                    (t.fields[k].name.decode(), t.fields[k].ndim) for k in range(t.n_fields)
                ],
            }
            for t in (pointer[i] for i in range(count))
        ]
        lib.pigs_free_ctx.argtypes = [ctypes.c_void_p]
        lib.pigs_free_ctx.restype = None

    def plugin(
        self, ndim: int, box: np.ndarray, params: list[CppParams], cutoffs: list[float]
    ) -> ModulePlugin:
        """The plugin of the module's terms (summed or multiplied) with their ``params`` (one
        :class:`~pigs._params.CppParams` each, read live), pair ``cutoffs`` and the box
        lengths ``box`` (``inf`` in open dimensions). Raises ``ValueError`` if the keys of a
        term's ``params`` do not match the fields of its struct."""
        n = len(self.terms)
        arrays = [self.check_params(info, p) for info, p in zip(self.terms, params, strict=True)]
        shapes = [[(ctypes.c_int64 * max(a.ndim, 1))(*a.shape) for a in term] for term in arrays]
        data = [(_f64p * max(len(t), 1))(*[a.ctypes.data_as(_f64p) for a in t]) for t in arrays]
        shape_ptrs = [
            (ctypes.POINTER(ctypes.c_int64) * max(len(t), 1))(
                *[ctypes.cast(s, ctypes.POINTER(ctypes.c_int64)) for s in t]
            )
            for t in shapes
        ]
        term_params = (_TermParams * max(n, 1))()
        for k in range(n):
            term_params[k].data = ctypes.cast(data[k], ctypes.POINTER(_f64p))
            term_params[k].shape = ctypes.cast(
                shape_ptrs[k], ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))
            )
        box_c = (ctypes.c_double * max(ndim, 1))(*[float(b) for b in box])
        cutoffs_c = (ctypes.c_double * max(n, 1))(*cutoffs)
        setup = _Setup(ABI_VERSION, ndim, box_c, n, term_params, cutoffs_c)
        err = ctypes.create_string_buffer(512)
        make = self.lib.pigs_make_energy if self.family == "energy" else self.lib.pigs_make_trial
        make.argtypes = [
            ctypes.POINTER(_Setup),
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int64,
        ]
        make.restype = ctypes.c_int32
        struct = EnergyTermStruct() if self.family == "energy" else TrialTermStruct()
        if make(ctypes.byref(setup), ctypes.addressof(struct), err, len(err)) != 0:
            raise ValueError(err.value.decode())
        keep = (setup, box_c, cutoffs_c, term_params, data, shapes, shape_ptrs, arrays)
        return ModulePlugin(self, self.family, struct, keep)

    @staticmethod
    def check_params(info: dict[str, Any], params: CppParams) -> list[np.ndarray]:
        """The arrays of ``params`` in the order of the term's fields; ``ValueError`` if its
        keys or dimensions do not match the struct's fields."""
        fields = info["fields"]
        if set(params) != {name for name, _ in fields}:
            raise ValueError(
                f"{info['name']}: the struct's fields are {[name for name, _ in fields]} but "
                f"params has the keys {list(params)}"
            )
        for name, ndim in fields:
            if ndim >= 0 and params[name].ndim != ndim:  # -1: a pigs::Array of any ndim
                raise ValueError(
                    f"{info['name']}.{name} is a {ndim}-dimensional field but params[{name!r}] "
                    f"has {params[name].ndim} dimensions"
                )
        return [params[name] for name, _ in fields]


def load_module(terms: list[CppTerm], family: str, ndim: int, periodic: bool) -> Module:
    """The compiled module of the user ``terms`` (all of ``family``, ``"energy"`` or
    ``"trial"``) for ``ndim`` dimensions and an open or periodic boundary. Raises
    :class:`CompileError`."""
    return Module(_build(_translation_unit(terms, family, ndim, periodic)), family)
