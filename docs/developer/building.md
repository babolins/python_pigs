# Building the C++ extension

`pigs` contains a C++ extension module, `pigs._core`, built with
[scikit-build-core](https://scikit-build-core.readthedocs.io) and
[nanobind](https://nanobind.readthedocs.io). It is the whole Monte Carlo engine and the
built-in physics terms (see [Architecture](../how-it-works/architecture.md)); the build
reports itself through `pigs._core.build_info()` and `pigs._core.ABI_VERSION`.

## Requirements

- A C++20 compiler: GCC ≥ 10 or Clang ≥ 13. Verified: GCC 12. It is also needed at run time
  to compile user C++ terms (below), not for the built-in potentials and trial wavefunctions.
- CMake ≥ 3.18 (a newer system CMake is used if present; otherwise the build fetches the
  `cmake` wheel from PyPI).
- Python ≥ 3.10. NumPy, nanobind and scikit-build-core are Python dependencies, installed
  by `uv sync`.

## Layout

- `CMakeLists.txt`: the build; finds nanobind, NumPy's headers and `libnpyrandom.a`.
- `cpp/`: engine sources (`module.cpp` is the nanobind module). Private headers go here too.
- `src/pigs/include/pigs/`: public headers. They ship inside the package so that user C++
  can be compiled against them at run time
  (`importlib.resources.files("pigs") / "include"`).

## Compiler and cache for C++ terms

User terms (`Potential.from_cpp`, `TrialWavefunction.from_cpp`, `CustomPotential.from_cpp`)
are compiled the first time a simulation or `pigs.testing.check_*` needs them, by
`pigs/_cxx.py`. All user terms of one potential (or trial) become one shared library for the
system's dimension and boundary kind (open or periodic), loaded with `ctypes`.

- **Compiler:** `$PIGS_CXX`, else `$CXX`, else `c++`. Flags: `-std=c++20 -O3 -march=native
  -Wno-psabi -fPIC -shared -fvisibility=hidden -I<pigs/include>`, plus `$PIGS_CXXFLAGS`.
- **Cache:** `$PIGS_CACHE_DIR`, else `$XDG_CACHE_HOME/pigs`, else `~/.cache/pigs`. A library's
  name is the SHA-256 of the generated source, the digest of every pigs header, the compiler
  (path and `--version`) and the flags, so a change to any of them rebuilds. Builds write a
  temporary file under an `fcntl.flock` on the key and `os.replace` it, so concurrent
  processes compile once and never see a half-written library. Delete the directory to clear
  the cache.
- **Errors:** a failed compilation raises `pigs.CompileError` with the command, the last 3000
  characters of the compiler's output and the path of the saved source (kept next to the
  cache entry).
- **Headers:** `src/pigs/include/pigs/` (the ABI in `abi.h`, version 3, and the term API in
  `potential.h`, `trial.h`, `plugin.h`, `vmath.h`), and xsimd (below).

## xsimd

`vmath.h` is built on [xsimd](https://github.com/xtensor-stack/xsimd) 14.1.0 (BSD-3-Clause,
header-only), which is not kept in this repository. The build takes it from a local copy if
`PIGS_XSIMD_INCLUDE_DIR` names a directory containing `xsimd/xsimd.hpp` (set it as an
environment variable or a CMake variable; it is remembered in the build directory's CMake
cache, and the environment variable, when set, replaces the remembered value), and otherwise
downloads the release from GitHub at configure time (checked against its SHA-256):

```bash
uv sync                                                          # downloads xsimd
PIGS_XSIMD_INCLUDE_DIR=$HOME/src/xsimd-14.1.0/include uv sync    # offline: a local copy
```

Its headers and licence are installed into the package (`pigs/include/xsimd/`), because user
C++ compiled at run time includes them; editable installs use the directory the extension was
built against (`pigs._core.build_info()["xsimd_include"]`). Only terms that use SIMD batches
pay for including xsimd.

## Development loop

```bash
uv sync                # builds the extension and installs pigs editable
uv run pytest          # rebuilds first if the C++ sources changed
```

The editable install rebuilds on `import pigs` (`editable.rebuild = true`): edit
`cpp/*.cpp`, run anything, and the incremental build runs automatically (build directory
`build/<wheel tag>/`, so unchanged files are not recompiled). Python files are used in
place. Set `editable.verbose = true` in `pyproject.toml` to see the build output.

## Options

`PIGS_NATIVE` (default `ON`) compiles with `-march=native`. Turn it off for a portable
build, for example for a wheel to run on another machine:

```bash
uv build --wheel -C cmake.define.PIGS_NATIVE=OFF
pip install . -C cmake.define.PIGS_NATIVE=OFF
SKBUILD_CMAKE_DEFINE=PIGS_NATIVE=OFF uv sync --reinstall-package pigs   # editable, no -march=native
```

`PIGS_FMA` (default `OFF`) lets the compiler fuse multiply-adds in `_core`; by default
`-ffp-contract=off` keeps exact properties of the geometry kernels (three tests depend on it;
see `benchmarks/README.md`). It exists to measure on other hardware.

CMake caches the options in `build/`: after changing one, delete `build/` before rebuilding.
`pigs._core.build_info()` shows the compiler, flags, `native` and `build_type` in use.

## Troubleshooting

- **Stale or broken build directory** (for example after moving the repository or changing
  the Python version): delete `build/` and run `uv sync --reinstall-package pigs`.
- **Edits within the same second**: `cmake --install` compares timestamps at one-second
  resolution, so two edits plus imports within one second can leave the old module
  installed. Wait a second and import again.
- **Build isolation**: `pyproject.toml` sets `no-build-isolation-package = ["pigs"]` for
  uv. A persistent build directory remembers the interpreter and nanobind paths it was
  configured with; with an isolated (temporary) build environment those paths vanish and the
  next rebuild-on-import fails. For that reason the build tools (scikit-build-core, nanobind,
  NumPy) are in the `dev` and `docs` dependency groups, and `uv sync --no-dev` does not
  provide them. Plain `pip install .` and `uv build` still build in isolation.
- **uv chicken-and-egg errors** on a fresh environment: run `uv sync --no-install-project`
  first, then `uv sync`.
