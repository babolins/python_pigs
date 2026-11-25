# Building the C++ extension

`pigs` contains a C++ extension module, `pigs._core`, built with
[scikit-build-core](https://scikit-build-core.readthedocs.io) and
[nanobind](https://nanobind.readthedocs.io). Right now it only reports how it was built
(`pigs._core.build_info()`, `pigs._core.ABI_VERSION`).

## Requirements

- A C++20 compiler: GCC ≥ 10 or Clang ≥ 13. Verified: GCC 12.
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

CMake caches the option in `build/`: after changing it, delete `build/` before rebuilding.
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
