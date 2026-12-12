cmake_minimum_required(VERSION 3.18)
project(pigs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PIGS_NATIVE "Tune for the build machine (-march=native); OFF for portable wheels" ON)
option(PIGS_FMA "Allow fused multiply-add contraction in _core (OFF: exact symmetries; see below)" OFF)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nb_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(APPEND CMAKE_PREFIX_PATH "${nb_dir}")
find_package(nanobind CONFIG REQUIRED)

# NumPy headers and libnpyrandom.a (statically linked, for the RNG).
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "import numpy, os; print(numpy.get_include()); print(os.path.join(os.path.dirname(numpy.__file__), 'random', 'lib'))"
  OUTPUT_VARIABLE np_out OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" np_out "${np_out}")
list(GET np_out 0 NUMPY_INCLUDE)
list(GET np_out 1 NPYRANDOM_LIBDIR)
find_library(NPYRANDOM npyrandom PATHS "${NPYRANDOM_LIBDIR}" NO_DEFAULT_PATH REQUIRED)

# xsimd: header-only SIMD maths for batched pair terms, used by _core and by user C++ compiled at
# run time (so its headers are installed into the package). It is not kept in this repository:
# PIGS_XSIMD_INCLUDE_DIR (CMake variable or environment variable: a directory containing
# xsimd/xsimd.hpp) selects a local copy; otherwise the pinned release is downloaded here.
set(PIGS_XSIMD_VERSION 14.1.0)
# SHA-256 of the GitHub release tarball of that tag.
set(PIGS_XSIMD_SHA256 8da77b66214e73565f6111ba494322c853552b7b40cff69779b42e2100eed16f)
set(PIGS_XSIMD_INCLUDE_DIR "" CACHE PATH
  "Directory containing xsimd/xsimd.hpp (empty: download xsimd ${PIGS_XSIMD_VERSION})")
if(DEFINED ENV{PIGS_XSIMD_INCLUDE_DIR})  # the environment wins over the cached value
  set(PIGS_XSIMD_INCLUDE_DIR "$ENV{PIGS_XSIMD_INCLUDE_DIR}" CACHE PATH "" FORCE)
endif()
if(PIGS_XSIMD_INCLUDE_DIR)
  set(xsimd_include "${PIGS_XSIMD_INCLUDE_DIR}")
  set(xsimd_license "${PIGS_XSIMD_INCLUDE_DIR}/../LICENSE")
else()
  set(xsimd_root "${CMAKE_BINARY_DIR}/_deps/xsimd-${PIGS_XSIMD_VERSION}")
  if(NOT EXISTS "${xsimd_root}/include/xsimd/xsimd.hpp")
    set(xsimd_url
      "https://github.com/xtensor-stack/xsimd/archive/refs/tags/${PIGS_XSIMD_VERSION}.tar.gz")
    set(xsimd_tarball "${CMAKE_BINARY_DIR}/_deps/xsimd-${PIGS_XSIMD_VERSION}.tar.gz")
    message(STATUS "Downloading xsimd ${PIGS_XSIMD_VERSION} from ${xsimd_url}")
    file(DOWNLOAD "${xsimd_url}" "${xsimd_tarball}" STATUS xsimd_status TLS_VERIFY ON
      EXPECTED_HASH SHA256=${PIGS_XSIMD_SHA256})
    list(GET xsimd_status 0 xsimd_code)
    if(NOT xsimd_code EQUAL 0)
      message(FATAL_ERROR "Downloading xsimd failed (${xsimd_status}). Without network access, "
        "set PIGS_XSIMD_INCLUDE_DIR to a local copy of xsimd ${PIGS_XSIMD_VERSION}'s include/.")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${xsimd_tarball}" DESTINATION "${CMAKE_BINARY_DIR}/_deps")
  endif()
  set(xsimd_include "${xsimd_root}/include")
  set(xsimd_license "${xsimd_root}/LICENSE")
endif()
if(NOT EXISTS "${xsimd_include}/xsimd/xsimd.hpp")
  message(FATAL_ERROR "no xsimd/xsimd.hpp in ${xsimd_include} (PIGS_XSIMD_INCLUDE_DIR)")
endif()
file(STRINGS "${xsimd_include}/xsimd/config/xsimd_config.hpp" xsimd_major
  REGEX "#define XSIMD_VERSION_MAJOR")
message(STATUS "xsimd: ${xsimd_include} (${xsimd_major})")
install(DIRECTORY "${xsimd_include}/xsimd" DESTINATION pigs/include)
if(EXISTS "${xsimd_license}")
  install(FILES "${xsimd_license}" DESTINATION pigs/include/xsimd)
endif()

nanobind_add_module(_core NB_STATIC
  cpp/module.cpp
  cpp/bind_basics.cpp
  cpp/bind_translation.cpp
  cpp/bind_rotor.cpp
  cpp/rotor_propagator.cpp
  cpp/bind_action.cpp
  cpp/bind_energy.cpp
  cpp/bind_trial.cpp
  cpp/bind_builtins.cpp
  cpp/bind_engine.cpp)
target_include_directories(_core PRIVATE src/pigs/include cpp "${NUMPY_INCLUDE}" "${xsimd_include}")
target_link_libraries(_core PRIVATE "${NPYRANDOM}")

# Flags for our sources only (nanobind's own targets are left alone).
# No FMA contraction by default: some exact properties of the geometry kernels rely on it
# (antisymmetry of the minimum image, wrap(x + nL) == wrap(x), angle_between(a, a) == 0), and
# on aarch64 it made no measurable difference to the engine benchmark (benchmarks/README.md).
# User C++ terms compiled at run time are not affected (they use the compiler's default).
set(pigs_flags -Wall -Wextra)
if(NOT PIGS_FMA)
  list(APPEND pigs_flags -ffp-contract=off)
endif()
if(PIGS_NATIVE)
  list(APPEND pigs_flags -march=native)
  set(pigs_native 1)
else()
  set(pigs_native 0)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" pigs_bt)
if(pigs_bt STREQUAL "RELEASE")
  list(APPEND pigs_flags -O3)
endif()
list(JOIN pigs_flags " " pigs_flags_str)
target_compile_options(_core PRIVATE ${pigs_flags})
set_source_files_properties(cpp/module.cpp PROPERTIES COMPILE_DEFINITIONS
  "PIGS_NATIVE_BUILD=${pigs_native};PIGS_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";PIGS_CXX_FLAGS=\"${pigs_flags_str}\";PIGS_XSIMD_INCLUDE=\"${xsimd_include}\"")

install(TARGETS _core LIBRARY DESTINATION pigs)

option(PIGS_BUILD_CPP_TESTS "Build standalone C++ unit tests (CTest)" OFF)
if(PIGS_BUILD_CPP_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
