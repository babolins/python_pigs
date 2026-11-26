cmake_minimum_required(VERSION 3.18)
project(pigs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PIGS_NATIVE "Tune for the build machine (-march=native); OFF for portable wheels" ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nb_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(APPEND CMAKE_PREFIX_PATH "${nb_dir}")
find_package(nanobind CONFIG REQUIRED)

# NumPy headers and libnpyrandom.a (statically linked; used from phase B1 on).
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "import numpy, os; print(numpy.get_include()); print(os.path.join(os.path.dirname(numpy.__file__), 'random', 'lib'))"
  OUTPUT_VARIABLE np_out OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" np_out "${np_out}")
list(GET np_out 0 NUMPY_INCLUDE)
list(GET np_out 1 NPYRANDOM_LIBDIR)
find_library(NPYRANDOM npyrandom PATHS "${NPYRANDOM_LIBDIR}" NO_DEFAULT_PATH REQUIRED)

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
target_include_directories(_core PRIVATE src/pigs/include cpp "${NUMPY_INCLUDE}")
target_link_libraries(_core PRIVATE "${NPYRANDOM}")

# Flags for our sources only (nanobind's own targets are left alone).
# No FMA contraction: results must match the Numba kernels (and exact symmetries hold).
set(pigs_flags -Wall -Wextra -ffp-contract=off)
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
  "PIGS_NATIVE_BUILD=${pigs_native};PIGS_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";PIGS_CXX_FLAGS=\"${pigs_flags_str}\"")

install(TARGETS _core LIBRARY DESTINATION pigs)
