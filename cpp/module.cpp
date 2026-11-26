// pigs._core: the C++ engine (Engine, its components, the built-in physics terms) and, in the
// submodule pigs._core.testing, bindings of internals that only the tests call.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <pigs/version.h>

#include "bindings.h"

#include <string>

namespace nb = nanobind;

namespace pigs {

namespace {

#ifndef PIGS_BUILD_TYPE
#define PIGS_BUILD_TYPE "unknown"
#endif
#ifndef PIGS_CXX_FLAGS
#define PIGS_CXX_FLAGS ""
#endif
#ifndef PIGS_NATIVE_BUILD
#define PIGS_NATIVE_BUILD 0
#endif

std::string compiler_string() {
#if defined(__clang__)
    return "clang " + std::string(__clang_version__);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "unknown";
#endif
}

nb::dict build_info() {
    nb::dict d;
    d["compiler"] = compiler_string();
    d["cxx_flags"] = std::string(PIGS_CXX_FLAGS);
    d["native"] = static_cast<bool>(PIGS_NATIVE_BUILD);
    d["build_type"] = std::string(PIGS_BUILD_TYPE);
    d["xsimd_include"] = std::string(PIGS_XSIMD_INCLUDE);
    return d;
}

}  // namespace

}  // namespace pigs

NB_MODULE(_core, m) {
    m.doc() = "pigs C++ engine";
    m.attr("ABI_VERSION") = PIGS_ABI_VERSION;
    m.def("build_info", &pigs::build_info,
          "Compiler, flags, native-tuning flag, build type and xsimd include directory of this build.");

    nb::module_ testing = m.def_submodule(
        "testing", "Bindings of engine internals, for the tests only (not a public API).");
    pigs::bind_basics(testing);
    pigs::bind_translation(m);
    pigs::bind_rotor(m, testing);
    pigs::bind_action(m, testing);
    pigs::bind_energy(m);
    pigs::bind_trial(m);
    pigs::bind_builtins(m);
    pigs::bind_engine(m);
}
