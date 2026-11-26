// pigs._core: the C++ engine. Phase B0 only reports how the module was built.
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
    pigs::bind_translation(testing);
    pigs::bind_rotor(testing);
    pigs::bind_action(testing);
    pigs::bind_energy(testing);
    pigs::bind_trial(testing);
    pigs::bind_builtins(m);
    pigs::bind_engine(m);
}
