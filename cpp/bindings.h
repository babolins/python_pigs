// Registration functions for the test bindings in pigs._core.testing (phase B1).
// One translation unit per team; each defines exactly one of these.
#pragma once

#include <nanobind/nanobind.h>

namespace pigs {

void bind_basics(nanobind::module_& m);       // rng, boundary, geometry   (cpp/bind_basics.cpp)
void bind_translation(nanobind::module_& m);  // TranslationDOF            (cpp/bind_translation.cpp)
void bind_rotor(nanobind::module_& m);        // propagator, LinearRotorDOF (cpp/bind_rotor.cpp)
void bind_action(nanobind::module_& m);       // actions                   (cpp/bind_action.cpp)
void bind_energy(nanobind::module_& m);       // Energy (cache + plugins)  (cpp/bind_energy.cpp)
void bind_trial(nanobind::module_& m);        // Trial (plugin)            (cpp/bind_trial.cpp)
void bind_builtins(nanobind::module_& m);     // builtin_terms, builtin_plugin (cpp/bind_builtins.cpp)
void bind_engine(nanobind::module_& m);       // Engine (pigs._core, not testing) (cpp/bind_engine.cpp)

}  // namespace pigs
