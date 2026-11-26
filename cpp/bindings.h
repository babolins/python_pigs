// Registration functions of the Python bindings of pigs._core. bind_basics, and the second
// module of bind_rotor and bind_action, register helpers that only the tests call
// (pigs._core.testing); the rest register the engine and its components in pigs._core.
#pragma once

#include <nanobind/nanobind.h>

namespace pigs {

void bind_basics(nanobind::module_& testing);  // rng, boundary, geometry helpers (bind_basics.cpp)
void bind_translation(nanobind::module_& m);   // TranslationDOF
void bind_rotor(nanobind::module_& m, nanobind::module_& testing);   // rotor table, LinearRotorDOF
void bind_action(nanobind::module_& m, nanobind::module_& testing);  // actions
void bind_energy(nanobind::module_& m);        // Energy (cache over the energy plugins)
void bind_trial(nanobind::module_& m);         // Trial (over the trial plugins)
void bind_builtins(nanobind::module_& m);      // builtin_terms, builtin_plugin
void bind_engine(nanobind::module_& m);        // Engine

}  // namespace pigs
