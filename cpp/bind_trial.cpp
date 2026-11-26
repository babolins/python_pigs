// Test bindings (pigs._core.testing.Trial) for trial.h: a Trial built from a Python plugin object
// (pigs._plugins.trial_plugin) whose `address` is that of a PigsTrialTerm struct.
#include "py_trial.h"

#include "bindings.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

void bind_trial(nb::module_& m) {
    nb::class_<PyTrial>(m, "Trial")
        .def(nb::init<const nb::list&>(), "plugins"_a)
        .def("log_ratio", &PyTrial::log_ratio, "x_end"_a, "u_end"_a, "p"_a, "xp"_a, "up"_a,
             "species"_a)
        .def("kinetic_local", &PyTrial::kinetic_local, "x_end"_a, "u_end"_a, "lam"_a, "B"_a,
             "species"_a);
}

}  // namespace pigs
