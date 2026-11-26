// Test bindings (pigs._core.testing.Energy) for energy.h: the cache over Numba-exported (or
// other) energy plugins, called with NumPy arrays. The cache arrays are shared, not copied.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bindings.h"
#include "energy.h"

#include "py_energy.h"

#include "bindings.h"

namespace nb = nanobind;

namespace pigs {

void bind_energy(nb::module_& m) {
    nb::class_<PyEnergy>(m, "Energy")
        .def(nb::init<const nb::list&, const std::string&, RwArr, RwArr, RwArr>(),
             nb::arg("plugins"), nb::arg("strategy"), nb::arg("v_slice"), nb::arg("e_particle"),
             nb::arg("pair"))
        .def("particle_energy", &PyEnergy::particle_energy, nb::arg("x_s"), nb::arg("u_s"),
             nb::arg("p"), nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("pair_out"))
        .def("slice_energy", &PyEnergy::slice_energy, nb::arg("x_s"), nb::arg("u_s"),
             nb::arg("species"), nb::arg("e_out"))
        .def("delta", &PyEnergy::delta, nb::arg("x_s"), nb::arg("u_s"), nb::arg("s"), nb::arg("p"),
             nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("pair_out"))
        .def("commit", &PyEnergy::commit, nb::arg("x_s"), nb::arg("u_s"), nb::arg("s"),
             nb::arg("p"), nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("dv"),
             nb::arg("pair_out"))
        .def("recompute", &PyEnergy::recompute, nb::arg("x"), nb::arg("u"), nb::arg("species"));
}

}  // namespace pigs
