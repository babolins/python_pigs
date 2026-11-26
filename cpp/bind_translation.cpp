// Test bindings (pigs._core.testing.TranslationDOF) for translation.h; the wrapper class is
// in py_translation.h.
#include "py_translation.h"

#include "bindings.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

void bind_translation(nb::module_& m) {
    nb::class_<PyTranslationDOF>(m, "TranslationDOF")
        .def(nb::init<int, RoVec, BoolVec, RoMat, RoMat, RoMat>(), "ndim"_a, "box"_a,
             "periodic"_a, "sigma_table"_a, "link_sigma_table"_a, "link_coef"_a)
        .def("sample_near", &PyTranslationDOF::sample_near, "old"_a, "sigma"_a, "rng"_a,
             "out"_a.noconvert())
        .def("log_near_density", &PyTranslationDOF::log_near_density, "x"_a, "centre"_a, "sigma"_a)
        .def("sample_bridge", &PyTranslationDOF::sample_bridge, "a"_a, "b"_a, "sigma"_a, "rng"_a,
             "out"_a.noconvert())
        .def("log_bridge_density", &PyTranslationDOF::log_bridge_density, "x"_a, "a"_a, "b"_a,
             "sigma"_a)
        .def("bridge_sigma", &PyTranslationDOF::bridge_sigma, "p"_a, "k"_a)
        .def("link_sigma", &PyTranslationDOF::link_sigma, "p"_a, "k"_a)
        .def("log_link", &PyTranslationDOF::log_link, "a"_a, "b"_a, "p"_a, "k"_a)
        .def("sample_rigid", &PyTranslationDOF::sample_rigid, "sigma"_a, "rng"_a,
             "transform"_a.noconvert())
        .def("apply_rigid", &PyTranslationDOF::apply_rigid, "transform"_a, "x"_a,
             "out"_a.noconvert())
        .def("project", &PyTranslationDOF::project, "x"_a.noconvert())
        .def("draw_near", &PyTranslationDOF::draw_near, "olds"_a, "sigma"_a, "rng"_a)
        .def("draw_bridge", &PyTranslationDOF::draw_bridge, "a"_a, "b"_a, "sigma"_a, "rng"_a, "n"_a)
        .def("bridge_log_densities", &PyTranslationDOF::bridge_log_densities, "xs"_a, "a"_a, "b"_a,
             "sigma"_a)
        .def("near_log_densities", &PyTranslationDOF::near_log_densities, "xs"_a, "centre"_a,
             "sigma"_a)
        .def("link_values", &PyTranslationDOF::link_values, "a"_a, "b"_a, "p"_a, "k"_a)
        .def("draw_rigid", &PyTranslationDOF::draw_rigid, "sigma"_a, "rng"_a, "n"_a)
        .def("apply_rigid_rows", &PyTranslationDOF::apply_rigid_rows, "transform"_a, "xs"_a);
}

}  // namespace pigs
