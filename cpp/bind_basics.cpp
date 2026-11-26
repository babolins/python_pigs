// Bindings for the tests (pigs._core.testing) for rng.h, boundary.h and geometry.h.
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>

#include <cmath>
#include <cstdint>
#include <string>

#include "bindings.h"
#include "boundary.h"
#include "geometry.h"
#include "py_boundary.h"
#include "py_rng.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

namespace {

using RwVec = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using RwMat = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

nb::ndarray<nb::numpy, double, nb::ndim<1>> new_doubles(std::size_t n, double*& data) {
    data = new double[n > 0 ? n : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return {data, {n}, owner};
}

void check_vec3(const RoVec& v, const char* name) {
    if (v.shape(0) != 3)
        throw nb::value_error((std::string(name) + " must have length 3").c_str());
}
void check_vec3(const RwVec& v, const char* name) {
    if (v.shape(0) != 3)
        throw nb::value_error((std::string(name) + " must have length 3").c_str());
}

void check_sigma(double sigma) {
    if (!(sigma >= 0.0)) throw nb::value_error("sigma must be >= 0 (and not NaN)");
}

void bind_rng(nb::module_& m) {
    m.def("uniform_n", [](nb::object generator, std::size_t n) {
        Rng rng = rng_from_generator(generator);
        double* out;
        auto arr = new_doubles(n, out);
        for (std::size_t i = 0; i < n; ++i) out[i] = rng.uniform();
        return arr;
    }, "rng"_a, "n"_a);
    m.def("normal_n", [](nb::object generator, std::size_t n) {
        Rng rng = rng_from_generator(generator);
        double* out;
        auto arr = new_doubles(n, out);
        for (std::size_t i = 0; i < n; ++i) out[i] = rng.normal();
        return arr;
    }, "rng"_a, "n"_a);
    m.def("index_n", [](nb::object generator, std::int64_t n_max, std::size_t n) {
        if (n_max < 1) throw nb::value_error("n_max must be >= 1");
        Rng rng = rng_from_generator(generator);
        auto* out = new std::int64_t[n > 0 ? n : 1];
        nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
        for (std::size_t i = 0; i < n; ++i) out[i] = rng.index(n_max);
        return nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>>(out, {n}, owner);
    }, "rng"_a, "n_max"_a, "n"_a);
}

void bind_boundary(nb::module_& m) {
    m.def("min_image", [](double d, int a, RoVec box, BoolVec periodic) {
        return with_boundary(box, periodic, [&](const auto& b) {
            if (a < 0 || a >= static_cast<int>(box.shape(0)))
                throw nb::value_error("dimension a out of range for ndim");
            return b.min_image(d, a);
        });
    }, "d"_a, "a"_a, "box"_a, "periodic"_a);
    m.def("wrap", [](RwVec x, RoVec box, BoolVec periodic) {
        with_boundary(box, periodic, [&](const auto& b) {
            if (x.shape(0) != box.shape(0)) throw nb::value_error("len(x) must equal ndim");
            b.wrap(x.data());
            return 0;
        });
    }, "x"_a.noconvert(), "box"_a, "periodic"_a);
    m.def("displacement", [](RoVec xi, RoVec xj, RwVec out, RoVec box, BoolVec periodic) {
        with_boundary(box, periodic, [&](const auto& b) {
            if (xi.shape(0) != box.shape(0) || xj.shape(0) != box.shape(0) ||
                out.shape(0) != box.shape(0))
                throw nb::value_error("len(xi), len(xj) and len(out) must equal ndim");
            b.displacement(xi.data(), xj.data(), out.data());
            return 0;
        });
    }, "xi"_a, "xj"_a, "out"_a.noconvert(), "box"_a, "periodic"_a);
}

nb::tuple to_tuple(const Vec3& v) { return nb::make_tuple(v[0], v[1], v[2]); }

void bind_geometry(nb::module_& m) {
    m.def("safe_acos", &safe_acos, "c"_a);
    m.def("angle_between", [](RoVec a, RoVec b) {
        check_vec3(a, "a");
        check_vec3(b, "b");
        return angle_between(a.data(), b.data());
    }, "a"_a, "b"_a);
    m.def("perpendicular_basis", [](RoVec u) {
        check_vec3(u, "u");
        auto [e1, e2] = perpendicular_basis(u.data());
        return nb::make_tuple(to_tuple(e1), to_tuple(e2));
    }, "u"_a);
    m.def("random_perpendicular_axis", [](RoVec u, nb::object generator) {
        check_vec3(u, "u");
        Rng rng = rng_from_generator(generator);
        return to_tuple(random_perpendicular_axis(u.data(), rng));
    }, "u"_a, "rng"_a);
    m.def("rotate_about_axis", [](RoVec v, RoVec axis, double angle, RwVec out) {
        check_vec3(v, "v");
        check_vec3(axis, "axis");
        check_vec3(out, "out");
        rotate_about_axis(v.data(), axis.data(), angle, out.data());
    }, "v"_a, "axis"_a, "angle"_a, "out"_a.noconvert());
    m.def("rotation_matrix", [](RoVec axis, double angle, RwMat out) {
        check_vec3(axis, "axis");
        if (out.shape(0) != 3 || out.shape(1) != 3)
            throw nb::value_error("out must have shape (3, 3)");
        rotation_matrix(axis.data(), angle, out.data());
    }, "axis"_a, "angle"_a, "out"_a.noconvert());
    m.def("sample_truncated_angle", [](double sigma, nb::object generator) {
        check_sigma(sigma);
        Rng rng = rng_from_generator(generator);
        return sample_truncated_angle(sigma, rng);
    }, "sigma"_a, "rng"_a);
    m.def("sample_truncated_rayleigh", [](double sigma, nb::object generator) {
        check_sigma(sigma);
        Rng rng = rng_from_generator(generator);
        return sample_truncated_rayleigh(sigma, rng);
    }, "sigma"_a, "rng"_a);
    m.def("normalized_midpoint", [](RoVec a, RoVec b) {
        check_vec3(a, "a");
        check_vec3(b, "b");
        return to_tuple(normalized_midpoint(a.data(), b.data()));
    }, "a"_a, "b"_a);
}

}  // namespace

void bind_basics(nb::module_& m) {
    bind_rng(m);
    bind_boundary(m);
    bind_geometry(m);
}

}  // namespace pigs
