// Bindings for rotor_propagator.h and linear_rotor.h.
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "bindings.h"
#include "linear_rotor.h"
#include "py_rng.h"
#include "rotor_propagator.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

namespace {

using RoArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using RoVec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using RwVec = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using RoMat = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using RoTensor = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using RoInts = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using NpArray = nb::ndarray<nb::numpy, double, nb::c_contig>;

// A new NumPy array of the given shape owning its data (uninitialised); data is set.
NpArray new_array(std::initializer_list<std::size_t> shape, double*& data) {
    std::size_t n = 1;
    for (std::size_t s : shape) n *= s;
    data = new double[n > 0 ? n : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    std::vector<std::size_t> dims(shape);
    return NpArray(data, dims.size(), dims.data(), owner);
}

NpArray from_vector(const std::vector<double>& v, std::initializer_list<std::size_t> shape) {
    double* data;
    NpArray a = new_array(shape, data);
    std::copy(v.begin(), v.end(), data);
    return a;
}

void check_vec3(const RoVec& v, const char* name) {
    if (v.shape(0) != 3) throw nb::value_error((std::string(name) + " must have length 3").c_str());
}
void check_vec3(const RwVec& v, const char* name) {
    if (v.shape(0) != 3) throw nb::value_error((std::string(name) + " must have length 3").c_str());
}
void check_rows3(const RoMat& m, const char* name) {
    if (m.shape(1) != 3)
        throw nb::value_error((std::string(name) + " must have shape (n, 3)").c_str());
}
void check_sigma(double sigma) {
    if (!(sigma >= 0.0)) throw nb::value_error("sigma must be >= 0 (and not NaN)");
}
void check_transform(const RoVec& t) {
    if (t.shape(0) != 9) throw nb::value_error("transform must have length 9");
}

// Apply f to the (any-shape, C-contiguous) input elementwise, returning an array of its shape.
template <class F>
NpArray map_array(const RoArr& c, F&& f) {
    std::vector<std::size_t> dims(c.ndim());
    std::size_t n = 1;
    for (std::size_t i = 0; i < c.ndim(); ++i) n *= dims[i] = c.shape(i);
    double* data = new double[n > 0 ? n : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    NpArray out(data, dims.size(), dims.data(), owner);
    f(c.data(), n, data);
    return out;
}

}  // namespace

void bind_rotor(nb::module_& m, nb::module_& testing) {
    // ---- propagator (series, integral and interpolation helpers: tests only)
    nb::module_& t = testing;
    t.def("required_lmax", &required_lmax, "B_tau"_a, "cutoff"_a = kDefaultExponentCutoff);
    t.def("log_density_series", [](RoArr c, double B_tau, int lmax) {
        return map_array(c, [&](const double* in, std::size_t n, double* out) {
            log_density_series(in, n, B_tau, lmax, out);
        });
    }, "cos_gamma"_a, "B_tau"_a, "lmax"_a);
    t.def("log_density_integral", [](RoArr c, double B_tau) {
        return map_array(c, [&](const double* in, std::size_t n, double* out) {
            log_density_integral(in, n, B_tau, out);
        });
    }, "cos_gamma"_a, "B_tau"_a);
    t.def("log_density", [](RoArr c, double B_tau, double cutoff) {
        return map_array(c, [&](const double* in, std::size_t n, double* out) {
            log_density(in, n, B_tau, out, cutoff);
        });
    }, "cos_gamma"_a, "B_tau"_a, "cutoff"_a = kDefaultExponentCutoff);
    m.def("rotor_propagator_table", [](RoArr B_taus, std::int64_t n_bins) {
        if (B_taus.ndim() != 1)
            throw nb::value_error("B_tau must be a non-empty 1-D array");
        if (n_bins < 2) throw nb::value_error("n_bins must be >= 2");
        const std::size_t k = B_taus.shape(0);
        const std::size_t nb_ = static_cast<std::size_t>(n_bins);
        return from_vector(rotor_propagator_table(B_taus.data(), k, nb_), {k, nb_});
    }, "B_tau_values"_a, "n_bins"_a);
    t.def("interpolate", [](RoVec row, double cos_gamma) {
        if (row.shape(0) < 2) throw nb::value_error("row must have at least 2 entries");
        return interpolate(row.data(), row.shape(0), cos_gamma);
    }, "row"_a, "cos_gamma"_a);

    // ---- LinearRotorDOF
    nb::class_<LinearRotorDOF>(m, "LinearRotorDOF")
        .def("__init__", [](LinearRotorDOF* self, RoMat sigma, RoMat link_sigma, RoInts table_of,
                            RoTensor tables) {
            const std::size_t np = table_of.shape(0), nl = sigma.shape(1);
            if (sigma.shape(0) != np || link_sigma.shape(0) != np || link_sigma.shape(1) != nl ||
                tables.shape(1) != nl || tables.shape(2) < 2)
                throw nb::value_error("inconsistent table shapes");
            const std::int64_t nt = static_cast<std::int64_t>(tables.shape(0));
            for (std::size_t i = 0; i < np; ++i)
                if (table_of.data()[i] < -1 || table_of.data()[i] >= nt)
                    throw nb::value_error("table_of out of range");
            new (self) LinearRotorDOF(
                std::vector<double>(sigma.data(), sigma.data() + np * nl),
                std::vector<double>(link_sigma.data(), link_sigma.data() + np * nl),
                std::vector<std::int64_t>(table_of.data(), table_of.data() + np),
                std::vector<double>(tables.data(), tables.data() + tables.size()), nl,
                tables.shape(2));
        }, "sigma_table"_a, "link_sigma_table"_a, "table_of"_a, "tables"_a)
        .def_prop_ro("n_particles", &LinearRotorDOF::n_particles)
        .def_prop_ro("n_levels", &LinearRotorDOF::n_levels)
        .def_prop_ro("n_bins", &LinearRotorDOF::n_bins)
        // ---- DOFKernels-named single calls
        .def("sample_near", [](const LinearRotorDOF& d, RoVec old, double sigma, nb::object gen,
                               RwVec out) {
            check_vec3(old, "old"); check_vec3(out, "out"); check_sigma(sigma);
            Rng rng = rng_from_generator(gen);
            d.sample_near(old.data(), sigma, rng, out.data());
        }, "old"_a, "sigma"_a, "rng"_a, "out"_a)
        .def("sample_bridge", [](const LinearRotorDOF& d, RoVec a, RoVec b, double sigma,
                                 nb::object gen, RwVec out) {
            check_vec3(a, "a"); check_vec3(b, "b"); check_vec3(out, "out"); check_sigma(sigma);
            Rng rng = rng_from_generator(gen);
            d.sample_bridge(a.data(), b.data(), sigma, rng, out.data());
        }, "a"_a, "b"_a, "sigma"_a, "rng"_a, "out"_a)
        .def("log_near_density", [](const LinearRotorDOF& d, RoVec x, RoVec centre, double sigma) {
            check_vec3(x, "x"); check_vec3(centre, "centre"); check_sigma(sigma);
            return d.log_near_density(x.data(), centre.data(), sigma);
        }, "x"_a, "centre"_a, "sigma"_a)
        .def("log_bridge_density", [](const LinearRotorDOF& d, RoVec x, RoVec a, RoVec b,
                                      double sigma) {
            check_vec3(x, "x"); check_vec3(a, "a"); check_vec3(b, "b"); check_sigma(sigma);
            return d.log_bridge_density(x.data(), a.data(), b.data(), sigma);
        }, "x"_a, "a"_a, "b"_a, "sigma"_a)
        .def("bridge_sigma", [](const LinearRotorDOF& d, std::int64_t p, std::int64_t k) {
            if (p < 0 || p >= static_cast<std::int64_t>(d.n_particles()) || k < 0 ||
                k >= static_cast<std::int64_t>(d.n_levels()))
                throw nb::index_error("particle or level out of range");
            return d.bridge_sigma(p, k);
        }, "p"_a, "k"_a)
        .def("link_sigma", [](const LinearRotorDOF& d, std::int64_t p, std::int64_t k) {
            if (p < 0 || p >= static_cast<std::int64_t>(d.n_particles()) || k < 0 ||
                k >= static_cast<std::int64_t>(d.n_levels()))
                throw nb::index_error("particle or level out of range");
            return d.link_sigma(p, k);
        }, "p"_a, "k"_a)
        .def("log_link", [](const LinearRotorDOF& d, RoVec a, RoVec b, std::int64_t p,
                            std::int64_t k) {
            check_vec3(a, "a"); check_vec3(b, "b");
            if (p < 0 || p >= static_cast<std::int64_t>(d.n_particles()) || k < 0 ||
                k >= static_cast<std::int64_t>(d.n_levels()))
                throw nb::index_error("particle or level out of range");
            return d.log_link(a.data(), b.data(), p, k);
        }, "a"_a, "b"_a, "p"_a, "k"_a)
        .def("sample_rigid", [](const LinearRotorDOF& d, double sigma, nb::object gen,
                                RwVec transform) {
            if (transform.shape(0) != 9) throw nb::value_error("transform must have length 9");
            check_sigma(sigma);
            Rng rng = rng_from_generator(gen);
            d.sample_rigid(sigma, rng, transform.data());
        }, "sigma"_a, "rng"_a, "transform"_a)
        .def("apply_rigid", [](const LinearRotorDOF& d, RoVec transform, RoVec x, RwVec out) {
            check_transform(transform); check_vec3(x, "x"); check_vec3(out, "out");
            d.apply_rigid(transform.data(), x.data(), out.data());
        }, "transform"_a, "x"_a, "out"_a)
        .def("project", [](const LinearRotorDOF& d, RwVec x) {
            check_vec3(x, "x");
            d.project(x.data());
        }, "x"_a)
        // ---- vectorised helpers (one call per row)
        .def("draw_near", [](const LinearRotorDOF& d, RoMat olds, double sigma, nb::object gen) {
            check_rows3(olds, "olds"); check_sigma(sigma);
            Rng rng = rng_from_generator(gen);
            const std::size_t n = olds.shape(0);
            double* out;
            NpArray res = new_array({n, 3}, out);
            for (std::size_t i = 0; i < n; ++i)
                d.sample_near(olds.data() + 3 * i, sigma, rng, out + 3 * i);
            return res;
        }, "olds"_a, "sigma"_a, "rng"_a)
        .def("draw_bridge", [](const LinearRotorDOF& d, RoVec a, RoVec b, double sigma,
                               nb::object gen, std::int64_t n) {
            check_vec3(a, "a"); check_vec3(b, "b"); check_sigma(sigma);
            if (n < 0) throw nb::value_error("n must be >= 0");
            Rng rng = rng_from_generator(gen);
            double* out;
            NpArray res = new_array({static_cast<std::size_t>(n), 3}, out);
            for (std::int64_t i = 0; i < n; ++i)
                d.sample_bridge(a.data(), b.data(), sigma, rng, out + 3 * i);
            return res;
        }, "a"_a, "b"_a, "sigma"_a, "rng"_a, "n"_a)
        .def("bridge_log_densities", [](const LinearRotorDOF& d, RoMat xs, RoVec a, RoVec b,
                                        double sigma) {
            check_rows3(xs, "xs"); check_vec3(a, "a"); check_vec3(b, "b"); check_sigma(sigma);
            const std::size_t n = xs.shape(0);
            double* out;
            NpArray res = new_array({n}, out);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = d.log_bridge_density(xs.data() + 3 * i, a.data(), b.data(), sigma);
            return res;
        }, "xs"_a, "a"_a, "b"_a, "sigma"_a)
        .def("near_log_densities", [](const LinearRotorDOF& d, RoMat xs, RoVec centre,
                                      double sigma) {
            check_rows3(xs, "xs"); check_vec3(centre, "centre"); check_sigma(sigma);
            const std::size_t n = xs.shape(0);
            double* out;
            NpArray res = new_array({n}, out);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = d.log_near_density(xs.data() + 3 * i, centre.data(), sigma);
            return res;
        }, "xs"_a, "centre"_a, "sigma"_a)
        .def("link_values", [](const LinearRotorDOF& d, RoMat a, RoMat b, std::int64_t p,
                               std::int64_t k) {
            check_rows3(a, "a"); check_rows3(b, "b");
            if (a.shape(0) != b.shape(0)) throw nb::value_error("a and b must have equal length");
            if (p < 0 || p >= static_cast<std::int64_t>(d.n_particles()) || k < 0 ||
                k >= static_cast<std::int64_t>(d.n_levels()))
                throw nb::index_error("particle or level out of range");
            const std::size_t n = a.shape(0);
            double* out;
            NpArray res = new_array({n}, out);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = d.log_link(a.data() + 3 * i, b.data() + 3 * i, p, k);
            return res;
        }, "a"_a, "b"_a, "p"_a, "k"_a)
        .def("draw_rigid", [](const LinearRotorDOF& d, double sigma, nb::object gen,
                              std::int64_t n) {
            check_sigma(sigma);
            if (n < 0) throw nb::value_error("n must be >= 0");
            Rng rng = rng_from_generator(gen);
            double* out;
            NpArray res = new_array({static_cast<std::size_t>(n), 9}, out);
            for (std::int64_t i = 0; i < n; ++i) d.sample_rigid(sigma, rng, out + 9 * i);
            return res;
        }, "sigma"_a, "rng"_a, "n"_a)
        .def("apply_rigid_rows", [](const LinearRotorDOF& d, RoVec transform, RoMat xs) {
            check_transform(transform); check_rows3(xs, "xs");
            const std::size_t n = xs.shape(0);
            double* out;
            NpArray res = new_array({n, 3}, out);
            for (std::size_t i = 0; i < n; ++i)
                d.apply_rigid(transform.data(), xs.data() + 3 * i, out + 3 * i);
            return res;
        }, "transform"_a, "xs"_a);
}

}  // namespace pigs
