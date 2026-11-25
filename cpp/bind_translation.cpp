// Test bindings (pigs._core.testing.TranslationDOF) for translation.h. The (D, Boundary)
// instantiation is type-erased behind a small virtual adapter; binding cost is irrelevant.
#include <nanobind/ndarray.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "bindings.h"
#include "py_boundary.h"
#include "py_rng.h"
#include "translation.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

namespace {

using RwVec = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using RoMat = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using NpMat = nb::ndarray<nb::numpy, double, nb::ndim<2>>;
using NpVec = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

NpMat new_matrix(std::size_t rows, std::size_t cols, double*& data) {
    data = new double[rows * cols > 0 ? rows * cols : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return {data, {rows, cols}, owner};
}

NpVec new_vector(std::size_t n, double*& data) {
    data = new double[n > 0 ? n : 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return {data, {n}, owner};
}

// Raw-pointer interface of one TranslationDOF<D, Boundary>.
struct Erased {
    virtual ~Erased() = default;
    virtual int ndim() const = 0;
    virtual void sample_near(const double*, double, Rng&, double*) const = 0;
    virtual double log_near_density(const double*, const double*, double) const = 0;
    virtual void sample_bridge(const double*, const double*, double, Rng&, double*) const = 0;
    virtual double log_bridge_density(const double*, const double*, const double*, double) const = 0;
    virtual double bridge_sigma(std::size_t, std::size_t) const = 0;
    virtual double link_sigma(std::size_t, std::size_t) const = 0;
    virtual double log_link(const double*, const double*, std::size_t, std::size_t) const = 0;
    virtual void sample_rigid(double, Rng&, double*) const = 0;
    virtual void apply_rigid(const double*, const double*, double*) const = 0;
    virtual void project(double*) const = 0;
};

template <int D, class Boundary>
struct Impl final : Erased {
    TranslationDOF<D, Boundary> dof;
    explicit Impl(TranslationDOF<D, Boundary> d) : dof(std::move(d)) {}
    int ndim() const override { return D; }
    void sample_near(const double* o, double s, Rng& r, double* out) const override {
        dof.sample_near(o, s, r, out);
    }
    double log_near_density(const double* x, const double* c, double s) const override {
        return dof.log_near_density(x, c, s);
    }
    void sample_bridge(const double* a, const double* b, double s, Rng& r,
                       double* out) const override {
        dof.sample_bridge(a, b, s, r, out);
    }
    double log_bridge_density(const double* x, const double* a, const double* b,
                              double s) const override {
        return dof.log_bridge_density(x, a, b, s);
    }
    double bridge_sigma(std::size_t p, std::size_t k) const override { return dof.bridge_sigma(p, k); }
    double link_sigma(std::size_t p, std::size_t k) const override { return dof.link_sigma(p, k); }
    double log_link(const double* a, const double* b, std::size_t p,
                    std::size_t k) const override {
        return dof.log_link(a, b, p, k);
    }
    void sample_rigid(double s, Rng& r, double* t) const override { dof.sample_rigid(s, r, t); }
    void apply_rigid(const double* t, const double* x, double* out) const override {
        dof.apply_rigid(t, x, out);
    }
    void project(double* x) const override { dof.project(x); }
};

class PyTranslationDOF {
public:
    PyTranslationDOF(int ndim, RoVec box, BoolVec periodic, RoMat sigma, RoMat link_sigma,
                     RoMat link_coef) {
        if (ndim < 1 || ndim > 3) throw nb::value_error("ndim must be 1, 2 or 3");
        if (box.shape(0) != static_cast<std::size_t>(ndim))
            throw nb::value_error("len(box) must equal ndim");
        n_ = sigma.shape(0);
        levels_ = sigma.shape(1);
        for (const RoMat* t : {&link_sigma, &link_coef})
            if (t->shape(0) != n_ || t->shape(1) != levels_)
                throw nb::value_error("the three tables must have the same shape");
        auto copy = [](const RoMat& t) {
            return std::vector<double>(t.data(), t.data() + t.size());
        };
        auto build = [&]<int D>(auto boundary) -> std::unique_ptr<Erased> {
            using B = decltype(boundary);
            return std::make_unique<Impl<D, B>>(TranslationDOF<D, B>(
                boundary, box.data(), periodic.data(), levels_, copy(sigma), copy(link_sigma),
                copy(link_coef)));
        };
        impl_ = with_boundary(box, periodic, [&](auto boundary) -> std::unique_ptr<Erased> {
            switch (ndim) {
                case 1: return build.template operator()<1>(boundary);
                case 2: return build.template operator()<2>(boundary);
                default: return build.template operator()<3>(boundary);
            }
        });
    }

    std::size_t d() const { return static_cast<std::size_t>(impl_->ndim()); }

    void check(std::size_t len, const char* name) const {
        if (len != d()) throw nb::value_error((std::string(name) + " must have length ndim").c_str());
    }
    void check_rows(const RoMat& m, const char* name) const {
        if (m.shape(1) != d())
            throw nb::value_error((std::string(name) + " must have ndim columns").c_str());
    }
    void check_pk(std::size_t p, std::size_t k) const {
        if (p >= n_ || k >= levels_) throw nb::index_error("particle or level out of range");
    }

    void sample_near(RoVec old, double sigma, nb::object rng, RwVec out) const {
        check(old.shape(0), "old");
        check(out.shape(0), "out");
        Rng r = rng_from_generator(rng);
        impl_->sample_near(old.data(), sigma, r, out.data());
    }
    double log_near_density(RoVec x, RoVec centre, double sigma) const {
        check(x.shape(0), "x");
        check(centre.shape(0), "centre");
        return impl_->log_near_density(x.data(), centre.data(), sigma);
    }
    void sample_bridge(RoVec a, RoVec b, double sigma, nb::object rng, RwVec out) const {
        check(a.shape(0), "a");
        check(b.shape(0), "b");
        check(out.shape(0), "out");
        Rng r = rng_from_generator(rng);
        impl_->sample_bridge(a.data(), b.data(), sigma, r, out.data());
    }
    double log_bridge_density(RoVec x, RoVec a, RoVec b, double sigma) const {
        check(x.shape(0), "x");
        check(a.shape(0), "a");
        check(b.shape(0), "b");
        return impl_->log_bridge_density(x.data(), a.data(), b.data(), sigma);
    }
    double bridge_sigma(std::size_t p, std::size_t k) const {
        check_pk(p, k);
        return impl_->bridge_sigma(p, k);
    }
    double link_sigma(std::size_t p, std::size_t k) const {
        check_pk(p, k);
        return impl_->link_sigma(p, k);
    }
    double log_link(RoVec a, RoVec b, std::size_t p, std::size_t k) const {
        check(a.shape(0), "a");
        check(b.shape(0), "b");
        check_pk(p, k);
        return impl_->log_link(a.data(), b.data(), p, k);
    }
    void sample_rigid(double sigma, nb::object rng, RwVec transform) const {
        check(transform.shape(0), "transform");
        Rng r = rng_from_generator(rng);
        impl_->sample_rigid(sigma, r, transform.data());
    }
    void apply_rigid(RoVec transform, RoVec x, RwVec out) const {
        check(transform.shape(0), "transform");
        check(x.shape(0), "x");
        check(out.shape(0), "out");
        impl_->apply_rigid(transform.data(), x.data(), out.data());
    }
    void project(RwVec x) const {
        check(x.shape(0), "x");
        impl_->project(x.data());
    }

    // Vectorised helpers (signatures of tests/helpers/harness.py).
    NpMat draw_near(RoMat olds, double sigma, nb::object rng) const {
        check_rows(olds, "olds");
        Rng r = rng_from_generator(rng);
        double* out;
        auto arr = new_matrix(olds.shape(0), d(), out);
        for (std::size_t i = 0; i < olds.shape(0); ++i)
            impl_->sample_near(olds.data() + i * d(), sigma, r, out + i * d());
        return arr;
    }
    NpMat draw_bridge(RoVec a, RoVec b, double sigma, nb::object rng, std::size_t n) const {
        check(a.shape(0), "a");
        check(b.shape(0), "b");
        Rng r = rng_from_generator(rng);
        double* out;
        auto arr = new_matrix(n, d(), out);
        for (std::size_t i = 0; i < n; ++i)
            impl_->sample_bridge(a.data(), b.data(), sigma, r, out + i * d());
        return arr;
    }
    NpVec bridge_log_densities(RoMat xs, RoVec a, RoVec b, double sigma) const {
        check_rows(xs, "xs");
        check(a.shape(0), "a");
        check(b.shape(0), "b");
        double* out;
        auto arr = new_vector(xs.shape(0), out);
        for (std::size_t i = 0; i < xs.shape(0); ++i)
            out[i] = impl_->log_bridge_density(xs.data() + i * d(), a.data(), b.data(), sigma);
        return arr;
    }
    NpVec near_log_densities(RoMat xs, RoVec centre, double sigma) const {
        check_rows(xs, "xs");
        check(centre.shape(0), "centre");
        double* out;
        auto arr = new_vector(xs.shape(0), out);
        for (std::size_t i = 0; i < xs.shape(0); ++i)
            out[i] = impl_->log_near_density(xs.data() + i * d(), centre.data(), sigma);
        return arr;
    }
    NpVec link_values(RoMat a, RoMat b, std::size_t p, std::size_t k) const {
        check_rows(a, "a");
        check_rows(b, "b");
        if (a.shape(0) != b.shape(0)) throw nb::value_error("a and b must have the same length");
        check_pk(p, k);
        double* out;
        auto arr = new_vector(a.shape(0), out);
        for (std::size_t i = 0; i < a.shape(0); ++i)
            out[i] = impl_->log_link(a.data() + i * d(), b.data() + i * d(), p, k);
        return arr;
    }
    NpMat draw_rigid(double sigma, nb::object rng, std::size_t n) const {
        Rng r = rng_from_generator(rng);
        double* out;
        auto arr = new_matrix(n, d(), out);
        for (std::size_t i = 0; i < n; ++i) impl_->sample_rigid(sigma, r, out + i * d());
        return arr;
    }
    NpMat apply_rigid_rows(RoVec transform, RoMat xs) const {
        check(transform.shape(0), "transform");
        check_rows(xs, "xs");
        double* out;
        auto arr = new_matrix(xs.shape(0), d(), out);
        for (std::size_t i = 0; i < xs.shape(0); ++i)
            impl_->apply_rigid(transform.data(), xs.data() + i * d(), out + i * d());
        return arr;
    }

private:
    std::unique_ptr<Erased> impl_;
    std::size_t n_ = 0, levels_ = 0;
};

}  // namespace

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
