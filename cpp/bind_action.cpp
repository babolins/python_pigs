// Bindings of the actions (pigs._core) and of the extrapolated-action helpers (testing).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>

#include <cstdint>
#include <stdexcept>
#include <utility>

#include "action.h"
#include "bindings.h"

namespace nb = nanobind;

namespace pigs {

namespace {

using Vec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The arrays must cover every slice.
void check_len(const Vec& v, std::int64_t n, const char* name) {
    if (static_cast<std::int64_t>(v.shape(0)) != n)
        throw std::invalid_argument(std::string(name) + " must have length n_slices");
}

template <class A>
void bind_methods(nb::class_<A>& cls) {
    cls.def(
        "log_ratio_coarse",
        [](const A& a, Vec v_old, Vec v_new, std::int64_t s0, std::int64_t s1, std::int64_t k) {
            check_len(v_old, a.n_slices(), "v_old");
            check_len(v_new, a.n_slices(), "v_new");
            return a.log_ratio_coarse(v_old.data(), v_new.data(), s0, s1, k);
        },
        nb::arg("v_old"), nb::arg("v_new"), nb::arg("s0"), nb::arg("s1"), nb::arg("k"));
    cls.def(
        "log_ratio_full",
        [](const A& a, Vec v_old, Vec v_new, std::int64_t s0, std::int64_t s1) {
            check_len(v_old, a.n_slices(), "v_old");
            check_len(v_new, a.n_slices(), "v_new");
            const LogWeight r = a.log_ratio_full(v_old.data(), v_new.data(), s0, s1);
            return std::make_pair(r.value, r.ok);
        },
        nb::arg("v_old"), nb::arg("v_new"), nb::arg("s0"), nb::arg("s1"));
    cls.def(
        "coarse_dominated",
        [](const A& a, Vec v_old, Vec v_new, std::int64_t s0, std::int64_t s1) {
            check_len(v_old, a.n_slices(), "v_old");
            check_len(v_new, a.n_slices(), "v_new");
            return a.coarse_dominated(v_old.data(), v_new.data(), s0, s1);
        },
        nb::arg("v_old"), nb::arg("v_new"), nb::arg("s0"), nb::arg("s1"));
}

}  // namespace

void bind_action(nb::module_& m, nb::module_& testing) {
    nb::class_<PrimitiveAction> prim(m, "PrimitiveAction");
    prim.def(nb::init<double, std::int64_t>(), nb::arg("tau"), nb::arg("n_slices"));
    bind_methods(prim);

    nb::class_<ExtrapolatedAction> ext(m, "ExtrapolatedAction");
    ext.def(nb::init<double, std::int64_t, bool>(), nb::arg("tau"), nb::arg("n_slices"),
            nb::arg("raise_on_negative"));
    bind_methods(ext);

    testing.def(
        "log_shape",
        [](double x, double y) {
            const LogWeight r = log_shape(x, y);
            return std::make_pair(r.value, r.ok);
        },
        nb::arg("x"), nb::arg("y"));
    testing.def(
        "block_log_weight",
        [](Vec v, std::int64_t i, double tau) {
            if (i < 0 || i + 4 >= static_cast<std::int64_t>(v.shape(0)))
                throw std::invalid_argument("block_log_weight: block outside v");
            const LogWeight r = block_log_weight(v.data(), i, tau);
            return std::make_pair(r.value, r.ok);
        },
        nb::arg("v"), nb::arg("i"), nb::arg("tau"));
    testing.def(
        "block_coarse_dominated",
        [](Vec v, std::int64_t i, double tau) {
            if (i < 0 || i + 4 >= static_cast<std::int64_t>(v.shape(0)))
                throw std::invalid_argument("block_coarse_dominated: block outside v");
            return block_coarse_dominated(v.data(), i, tau);
        },
        nb::arg("v"), nb::arg("i"), nb::arg("tau"));
}

}  // namespace pigs
