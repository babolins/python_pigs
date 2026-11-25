// Binding-side helper: dispatch on the runtime ndim and boundary kind. Not for engine headers.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>

#include "boundary.h"

namespace pigs {

using RoVec = nanobind::ndarray<const double, nanobind::ndim<1>, nanobind::c_contig,
                                nanobind::device::cpu>;
using BoolVec = nanobind::ndarray<const bool, nanobind::ndim<1>, nanobind::c_contig,
                                  nanobind::device::cpu>;

// Validate (box, periodic) and call f with the boundary of the runtime ndim (= len(box)):
// OpenBoundary<D> if no dimension is periodic, else PeriodicBoundary<D>. f must return the
// same type for every instantiation.
template <class F>
auto with_boundary(const RoVec& box, const BoolVec& periodic, F&& f) {
    namespace nb = nanobind;
    const std::size_t n = box.shape(0);
    if (n < 1 || n > 3) throw nb::value_error("ndim (len(box)) must be 1, 2 or 3");
    if (periodic.shape(0) != n) throw nb::value_error("len(periodic) must equal ndim");
    bool any = false;
    for (std::size_t a = 0; a < n; ++a) any = any || periodic.data()[a];
    auto dispatch = [&]<int D>() {
        if (any) return f(PeriodicBoundary<D>(box.data(), periodic.data()));
        return f(OpenBoundary<D>());
    };
    switch (n) {
        case 1: return dispatch.template operator()<1>();
        case 2: return dispatch.template operator()<2>();
        default: return dispatch.template operator()<3>();
    }
}

}  // namespace pigs
