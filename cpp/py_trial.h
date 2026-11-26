// The test-binding wrapper of Trial (pigs._core.testing.Trial). A header so that the engine
// binding can use the Trial of a bound object.
#pragma once

#include <nanobind/ndarray.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "trial.h"

namespace pigs {

namespace nb = nanobind;

using Vec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Mat = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Species = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

// Holds the plugin object: its cfuncs, context table and param arrays outlive every call.
class PyTrial {
public:
    explicit PyTrial(nb::object plugin)
        : plugin_(std::move(plugin)),
          trial_(*reinterpret_cast<const PigsTrialTerm*>(
              nb::cast<std::uintptr_t>(plugin_.attr("address")))) {}

    double log_ratio(Mat x_end, Mat u_end, std::int64_t p, Vec xp, Vec up, Species species) {
        const std::size_t n = x_end.shape(0), d = x_end.shape(1), w = u_end.shape(1);
        check(x_end, u_end, species);
        require(p >= 0 && static_cast<std::size_t>(p) < n, "p out of range");
        require(xp.shape(0) == d, "xp must have length d");
        require(up.shape(0) == w, "up must have length w");
        std::array<double, PIGS_WORK_SIZE> work{};
        nb::gil_scoped_release release;
        return trial_.log_ratio(x_end.data(), u_end.data(), species.data(), n, d, w, p, xp.data(),
                                up.data(), work.data());
    }

    double kinetic_local(Mat x_end, Mat u_end, Vec lam, Vec B, Species species) {
        const std::size_t n = x_end.shape(0), d = x_end.shape(1), w = u_end.shape(1);
        check(x_end, u_end, species);
        require(lam.shape(0) == n && B.shape(0) == n, "lam and B must have length n");
        nb::gil_scoped_release release;
        return trial_.kinetic_local(x_end.data(), u_end.data(), species.data(), n, d, w,
                                    lam.data(), B.data());
    }

    const Trial& trial() const { return trial_; }

private:
    static void check(const Mat& x_end, const Mat& u_end, const Species& species) {
        require(u_end.shape(0) == x_end.shape(0), "x_end and u_end must have the same rows");
        require(species.shape(0) == x_end.shape(0), "species must have length n");
        require(x_end.shape(1) <= PIGS_WORK_SIZE, "d exceeds PIGS_WORK_SIZE");
    }

    nb::object plugin_;
    Trial trial_;
};


}  // namespace pigs
