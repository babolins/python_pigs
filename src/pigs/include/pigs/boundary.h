// Boundary conditions for D translational coordinates; port of pigs/boundary.py.
// Header-only, no allocation, no exceptions. Both types provide
//   double min_image(double d, int a) const   minimum image of a difference in dimension a
//   void wrap(double* x) const                wrap x[0..D-1] into [0, L) (in place)
//   void displacement(xi, xj, out) const      out[a] = min_image(xi[a] - xj[a], a)
// `out` may alias an input of displacement.
#pragma once

#include <array>
#include <cmath>

namespace pigs {

template <int D>
struct OpenBoundary {
    static constexpr int dim = D;
    static constexpr bool any_periodic = false;

    double min_image(double d, int /*a*/) const noexcept { return d; }
    void wrap(double* /*x*/) const noexcept {}
    void displacement(const double* xi, const double* xj, double* out) const noexcept {
        for (int a = 0; a < D; ++a) out[a] = xi[a] - xj[a];
    }
};

// Orthorhombic box with per-dimension periodic flags. Lengths of non-periodic dimensions
// are ignored (pass any value, e.g. inf).
template <int D>
class PeriodicBoundary {
public:
    static constexpr int dim = D;
    static constexpr bool any_periodic = true;

    PeriodicBoundary(const double* box, const bool* periodic) noexcept {
        for (int a = 0; a < D; ++a) {
            periodic_[a] = periodic[a];
            box_[a] = periodic[a] ? box[a] : 1.0;  // placeholder is never used
        }
    }

    double min_image(double d, int a) const noexcept {
        if (periodic_[a]) {
            // rint (half to even, default rounding mode) is odd-symmetric, so
            // min_image(-d) == -min_image(d) exactly, even at |d| = L/2.
            return d - box_[a] * std::nearbyint(d / box_[a]);
        }
        return d;
    }

    void wrap(double* x) const noexcept {
        for (int a = 0; a < D; ++a) {
            if (!periodic_[a]) continue;
            const double length = box_[a];
            double r = x[a] - length * std::floor(x[a] / length);
            // Rounding can leave r just below 0 or equal to L; both fixes are exact.
            if (r < 0.0) r += length;
            if (r >= length) r -= length;
            x[a] = r;
        }
    }

    void displacement(const double* xi, const double* xj, double* out) const noexcept {
        for (int a = 0; a < D; ++a) out[a] = min_image(xi[a] - xj[a], a);
    }

private:
    std::array<double, D> box_{};
    std::array<bool, D> periodic_{};
};

}  // namespace pigs
