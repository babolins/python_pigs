// Linear-rotor degree of freedom (a unit vector on S^2); port of pigs/dof/linear_rotor.py.
// Holds the per-particle tables prepared by LinearRotor.prepare_tables; the per-bead methods
// mirror the DOFKernels of the Numba DOF (same names and arguments). Vectors are length-3
// pointers, `out` may alias an input, nothing allocates or throws. Python-free.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "geometry.h"
#include "rng.h"
#include "rotor_propagator.h"

namespace pigs {

class LinearRotorDOF {
public:
    // sigma_table, link_sigma_table: (n_particles, n_levels), row-major.
    // table_of: per particle an index into `tables`, or -1 for B = 0 (a delta link).
    // tables: (n_distinct_B, n_levels, n_bins) of ln rho, row-major (n_bins >= 2).
    LinearRotorDOF(std::vector<double> sigma_table, std::vector<double> link_sigma_table,
                   std::vector<std::int64_t> table_of, std::vector<double> tables,
                   std::size_t n_levels, std::size_t n_bins)
        : sigma_table_(std::move(sigma_table)),
          link_sigma_table_(std::move(link_sigma_table)),
          table_of_(std::move(table_of)),
          tables_(std::move(tables)),
          n_levels_(n_levels),
          n_bins_(n_bins) {}

    std::size_t n_particles() const noexcept { return table_of_.size(); }
    std::size_t n_levels() const noexcept { return n_levels_; }
    std::size_t n_bins() const noexcept { return n_bins_; }

    // port of linear_rotor.py: sample_near / _rotate_near. out may alias old.
    void sample_near(const double* old, double sigma, Rng& rng, double* out) const noexcept {
        rotate_near(old, sigma, rng, out);
    }
    // port of linear_rotor.py: sample_bridge.
    void sample_bridge(const double* a, const double* b, double sigma, Rng& rng,
                       double* out) const noexcept {
        const Vec3 mid = normalized_midpoint(a, b);
        rotate_near(mid.data(), sigma, rng, out);
    }
    // port of linear_rotor.py: log_near_density / _log_rotation_density.
    double log_near_density(const double* x, const double* centre, double sigma) const noexcept {
        return log_rotation_density(x, centre, sigma);
    }
    double log_bridge_density(const double* x, const double* a, const double* b,
                              double sigma) const noexcept {
        const Vec3 mid = normalized_midpoint(a, b);
        return log_rotation_density(x, mid.data(), sigma);
    }
    double bridge_sigma(std::int64_t p, std::int64_t k) const noexcept {
        return sigma_table_[idx(p, k)];
    }
    double link_sigma(std::int64_t p, std::int64_t k) const noexcept {
        return link_sigma_table_[idx(p, k)];
    }
    // ln of the free link between unit vectors a and b; 0 for B = 0.
    double log_link(const double* a, const double* b, std::int64_t p,
                    std::int64_t k) const noexcept {
        const std::int64_t t = table_of_[static_cast<std::size_t>(p)];
        if (t < 0) return 0.0;
        const double* row = tables_.data() + (static_cast<std::size_t>(t) * n_levels_ +
                                              static_cast<std::size_t>(k)) * n_bins_;
        return interpolate(row, n_bins_, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
    }
    // Uniform random axis, truncated half-normal angle; transform is a 3x3 row-major matrix.
    void sample_rigid(double sigma, Rng& rng, double* transform) const noexcept {
        double g0, g1, g2, norm;
        while (true) {  // a uniform axis: an isotropic Gaussian vector, normalised
            g0 = rng.normal();
            g1 = rng.normal();
            g2 = rng.normal();
            norm = std::sqrt(g0 * g0 + g1 * g1 + g2 * g2);
            if (norm > 1e-150) break;
        }
        const Vec3 axis{g0 / norm, g1 / norm, g2 / norm};
        rotation_matrix(axis.data(), sample_truncated_angle(sigma, rng), transform);
    }
    void apply_rigid(const double* transform, const double* x, double* out) const noexcept {
        const double x0 = x[0], x1 = x[1], x2 = x[2];
        for (int i = 0; i < 3; ++i)
            out[i] = transform[3 * i] * x0 + transform[3 * i + 1] * x1 + transform[3 * i + 2] * x2;
    }
    void project(double* x) const noexcept {
        const double norm = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        for (int i = 0; i < 3; ++i) x[i] /= norm;
    }

private:
    // sin(theta) is floored here so the log density stays finite opposite its centre.
    static constexpr double kMinSin = 1e-300;

    std::size_t idx(std::int64_t p, std::int64_t k) const noexcept {
        return static_cast<std::size_t>(p) * n_levels_ + static_cast<std::size_t>(k);
    }

    static void rotate_near(const double* centre, double sigma, Rng& rng, double* out) noexcept {
        const double theta = sample_truncated_rayleigh(sigma, rng);
        const Vec3 axis = random_perpendicular_axis(centre, rng);
        rotate_about_axis(centre, axis.data(), theta, out);
    }

    static double log_rotation_density(const double* x, const double* centre,
                                       double sigma) noexcept {
        if (sigma == 0.0) return 0.0;
        const double theta = angle_between(x, centre);
        double jacobian;
        if (theta < 1e-4)
            jacobian = theta * theta / 6.0;  // ln(theta / sin theta), to rounding
        else
            jacobian = std::log(theta) - std::log(std::max(std::sin(theta), kMinSin));
        return -theta * theta / (2.0 * sigma * sigma) + jacobian;
    }

    std::vector<double> sigma_table_, link_sigma_table_;
    std::vector<std::int64_t> table_of_;
    std::vector<double> tables_;
    std::size_t n_levels_, n_bins_;
};

}  // namespace pigs
