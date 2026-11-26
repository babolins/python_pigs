// Translational degree of freedom in D dimensions; port of pigs/dof/translation.py (the
// DOFKernels of Translation.build_kernels). Header-only, Python-free, no allocation in the
// per-bead methods. Every method works one coordinate at a time through min_image and reads a
// component before writing it, so `out` may alias any input.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "rng.h"

namespace pigs {

// Periodic images are added to the bridge density while their weight relative to the minimum
// image exceeds exp(-40) (port of _IMAGE_EXPONENT).
inline constexpr double kImageExponent = 40.0;

// Tables are row-major (n_particles, n_levels): sigma = sqrt(lam 2^k tau),
// link_sigma = sqrt(2 lam 2^k tau), link_coef = 1 / (4 lam 2^k tau) (0 for lam = 0).
template <int D, class Boundary>
class TranslationDOF {
public:
    // `box` / `periodic` describe the same boundary as `boundary` (the image sums of the
    // densities need the lengths); non-periodic entries of `box` are ignored.
    TranslationDOF(Boundary boundary, const double* box, const bool* periodic, std::size_t n_levels,
                   std::vector<double> sigma, std::vector<double> link_sigma,
                   std::vector<double> link_coef)
        : boundary_(std::move(boundary)),
          levels_(n_levels),
          sigma_(std::move(sigma)),
          link_sigma_(std::move(link_sigma)),
          link_coef_(std::move(link_coef)) {
        for (int i = 0; i < D; ++i) {
            periodic_[i] = periodic[i];
            box_[i] = box[i];
        }
    }

    static constexpr int ndim = D;
    static constexpr int transform_size = D;

    const Boundary& boundary() const noexcept { return boundary_; }
    std::size_t n_levels() const noexcept { return levels_; }
    std::size_t n_particles() const noexcept { return levels_ ? sigma_.size() / levels_ : 0; }

    // port of pigs/dof/translation.py: sample_near
    void sample_near(const double* old, double sigma, Rng& rng, double* out) const noexcept {
        for (int i = 0; i < D; ++i) out[i] = old[i] + sigma * rng.normal();
        boundary_.wrap(out);
    }

    // port of pigs/dof/translation.py: log_near_density
    double log_near_density(const double* x, const double* centre, double sigma) const noexcept {
        if (sigma == 0.0) return 0.0;
        const double inv = 0.5 / (sigma * sigma);
        double total = 0.0;
        for (int i = 0; i < D; ++i)
            total += log_gaussian_component(boundary_.min_image(x[i] - centre[i], i), i, inv);
        return total;
    }

    // port of pigs/dof/translation.py: sample_bridge
    void sample_bridge(const double* a, const double* b, double sigma, Rng& rng,
                       double* out) const noexcept {
        for (int i = 0; i < D; ++i) {
            const double mid = a[i] - 0.5 * boundary_.min_image(a[i] - b[i], i);
            out[i] = mid + sigma * rng.normal();
        }
        boundary_.wrap(out);
    }

    // port of pigs/dof/translation.py: log_bridge_density
    double log_bridge_density(const double* x, const double* a, const double* b,
                              double sigma) const noexcept {
        if (sigma == 0.0) return 0.0;
        const double inv = 0.5 / (sigma * sigma);
        double total = 0.0;
        for (int i = 0; i < D; ++i) {
            const double mid = a[i] - 0.5 * boundary_.min_image(a[i] - b[i], i);
            total += log_gaussian_component(boundary_.min_image(x[i] - mid, i), i, inv);
        }
        return total;
    }

    // port of pigs/dof/translation.py: bridge_sigma, link_sigma
    double bridge_sigma(std::size_t p, std::size_t k) const noexcept { return sigma_[p * levels_ + k]; }
    double link_sigma(std::size_t p, std::size_t k) const noexcept {
        return link_sigma_[p * levels_ + k];
    }

    // port of pigs/dof/translation.py: log_link
    double log_link(const double* a, const double* b, std::size_t p, std::size_t k) const noexcept {
        const double coef = link_coef_[p * levels_ + k];
        if (coef == 0.0) return 0.0;
        double s = 0.0;
        for (int i = 0; i < D; ++i) {
            const double dr = boundary_.min_image(a[i] - b[i], i);
            s += dr * dr;
        }
        return -coef * s;
    }

    // port of pigs/dof/translation.py: sample_rigid (transform has D entries)
    void sample_rigid(double sigma, Rng& rng, double* transform) const noexcept {
        for (int i = 0; i < D; ++i) transform[i] = sigma * rng.normal();
    }

    // port of pigs/dof/translation.py: apply_rigid
    void apply_rigid(const double* transform, const double* x, double* out) const noexcept {
        for (int i = 0; i < D; ++i) out[i] = x[i] + transform[i];
        boundary_.wrap(out);
    }

    // port of pigs/dof/translation.py: project
    void project(double* x) const noexcept { boundary_.wrap(x); }

private:
    // port of pigs/dof/translation.py: log_gaussian_component. Log density, up to a
    // constant, of a wrapped Gaussian at minimum-image offset q in dimension i;
    // inv = 1 / (2 sigma^2).
    double log_gaussian_component(double q, int i, double inv) const noexcept {
        double value = -q * q * inv;
        if constexpr (Boundary::any_periodic) {
            if (periodic_[i]) {
                const double length = box_[i];
                const double aq = std::fabs(q);
                double images = 1.0;
                double shift = length;
                while (true) {
                    const double near = shift * (shift - 2.0 * aq) * inv;
                    if (near > kImageExponent) break;
                    images += std::exp(-near) + std::exp(-shift * (shift + 2.0 * aq) * inv);
                    shift += length;
                }
                value += std::log(images);
            }
        }
        return value;
    }

    Boundary boundary_;
    std::array<double, D> box_{};
    std::array<bool, D> periodic_{};
    std::size_t levels_;
    std::vector<double> sigma_, link_sigma_, link_coef_;
};

}  // namespace pigs
