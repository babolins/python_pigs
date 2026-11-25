// Free linear-rotor propagator ln rho(cos gamma; B tau), tabulated against cos(gamma).
// Port of pigs/dof/rotor_propagator.py (same names, same formulas, same NaN/clamp behaviour).
// Python-free; the table build is in rotor_propagator.cpp. Invalid arguments throw
// std::invalid_argument (nanobind translates it to ValueError).
#pragma once

#include <cstddef>
#include <vector>

namespace pigs {

// Series cutoff: terms with B tau l (l + 1) above this are dropped.
inline constexpr double kDefaultExponentCutoff = 40.0;

// Smallest l >= 1 with B_tau l (l + 1) >= cutoff. Throws unless both are finite and > 0.
int required_lmax(double B_tau, double cutoff = kDefaultExponentCutoff);

// ln rho from the Legendre series up to l = lmax (Bonnet recursion), for n values of cos(gamma)
// (clamped to [-1, 1]); NaN where the sum is below its rounding floor. lmax >= 0.
void log_density_series(const double* cos_gamma, std::size_t n, double B_tau, int lmax,
                        double* out);

// ln rho from the exact integral representation (Gauss-Chebyshev), valid for every B_tau > 0.
void log_density_integral(const double* cos_gamma, std::size_t n, double B_tau, double* out);

// The series where it is reliable, the integral elsewhere; finite for every input.
void log_density(const double* cos_gamma, std::size_t n, double B_tau, double* out,
                 double cutoff = kDefaultExponentCutoff);

// Row k (length n_bins) is log_density at n_bins evenly spaced cos(gamma) in [-1, 1]
// (ends included) for B_taus[k]; row-major, size B_taus.size() * n_bins.
// Throws unless all B_taus are finite and > 0 (non-empty) and n_bins >= 2.
std::vector<double> rotor_propagator_table(const double* B_taus, std::size_t n_taus,
                                           std::size_t n_bins);

// Linear interpolation in `row` (n >= 2 evenly spaced points over [-1, 1], ends included);
// cos_gamma is clamped to [-1, 1]; NaN gives NaN. Port of rotor_propagator.interpolate.
inline double interpolate(const double* row, std::size_t n, double cos_gamma) noexcept {
    if (cos_gamma >= 1.0) return row[n - 1];
    if (cos_gamma != cos_gamma) return cos_gamma;
    if (cos_gamma <= -1.0) return row[0];
    const double t = (cos_gamma + 1.0) * static_cast<double>(n - 1) * 0.5;
    std::size_t i = static_cast<std::size_t>(t);
    if (i > n - 2) i = n - 2;
    return row[i] + (t - static_cast<double>(i)) * (row[i + 1] - row[i]);
}

}  // namespace pigs
