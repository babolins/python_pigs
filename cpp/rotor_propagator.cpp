// Port of pigs/dof/rotor_propagator.py: _series, _integral, required_lmax, table build.
#include "rotor_propagator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace pigs {

namespace {

// The series is trusted where its estimated rounding error is below this fraction of its value.
constexpr double kSeriesRtol = 1e-10;
// Image terms and quadrature nodes with exponent below -this are skipped.
constexpr double kNegligibleExponent = 60.0;
constexpr double kPi = std::numbers::pi;

double clamp1(double c) noexcept { return c < -1.0 ? -1.0 : (c > 1.0 ? 1.0 : c); }

void check_B_tau(double B_tau) {
    if (!(std::isfinite(B_tau) && B_tau > 0))
        throw std::invalid_argument("B_tau must be finite and > 0, got " + std::to_string(B_tau));
}

}  // namespace

int required_lmax(double B_tau, double cutoff) {
    check_B_tau(B_tau);
    if (!(std::isfinite(cutoff) && cutoff > 0))
        throw std::invalid_argument("cutoff must be finite and > 0, got " + std::to_string(cutoff));
    long long l = std::max(
        1LL, static_cast<long long>(std::ceil((std::sqrt(1.0 + 4.0 * cutoff / B_tau) - 1.0) / 2.0)));
    // The closed form can be off by one through rounding; settle it exactly.
    while (B_tau * static_cast<double>(l) * static_cast<double>(l + 1) < cutoff) ++l;
    while (l > 1 && B_tau * static_cast<double>(l - 1) * static_cast<double>(l) >= cutoff) --l;
    return static_cast<int>(l);
}

void log_density_series(const double* c, std::size_t n, double B_tau, int lmax, double* out) {
    check_B_tau(B_tau);
    if (lmax < 0) throw std::invalid_argument("lmax must be >= 0, got " + std::to_string(lmax));
    std::vector<double> weights(static_cast<std::size_t>(lmax) + 1);
    double peak = 0.0;
    for (int l = 0; l <= lmax; ++l) {
        weights[l] = (2 * l + 1) * std::exp(-B_tau * l * (l + 1));
        peak += weights[l];
    }
    const double floor =
        (lmax + 1) * std::numeric_limits<double>::epsilon() * peak / kSeriesRtol;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = clamp1(c[i]);
        double p_prev = 1.0;
        double p = x;
        double total = weights[0];
        for (int l = 1; l <= lmax; ++l) {
            total += weights[l] * p;
            const double p_next = ((2 * l + 1) * x * p - l * p_prev) / (l + 1);
            p_prev = p;
            p = p_next;
        }
        out[i] = total > floor ? std::log(total / (4.0 * kPi))
                               : std::numeric_limits<double>::quiet_NaN();
    }
}

void log_density_integral(const double* c, std::size_t n_points, double B_tau, double* out) {
    check_B_tau(B_tau);
    const double s = B_tau;
    const double two_pi = 2.0 * kPi;
    const int n = static_cast<int>(std::ceil(6.0 / std::sqrt(s))) + 24;
    const int lo = -static_cast<int>(std::sqrt(kNegligibleExponent * s) / kPi);
    int hi = 1;
    while (kPi * kPi * (hi + 1) * hi / s < kNegligibleExponent) ++hi;
    const double log_prefactor =
        std::log(std::sqrt(two_pi) / (8.0 * kPi * kPi)) + 0.25 * s - 1.5 * std::log(s);
    for (std::size_t i = 0; i < n_points; ++i) {
        const double ci = clamp1(c[i]);
        const double gamma =
            std::atan2(std::sqrt(std::max((1.0 - ci) * (1.0 + ci), 0.0)), ci);
        const double g2 = gamma * gamma;
        double total = 0.0;
        for (int j = 0; j < n; ++j) {
            const double t = (j + 0.5) * kPi / n;
            const double cs = std::cos(0.5 * t);
            const double sn = std::sin(0.5 * t);
            const double one_plus_x = (1.0 + ci) * (cs * cs);
            const double one_minus_x = (1.0 - ci) + (1.0 + ci) * (sn * sn);
            const double phi =
                std::atan2(std::sqrt(one_plus_x * one_minus_x), 1.0 - one_minus_x);
            double f = 0.0;
            for (int m = lo; m <= hi; ++m) {
                const double arg = phi - two_pi * m;
                const double e = -(arg * arg - g2) / (4.0 * s);
                if (e > -kNegligibleExponent) {
                    const double term = arg * std::exp(e);
                    f += (m % 2 == 0) ? term : -term;
                }
            }
            total += f / std::sqrt(one_minus_x);
        }
        out[i] = log_prefactor - g2 / (4.0 * s) + std::log(total * kPi / n);
    }
}

void log_density(const double* c, std::size_t n, double B_tau, double* out, double cutoff) {
    log_density_series(c, n, B_tau, required_lmax(B_tau, cutoff), out);
    // Re-evaluate the unreliable (NaN) points with the integral, one at a time.
    for (std::size_t i = 0; i < n; ++i)
        if (std::isnan(out[i])) log_density_integral(c + i, 1, B_tau, out + i);
}

std::vector<double> rotor_propagator_table(const double* B_taus, std::size_t n_taus,
                                           std::size_t n_bins) {
    if (n_taus == 0) throw std::invalid_argument("B_tau must be a non-empty 1-D array");
    for (std::size_t k = 0; k < n_taus; ++k) check_B_tau(B_taus[k]);
    if (n_bins < 2) throw std::invalid_argument("n_bins must be >= 2, got " + std::to_string(n_bins));
    // np.linspace(-1, 1, n_bins): start + i * step, last point exactly the end.
    std::vector<double> c(n_bins);
    const double step = 2.0 / static_cast<double>(n_bins - 1);
    for (std::size_t i = 0; i < n_bins; ++i) c[i] = -1.0 + static_cast<double>(i) * step;
    c[n_bins - 1] = 1.0;
    std::vector<double> table(n_taus * n_bins);
    for (std::size_t k = 0; k < n_taus; ++k)
        log_density(c.data(), n_bins, B_taus[k], table.data() + k * n_bins);
    return table;
}

}  // namespace pigs
