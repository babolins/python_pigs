// C++ unit tests for cpp/rotor_propagator.h and cpp/rotor_propagator.cpp.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "rotor_propagator.h"
#include "test_harness.h"

namespace {

constexpr double kPi = std::numbers::pi;

// Legendre polynomial P_l(x) via Bonnet recurrence.
double legendre_p(int l, double x) {
    if (l == 0) return 1.0;
    if (l == 1) return x;
    double p0 = 1.0, p1 = x;
    for (int k = 1; k < l; ++k) {
        const double p2 = ((2 * k + 1) * x * p1 - k * p0) / (k + 1);
        p0 = p1;
        p1 = p2;
    }
    return p1;
}

// Composite Simpson's rule on [a, b] with even n subintervals.
template <class F>
double simpson(F&& f, double a, double b, int n) {
    const double h = (b - a) / n;
    double s = f(a) + f(b);
    for (int i = 1; i < n; ++i) s += ((i % 2 == 0) ? 2.0 : 4.0) * f(a + i * h);
    return s * (h / 3.0);
}

}  // namespace

PIGS_TEST(required_lmax_threshold_and_invalid_inputs) {
    for (double bt : {1e-6, 1e-4, 1e-2, 0.3, 1.0, 20.0}) {
        const int l = pigs::required_lmax(bt);
        CHECK(l >= 1);
        CHECK(bt * l * (l + 1) >= pigs::kDefaultExponentCutoff);
        CHECK(bt * (l - 1) * l < pigs::kDefaultExponentCutoff);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double bad : {0.0, -1.0, nan, inf}) {
        CHECK_THROWS(pigs::required_lmax(bad), std::invalid_argument);
        CHECK_THROWS(pigs::required_lmax(0.1, bad), std::invalid_argument);
        CHECK_THROWS(pigs::rotor_propagator_table(&bad, 1, 10), std::invalid_argument);
    }
    const double ok = 0.1;
    CHECK_THROWS(pigs::rotor_propagator_table(&ok, 0, 10), std::invalid_argument);
    CHECK_THROWS(pigs::rotor_propagator_table(&ok, 1, 1), std::invalid_argument);
}

PIGS_TEST(series_and_integral_agreement_and_clamping) {
    for (double bt : {1e-4, 1e-3, 1e-2, 0.1, 1.0}) {
        std::vector<double> c;
        c.reserve(502);
        for (int i = 0; i <= 400; ++i) c.push_back(-1.0 + 2.0 * i / 400.0);
        for (int i = 0; i <= 100; ++i) c.push_back(1.0 - 2.0 * bt * (0.25 * i));
        std::vector<double> ser(c.size()), integ(c.size()), comb(c.size());
        const int lmax = pigs::required_lmax(bt);
        pigs::log_density_series(c.data(), c.size(), bt, lmax, ser.data());
        pigs::log_density_integral(c.data(), c.size(), bt, integ.data());
        pigs::log_density(c.data(), c.size(), bt, comb.data());

        int valid = 0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            CHECK(std::isfinite(integ[i]));
            CHECK(std::isfinite(comb[i]));
            if (std::isfinite(ser[i])) {
                ++valid;
                CHECK_CLOSE(integ[i], ser[i], 0.0, 1e-10);
                CHECK(comb[i] == ser[i]);
            } else {
                CHECK(comb[i] == integ[i]);
            }
        }
        CHECK(valid >= 3);
        if (bt == 1e-3) CHECK(std::isnan(ser[0]) && std::isfinite(ser[400]));

        // Clamping |cos| > 1
        const double ends[4] = {-1.0 - 1e-9, -1.0, 1.0, 1.0 + 1e-9};
        double out[4];
        pigs::log_density(ends, 4, bt, out);
        CHECK(out[0] == out[1] && out[2] == out[3]);
    }
}

PIGS_TEST(normalisation_and_legendre_moments) {
    for (double bt : {1e-2, 0.2, 1.0, 10.0}) {
        auto rho = [bt](double gamma) {
            const double c = std::cos(gamma);
            double log_r = 0.0;
            pigs::log_density(&c, 1, bt, &log_r);
            return std::exp(log_r);
        };
        const double split = std::min(kPi, 10.0 * std::sqrt(bt));
        auto integrate = [&](auto&& fn) {
            double s = simpson(fn, 0.0, split, 400);
            if (split < kPi) s += simpson(fn, split, kPi, 400);
            return 2.0 * kPi * s;
        };
        const double norm = integrate([&](double g) { return rho(g) * std::sin(g); });
        CHECK_CLOSE(norm, 1.0, 0.0, 1e-8);
        for (int l : {1, 2, 3}) {
            const double m = integrate(
                [&](double g) { return legendre_p(l, std::cos(g)) * rho(g) * std::sin(g); });
            CHECK_CLOSE(m, std::exp(-bt * l * (l + 1)), 0.0, 1e-8);
        }
    }
}

PIGS_TEST(table_monotonicity_uniform_limit_and_interpolation) {
    for (double bt : {1e-5, 1e-3, 1e-2, 0.1, 1.0, 20.0}) {
        const auto tbl = pigs::rotor_propagator_table(&bt, 1, 500);
        for (std::size_t i = 0; i < tbl.size(); ++i) CHECK(std::isfinite(tbl[i]));
        for (std::size_t i = 1; i < tbl.size(); ++i)
            CHECK(tbl[i] - tbl[i - 1] >= -1e-14 * std::abs(tbl[i]));
        if (bt == 20.0) {
            const double unif = -std::log(4.0 * kPi);
            for (double v : tbl) CHECK_CLOSE(v, unif, 0.0, 1e-14);
        }
    }

    const double bts[2] = {0.01, 0.02};
    const std::size_t n = 200;
    const auto tbl = pigs::rotor_propagator_table(bts, 2, n);
    const double* row = tbl.data();
    const double step = 2.0 / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        const double c = (i + 1 == n) ? 1.0 : -1.0 + static_cast<double>(i) * step;
        CHECK_CLOSE(pigs::interpolate(row, n, c), row[i], 0.0, 1e-12);
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const double mid = -1.0 + (static_cast<double>(i) + 0.5) * step;
        CHECK_CLOSE(pigs::interpolate(row, n, mid), 0.5 * (row[i] + row[i + 1]), 0.0, 1e-12);
    }
    CHECK(pigs::interpolate(row, n, 1.0 + 1e-12) == row[n - 1]);
    CHECK(pigs::interpolate(row, n, 7.0) == row[n - 1]);
    CHECK(pigs::interpolate(row, n, -1.0 - 1e-12) == row[0]);
    CHECK(pigs::interpolate(row, n, -7.0) == row[0]);
    CHECK(std::isnan(pigs::interpolate(row, n, std::numeric_limits<double>::quiet_NaN())));

    const double bt2 = 0.5;
    const auto two = pigs::rotor_propagator_table(&bt2, 1, 2);
    CHECK_CLOSE(pigs::interpolate(two.data(), 2, 0.0), 0.5 * (two[0] + two[1]), 0.0, 1e-15);
}

PIGS_TEST_MAIN()
