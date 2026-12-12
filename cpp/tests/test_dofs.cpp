// C++ unit tests for cpp/translation.h and cpp/linear_rotor.h.
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "linear_rotor.h"
#include "pigs/boundary.h"
#include "rotor_propagator.h"
#include "test_harness.h"
#include "translation.h"

using pigs::Vec3;
using pigs_test::TestRng;

namespace {

double wrapped_gaussian_log(double q, double sigma, double length, int n_images = 40) {
    double s = 0.0;
    const double inv = 0.5 / (sigma * sigma);
    for (int n = -n_images; n <= n_images; ++n) {
        const double d = q + n * length;
        s += std::exp(-d * d * inv);
    }
    return std::log(s);
}

Vec3 random_unit(TestRng& tr) {
    Vec3 v{tr.normal(), tr.normal(), tr.normal()};
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / n, v[1] / n, v[2] / n};
}

}  // namespace

PIGS_TEST(translation_dof_links_wrapped_density_and_frozen) {
    TestRng tr(111);
    pigs::Rng rng = tr.rng();
    const double inf = std::numeric_limits<double>::infinity();
    const double box[2] = {1.0, inf};
    const bool per[2] = {true, false};
    pigs::PeriodicBoundary<2> boundary(box, per);

    // 2 particles: lam = 0.5 and lam = 0.0 (frozen), 3 levels (tau = 0.25, 0.5, 1.0)
    const double lam[2] = {0.5, 0.0};
    const double taus[3] = {0.25, 0.5, 1.0};
    std::vector<double> sig(6), lsig(6), coef(6);
    for (int p = 0; p < 2; ++p) {
        for (int k = 0; k < 3; ++k) {
            sig[3 * p + k] = std::sqrt(lam[p] * taus[k]);
            lsig[3 * p + k] = std::sqrt(2.0 * lam[p] * taus[k]);
            coef[3 * p + k] = lam[p] > 0.0 ? 0.25 / (lam[p] * taus[k]) : 0.0;
        }
    }
    pigs::TranslationDOF<2, pigs::PeriodicBoundary<2>> dof(boundary, box, per, 3, sig, lsig, coef);

    // log_link matches -|dr_min|^2 / (4 lam tau); frozen particle gives exact 0
    const double a[2] = {0.95, 0.3};
    const double b[2] = {0.15, -0.1};
    double dr[2];
    boundary.displacement(a, b, dr);
    const double dr2 = dr[0] * dr[0] + dr[1] * dr[1];
    for (int k = 0; k < 3; ++k) {
        CHECK_CLOSE(dof.log_link(a, b, 0, k), -dr2 / (4.0 * 0.5 * taus[k]), 1e-14, 1e-14);
        CHECK(dof.log_link(a, b, 1, k) == 0.0);
        CHECK(dof.bridge_sigma(1, k) == 0.0);
    }

    // Wrapped-Gaussian bridge density matches direct image sum (periodic x, open y)
    const double mid[2] = {0.05, 0.1};
    for (double sigma : {0.1, 1.5}) {
        const double ref0 = wrapped_gaussian_log(0.0, sigma, 1.0);
        const double f0 = dof.log_bridge_density(mid, a, b, sigma);
        for (int i = 0; i < 100; ++i) {
            const double x[2] = {tr.uniform(), 0.1 + tr.normal()};
            double q[2];
            boundary.displacement(x, mid, q);
            const double want =
                (wrapped_gaussian_log(q[0], sigma, 1.0) - ref0) - q[1] * q[1] / (2.0 * sigma * sigma);
            const double got = dof.log_bridge_density(x, a, b, sigma) - f0;
            CHECK_CLOSE(got, want, 1e-10, 1e-10);
        }
    }

    // Frozen sigma == 0 returns exact 0 density and preserves input under in-place sample_near
    CHECK(dof.log_near_density(a, b, 0.0) == 0.0);
    CHECK(dof.log_bridge_density(a, a, b, 0.0) == 0.0);
    double pos[2] = {0.3, -2.5};
    dof.sample_near(pos, 0.0, rng, pos);
    CHECK(pos[0] == 0.3 && pos[1] == -2.5);

    // Nonzero sample_near, sample_bridge, apply_rigid wrap x[0] into [0, 1)
    for (int i = 0; i < 100; ++i) {
        double out[2];
        dof.sample_near(a, 0.4, rng, out);
        CHECK(out[0] >= 0.0 && out[0] < 1.0);
        dof.sample_bridge(a, b, 0.4, rng, out);
        CHECK(out[0] >= 0.0 && out[0] < 1.0);
        const double shift[2] = {0.73, -0.5};
        dof.apply_rigid(shift, a, out);
        CHECK(out[0] >= 0.0 && out[0] < 1.0);
    }
}

PIGS_TEST(linear_rotor_dof_links_densities_poles_rigid_and_frozen) {
    TestRng tr(222);
    pigs::Rng rng = tr.rng();
    const double taus[2] = {0.125, 0.25};
    const std::size_t n_bins = 200;
    const auto table = pigs::rotor_propagator_table(taus, 2, n_bins);

    // 2 particles: B = 1.0 (table 0) and B = 0.0 (frozen, table -1)
    std::vector<double> sig = {std::sqrt(taus[0]), std::sqrt(taus[1]), 0.0, 0.0};
    std::vector<double> lsig = {std::sqrt(2.0 * taus[0]), std::sqrt(2.0 * taus[1]), 0.0, 0.0};
    std::vector<std::int64_t> table_of = {0, -1};
    pigs::LinearRotorDOF dof(sig, lsig, table_of, table, 2, n_bins);

    for (int i = 0; i < 50; ++i) {
        const Vec3 a = random_unit(tr), b = random_unit(tr);
        const double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for (int k = 0; k < 2; ++k) {
            const double want = pigs::interpolate(table.data() + k * n_bins, n_bins, dot);
            CHECK_CLOSE(dof.log_link(a.data(), b.data(), 0, k), want, 0.0, 1e-14);
            CHECK(dof.log_link(a.data(), b.data(), 1, k) == 0.0);
        }
    }

    // Near and bridge density match -theta^2 / (2 sigma^2) + ln(theta / sin theta), finite at poles
    const Vec3 a = random_unit(tr), b = random_unit(tr), c = random_unit(tr);
    const Vec3 mid = pigs::normalized_midpoint(a.data(), b.data());
    for (double sigma : {0.1, 1.0, 5.0}) {
        for (int i = 0; i < 40; ++i) {
            const Vec3 x = random_unit(tr);
            const double t1 = pigs::angle_between(x.data(), c.data());
            const double w1 = -(t1 * t1) / (2.0 * sigma * sigma) + std::log(t1 / std::sin(t1));
            CHECK_CLOSE(dof.log_near_density(x.data(), c.data(), sigma), w1, 1e-12, 1e-12);
            const double t2 = pigs::angle_between(x.data(), mid.data());
            const double w2 = -(t2 * t2) / (2.0 * sigma * sigma) + std::log(t2 / std::sin(t2));
            CHECK_CLOSE(dof.log_bridge_density(x.data(), a.data(), b.data(), sigma), w2, 1e-12,
                        1e-12);
        }
    }
    const Vec3 neg_a{-a[0], -a[1], -a[2]};
    const double at_0 = dof.log_bridge_density(a.data(), a.data(), a.data(), 0.2);
    const double at_pi = dof.log_bridge_density(neg_a.data(), a.data(), a.data(), 0.2);
    CHECK(std::isfinite(at_0) && std::abs(at_0) < 1e-12);
    CHECK(std::isfinite(at_pi));
    CHECK(dof.log_near_density(a.data(), c.data(), 0.0) == 0.0);

    // Rigid transform is a proper rotation preserving norms and dot products
    for (int i = 0; i < 20; ++i) {
        double R[9];
        dof.sample_rigid(0.8, rng, R);
        Vec3 ya{}, yb{};
        dof.apply_rigid(R, a.data(), ya.data());
        dof.apply_rigid(R, b.data(), yb.data());
        const double na = std::sqrt(ya[0] * ya[0] + ya[1] * ya[1] + ya[2] * ya[2]);
        CHECK_CLOSE(na, 1.0, 0.0, 1e-14);
        const double dot_before = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const double dot_after = ya[0] * yb[0] + ya[1] * yb[1] + ya[2] * yb[2];
        CHECK_CLOSE(dot_after, dot_before, 0.0, 1e-14);
    }

    // project normalizes
    double v[3] = {3.0, 4.0, 0.0};
    dof.project(v);
    CHECK_CLOSE(v[0], 0.6, 0.0, 1e-15);
    CHECK_CLOSE(v[1], 0.8, 0.0, 1e-15);
    CHECK(v[2] == 0.0);
}

PIGS_TEST_MAIN()
