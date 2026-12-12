// C++ unit tests for cpp/geometry.h.
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "geometry.h"
#include "test_harness.h"

using pigs::Vec3;
using pigs_test::TestRng;

namespace {

constexpr double kPi = std::numbers::pi;

double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm3(const double* a) { return std::sqrt(dot3(a, a)); }

Vec3 random_unit(TestRng& tr) {
    Vec3 v{tr.normal(), tr.normal(), tr.normal()};
    const double n = norm3(v.data());
    return {v[0] / n, v[1] / n, v[2] / n};
}

double det3(const Vec3& a, const Vec3& b, const Vec3& c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
           a[2] * (b[0] * c[1] - b[1] * c[0]);
}

double det_mat3(const double* r) {
    return r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
           r[2] * (r[3] * r[7] - r[4] * r[6]);
}

Vec3 mat_vec(const double* r, const double* v) {
    return {r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
            r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
}

constexpr std::array<Vec3, 3> kAxes = {{{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {1.0, 0.0, 0.0}}};

}  // namespace

PIGS_TEST(safe_acos_clamps) {
    CHECK(pigs::safe_acos(1.0 + 1e-15) == 0.0);
    CHECK(pigs::safe_acos(5.0) == 0.0);
    CHECK(pigs::safe_acos(-1.0 - 1e-15) == kPi);
    CHECK(pigs::safe_acos(-5.0) == kPi);
    for (int i = 0; i <= 10; ++i) {
        const double c = -1.0 + 0.2 * i;
        CHECK(pigs::safe_acos(c) == std::acos(c));
    }
}

PIGS_TEST(rotations_and_rodrigues_aliasing) {
    TestRng tr(101);
    const Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    double r[9];

    pigs::rotation_matrix(z.data(), kPi / 2.0, r);
    const Vec3 rx = mat_vec(r, x.data());
    for (int i = 0; i < 3; ++i) CHECK_CLOSE(rx[i], y[i], 0.0, 1e-15);

    pigs::rotation_matrix(x.data(), kPi / 2.0, r);
    const Vec3 ry = mat_vec(r, y.data());
    for (int i = 0; i < 3; ++i) CHECK_CLOSE(ry[i], z[i], 0.0, 1e-15);

    std::array<Vec3, 4> special = {kAxes[0], kAxes[1], kAxes[2],
                                   Vec3{1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0),
                                        1.0 / std::sqrt(3.0)}};
    for (const auto& axis : special) {
        pigs::rotation_matrix(axis.data(), 0.0, r);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) CHECK(r[3 * i + j] == (i == j ? 1.0 : 0.0));
        pigs::rotation_matrix(axis.data(), kPi, r);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                CHECK_CLOSE(r[3 * i + j], 2.0 * axis[i] * axis[j] - (i == j ? 1.0 : 0.0), 0.0,
                            1e-15);
    }

    for (int k = 0; k < 50; ++k) {
        const Vec3 axis = random_unit(tr);
        const Vec3 v{tr.normal(), tr.normal(), tr.normal()};
        const double angle = tr.uniform(-6.0, 6.0);
        pigs::rotation_matrix(axis.data(), angle, r);
        // R R^T = I, det R = +1, R axis = axis, skew part = sin(angle) axis
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double g = r[3 * i] * r[3 * j] + r[3 * i + 1] * r[3 * j + 1] +
                                 r[3 * i + 2] * r[3 * j + 2];
                CHECK_CLOSE(g, i == j ? 1.0 : 0.0, 0.0, 1e-14);
            }
        }
        CHECK_CLOSE(det_mat3(r), 1.0, 0.0, 1e-14);
        const Vec3 ra = mat_vec(r, axis.data());
        for (int i = 0; i < 3; ++i) CHECK_CLOSE(ra[i], axis[i], 0.0, 1e-15);
        const Vec3 w{0.5 * (r[7] - r[5]), 0.5 * (r[2] - r[6]), 0.5 * (r[3] - r[1])};
        for (int i = 0; i < 3; ++i) CHECK_CLOSE(w[i], std::sin(angle) * axis[i], 0.0, 1e-14);
        Vec3 rv{};
        pigs::rotate_about_axis(v.data(), axis.data(), angle, rv.data());
        const Vec3 mv = mat_vec(r, v.data());
        for (int i = 0; i < 3; ++i) CHECK_CLOSE(rv[i], mv[i], 0.0, 1e-14);
    }

    // In-place aliasing: out == v
    const Vec3 axis = random_unit(tr);
    Vec3 v{tr.normal(), tr.normal(), tr.normal()};
    Vec3 expected{};
    pigs::rotate_about_axis(v.data(), axis.data(), 0.7, expected.data());
    pigs::rotate_about_axis(v.data(), axis.data(), 0.7, v.data());
    for (int i = 0; i < 3; ++i) CHECK(v[i] == expected[i]);
}

PIGS_TEST(perpendicular_basis_right_handed_orthonormal) {
    TestRng tr(202);
    auto check_frame = [](const Vec3& u) {
        const auto [e1, e2] = pigs::perpendicular_basis(u.data());
        const std::array<Vec3, 3> f{u, e1, e2};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                CHECK_CLOSE(dot3(f[i].data(), f[j].data()), i == j ? 1.0 : 0.0, 0.0, 2e-15);
        CHECK_CLOSE(det3(u, e1, e2), 1.0, 0.0, 1e-14);
    };
    for (const auto& u : kAxes) check_frame(u);
    for (int k = 0; k < 100; ++k) check_frame(random_unit(tr));
}

PIGS_TEST(random_axis_and_truncated_samplers) {
    TestRng tr(303);
    pigs::Rng rng = tr.rng();
    for (const auto& u : kAxes) {
        for (int k = 0; k < 100; ++k) {
            const Vec3 ax = pigs::random_perpendicular_axis(u.data(), rng);
            CHECK_CLOSE(norm3(ax.data()), 1.0, 0.0, 1e-15);
            CHECK(std::abs(dot3(ax.data(), u.data())) < 1e-15);
        }
    }
    CHECK(pigs::sample_truncated_angle(0.0, rng) == 0.0);
    CHECK(pigs::sample_truncated_rayleigh(0.0, rng) == 0.0);
    // Rayleigh draws exactly one uniform
    const auto before = tr.draw_count();
    const double r_draw = pigs::sample_truncated_rayleigh(0.5, rng);
    CHECK(tr.draw_count() == before + 1);
    CHECK(0.0 <= r_draw && r_draw <= kPi);
    // Wide and infinite widths stay in [0, pi]
    const double inf = std::numeric_limits<double>::infinity();
    for (double sigma : {0.2, 5.0, inf}) {
        for (int k = 0; k < 200; ++k) {
            const double a = pigs::sample_truncated_angle(sigma, rng);
            const double b = pigs::sample_truncated_rayleigh(sigma, rng);
            CHECK(0.0 <= a && a <= kPi);
            CHECK(0.0 <= b && b <= kPi);
        }
    }
}

PIGS_TEST(normalized_midpoint_and_antipodal) {
    TestRng tr(404);
    pigs::Rng rng = tr.rng();
    for (int k = 0; k < 50; ++k) {
        const Vec3 a = random_unit(tr), b = random_unit(tr);
        const Vec3 m = pigs::normalized_midpoint(a.data(), b.data());
        Vec3 s{a[0] + b[0], a[1] + b[1], a[2] + b[2]};
        const double ns = norm3(s.data());
        for (int i = 0; i < 3; ++i) CHECK_CLOSE(m[i], s[i] / ns, 0.0, 1e-15);
    }
    for (const auto& a : kAxes) {
        const Vec3 same = pigs::normalized_midpoint(a.data(), a.data());
        for (int i = 0; i < 3; ++i) CHECK_CLOSE(same[i], a[i], 0.0, 1e-15);
        const Vec3 neg{-a[0], -a[1], -a[2]};
        const Vec3 m1 = pigs::normalized_midpoint(a.data(), neg.data());
        const Vec3 m2 = pigs::normalized_midpoint(a.data(), neg.data());
        CHECK_CLOSE(norm3(m1.data()), 1.0, 0.0, 1e-15);
        CHECK(std::abs(dot3(m1.data(), a.data())) < 1e-15);
        for (int i = 0; i < 3; ++i) CHECK(m1[i] == m2[i]);

        const Vec3 ax = pigs::random_perpendicular_axis(a.data(), rng);
        Vec3 rot{};
        pigs::rotate_about_axis(a.data(), ax.data(), 1e-12, rot.data());
        const Vec3 near_neg{-rot[0], -rot[1], -rot[2]};
        const Vec3 mn = pigs::normalized_midpoint(a.data(), near_neg.data());
        CHECK_CLOSE(norm3(mn.data()), 1.0, 0.0, 1e-15);
        CHECK(std::abs(dot3(mn.data(), a.data())) < 1e-3);
    }
}

PIGS_TEST(angle_between_accuracy_and_edges) {
    TestRng tr(505);
    pigs::Rng rng = tr.rng();
    for (int k = 0; k < 50; ++k) {
        const Vec3 a = random_unit(tr), b = random_unit(tr);
        CHECK_CLOSE(pigs::angle_between(a.data(), b.data()),
                    std::acos(std::clamp(dot3(a.data(), b.data()), -1.0, 1.0)), 0.0, 1e-12);
    }
    const Vec3 a = random_unit(tr);
    for (double angle : {1e-12, 1e-8, 1e-4, kPi - 1e-8, kPi - 1e-12}) {
        const Vec3 ax = pigs::random_perpendicular_axis(a.data(), rng);
        Vec3 rot{};
        pigs::rotate_about_axis(a.data(), ax.data(), angle, rot.data());
        CHECK_CLOSE(pigs::angle_between(a.data(), rot.data()), angle, 1e-6, 1e-15);
    }
    const Vec3 neg{-a[0], -a[1], -a[2]};
    CHECK(pigs::angle_between(a.data(), a.data()) == 0.0);
    CHECK(pigs::angle_between(a.data(), neg.data()) == kPi);
    const Vec3 b = random_unit(tr);
    const Vec3 sa{3.0 * a[0], 3.0 * a[1], 3.0 * a[2]};
    const Vec3 sb{(1.0 + 1e-9) * b[0], (1.0 + 1e-9) * b[1], (1.0 + 1e-9) * b[2]};
    CHECK_CLOSE(pigs::angle_between(sa.data(), sb.data()), pigs::angle_between(a.data(), b.data()),
                0.0, 1e-15);
}

PIGS_TEST_MAIN()
