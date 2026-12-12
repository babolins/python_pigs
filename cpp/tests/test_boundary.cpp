// C++ unit tests for src/pigs/include/pigs/boundary.h.
#include <array>
#include <cmath>
#include <limits>

#include "pigs/boundary.h"
#include "test_harness.h"

using pigs_test::TestRng;

namespace {

bool is_multiple_of(double diff, double length, double rtol = 1e-12) {
    const double n = diff / length;
    return std::abs(n - std::rint(n)) <= rtol * std::max(1.0, std::abs(n));
}

}  // namespace

PIGS_TEST(open_boundary_1d_2d_3d_and_aliasing) {
    TestRng tr(11);
    auto run = [&]<int D>() {
        pigs::OpenBoundary<D> b;
        for (int k = 0; k < 50; ++k) {
            std::array<double, D> xi{}, xj{}, out{}, w{};
            for (int a = 0; a < D; ++a) {
                xi[a] = 1e3 * tr.normal();
                xj[a] = 1e3 * tr.normal();
                w[a] = xi[a];
            }
            b.displacement(xi.data(), xj.data(), out.data());
            b.wrap(w.data());
            for (int a = 0; a < D; ++a) {
                CHECK(out[a] == xi[a] - xj[a]);
                CHECK(b.min_image(xi[a] - xj[a], a) == xi[a] - xj[a]);
                CHECK(w[a] == xi[a]);
            }
            // Aliasing out == xi
            std::array<double, D> alias = xi;
            b.displacement(alias.data(), xj.data(), alias.data());
            for (int a = 0; a < D; ++a) CHECK(alias[a] == out[a]);
        }
    };
    run.template operator()<1>();
    run.template operator()<2>();
    run.template operator()<3>();
}

PIGS_TEST(periodic_minimum_image_and_antisymmetry) {
    TestRng tr(22);
    const std::array<double, 3> L{3.0, 10.0, 0.7};
    const std::array<bool, 3> per{true, true, true};
    pigs::PeriodicBoundary<3> box(L.data(), per.data());

    for (int k = 0; k < 1000; ++k) {
        std::array<double, 3> xi{}, xj{}, dij{}, dji{};
        for (int a = 0; a < 3; ++a) {
            xi[a] = tr.uniform(-5.0, 5.0) * L[a];
            xj[a] = tr.uniform(-5.0, 5.0) * L[a];
        }
        box.displacement(xi.data(), xj.data(), dij.data());
        box.displacement(xj.data(), xi.data(), dji.data());
        for (int a = 0; a < 3; ++a) {
            CHECK(std::abs(dij[a]) <= 0.5 * L[a]);
            CHECK(is_multiple_of(dij[a] - (xi[a] - xj[a]), L[a]));
            CHECK(dij[a] == -dji[a]);  // exact antisymmetry (-ffp-contract=off)
        }
        // Aliasing out == xj
        std::array<double, 3> alias = xj;
        box.displacement(xi.data(), alias.data(), alias.data());
        for (int a = 0; a < 3; ++a) CHECK(alias[a] == dij[a]);
    }

    // Exact +-L/2 tie-breaking is odd-symmetric
    const double L1 = 4.0;
    const bool p1 = true;
    pigs::PeriodicBoundary<1> half(&L1, &p1);
    for (auto [xi, xj] : std::array<std::pair<double, double>, 4>{
             {{2.0, 0.0}, {0.0, 2.0}, {3.0, 1.0}, {0.5, 2.5}}}) {
        double a = 0.0, b = 0.0;
        half.displacement(&xi, &xj, &a);
        half.displacement(&xj, &xi, &b);
        CHECK(std::abs(a) == 2.0 && b == -a);
    }
}

PIGS_TEST(periodic_wrap_and_edge_cases) {
    TestRng tr(33);
    const std::array<double, 3> L{3.0, 10.0, 0.7};
    const std::array<bool, 3> per{true, true, true};
    pigs::PeriodicBoundary<3> box(L.data(), per.data());

    for (int k = 0; k < 1000; ++k) {
        std::array<double, 3> x{}, w{};
        for (int a = 0; a < 3; ++a) {
            x[a] = tr.uniform(-5.0, 5.0) * L[a];
            w[a] = x[a];
        }
        box.wrap(w.data());
        for (int a = 0; a < 3; ++a) {
            CHECK(w[a] >= 0.0 && w[a] < L[a]);
            CHECK(is_multiple_of(w[a] - x[a], L[a]));
        }
    }

    // Exactly L wraps to 0
    std::array<double, 3> at_edge = L;
    box.wrap(at_edge.data());
    for (int a = 0; a < 3; ++a) CHECK(at_edge[a] == 0.0);

    // Just below 0 and just below L stay in [0, L)
    std::array<std::array<double, 3>, 2> tiny = {
        {{-1e-300, -1e-17, -5e-324},
         {std::nextafter(L[0], 0.0), std::nextafter(L[1], 0.0), std::nextafter(L[2], 0.0)}}};
    for (auto v : tiny) {
        box.wrap(v.data());
        for (int a = 0; a < 3; ++a) CHECK(v[a] >= 0.0 && v[a] < L[a]);
    }

    // Dyadic exact periodicity wrap(y + n*L) == y
    const std::array<double, 3> L4{4.0, 4.0, 4.0};
    pigs::PeriodicBoundary<3> dyadic(L4.data(), per.data());
    const std::array<double, 3> y{0.375, 1.5, 3.875};
    for (int n = -3; n <= 3; ++n) {
        std::array<double, 3> s{y[0] + 4.0 * n, y[1] + 4.0 * n, y[2] + 4.0 * n};
        dyadic.wrap(s.data());
        for (int a = 0; a < 3; ++a) CHECK(s[a] == y[a]);
    }

    // Large coordinates ~ 1e8 L
    for (int k = 0; k < 100; ++k) {
        std::array<double, 3> x{}, w{};
        for (int a = 0; a < 3; ++a) {
            const double sign = tr.uniform() < 0.5 ? -1.0 : 1.0;
            x[a] = sign * (1e8 + tr.uniform()) * L[a];
            w[a] = x[a];
        }
        box.wrap(w.data());
        for (int a = 0; a < 3; ++a) {
            CHECK(w[a] >= 0.0 && w[a] < L[a]);
            CHECK(is_multiple_of(x[a] - w[a], L[a], 1e-6));
        }
    }
}

PIGS_TEST(slab_mixed_periodic_and_open) {
    TestRng tr(44);
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 3> L{5.0, 5.0, inf};
    const std::array<bool, 3> per{true, true, false};
    pigs::PeriodicBoundary<3> slab(L.data(), per.data());

    for (int k = 0; k < 200; ++k) {
        std::array<double, 3> xi{}, xj{}, w{}, d{};
        for (int a = 0; a < 3; ++a) {
            xi[a] = tr.uniform(-50.0, 50.0);
            xj[a] = tr.uniform(-50.0, 50.0);
            w[a] = xi[a];
        }
        slab.wrap(w.data());
        slab.displacement(xi.data(), xj.data(), d.data());
        CHECK(w[0] >= 0.0 && w[0] < 5.0 && w[1] >= 0.0 && w[1] < 5.0);
        CHECK(w[2] == xi[2]);
        CHECK(std::abs(d[0]) <= 2.5 && std::abs(d[1]) <= 2.5);
        CHECK(d[2] == xi[2] - xj[2]);
    }
}

PIGS_TEST_MAIN()
