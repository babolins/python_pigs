// C++ unit tests for cpp/action.h (PrimitiveAction, ExtrapolatedAction, log_shape,
// block_log_weight, block_coarse_dominated).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "action.h"
#include "test_harness.h"

using pigs_test::TestRng;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kBeta = 2.0;

double prim_log_weight(const std::vector<double>& v, double tau) {
    double s = 0.5 * (v.front() + v.back());
    for (std::size_t i = 1; i + 1 < v.size(); ++i) s += v[i];
    return -tau * s;
}

double ext_log_weight_direct(const std::vector<double>& v, double tau) {
    double total = 0.0;
    for (std::size_t i = 0; i + 4 < v.size(); i += 4) {
        const double a = 0.5 * (v[i] + v[i + 4]) + v[i + 1] + v[i + 2] + v[i + 3];
        const double b = v[i] + 2.0 * v[i + 2] + v[i + 4];
        const double c = 2.0 * (v[i] + v[i + 4]);
        const double w = (64.0 / 45.0) * std::exp(-tau * a) - (4.0 / 9.0) * std::exp(-tau * b) +
                         (1.0 / 45.0) * std::exp(-tau * c);
        total += std::log(w);
    }
    return total;
}

double abs_sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += std::abs(x);
    return s;
}

}  // namespace

PIGS_TEST(primitive_full_and_coarse_with_nan_poisoning) {
    TestRng tr(101);
    for (std::int64_t m : {std::int64_t{3}, std::int64_t{9}, std::int64_t{17}}) {
        const double tau = kBeta / static_cast<double>(m - 1);
        pigs::PrimitiveAction act(tau, m);
        std::vector<std::pair<std::int64_t, std::int64_t>> ranges = {
            {0, m / 2}, {m / 2, m - 1}, {0, m - 1}, {0, 0}, {m - 1, m - 1}, {m / 2, m / 2}};
        for (auto [s0, s1] : ranges) {
            std::vector<double> v_old(m), v_new(m), po(m, kNaN), pn(m, kNaN), prop;
            for (std::int64_t i = 0; i < m; ++i) {
                v_old[i] = tr.normal();
                v_new[i] = tr.normal();
            }
            prop = v_old;
            for (std::int64_t i = s0; i <= s1; ++i) {
                po[i] = v_old[i];
                pn[i] = v_new[i];
                prop[i] = v_new[i];
            }
            const auto res = act.log_ratio_full(po.data(), pn.data(), s0, s1);
            CHECK(res.ok);
            const double want = prim_log_weight(prop, tau) - prim_log_weight(v_old, tau);
            const double tol = 32.0 * kEps * (tau * (abs_sum(v_old) + abs_sum(v_new)) + 1.0);
            CHECK_CLOSE(res.value, want, 0.0, tol);
            CHECK(!act.coarse_dominated(v_old.data(), v_new.data(), s0, s1));
        }
    }

    // Coarse levels k = 0..3 with NaN outside coarse grid points
    const std::int64_t m = 17;
    const double tau = kBeta / 16.0;
    pigs::PrimitiveAction act(tau, m);
    for (std::int64_t k = 0; k <= 3; ++k) {
        const std::int64_t h = std::int64_t{1} << k;
        std::vector<double> v_old(m), v_new(m), po(m, kNaN), pn(m, kNaN);
        for (std::int64_t i = 0; i < m; ++i) {
            v_old[i] = tr.normal();
            v_new[i] = tr.normal();
        }
        double want = 0.0;
        for (std::int64_t s = 0; s <= m - 1; s += h) {
            po[s] = v_old[s];
            pn[s] = v_new[s];
            const double w = (s == 0 || s == m - 1) ? 0.5 : 1.0;
            want -= static_cast<double>(h) * tau * w * (v_new[s] - v_old[s]);
        }
        const double got = act.log_ratio_coarse(po.data(), pn.data(), 0, m - 1, k);
        const double tol =
            32.0 * kEps * (static_cast<double>(h) * tau * (abs_sum(v_old) + abs_sum(v_new)) + 1.0);
        CHECK_CLOSE(got, want, 0.0, tol);
        if (k == 0) CHECK_CLOSE(got, act.log_ratio_full(v_old.data(), v_new.data(), 0, m - 1).value,
                                1e-14, 1e-14);
    }
}

PIGS_TEST(bad_ranges_and_levels_throw) {
    const std::int64_t m = 17;
    std::vector<double> v(m, 1.0);
    pigs::PrimitiveAction prim(0.125, m);
    pigs::ExtrapolatedAction ext(0.125, m, false);

    for (auto [s0, s1] : std::array<std::pair<std::int64_t, std::int64_t>, 5>{
             {{3, 2}, {-1, 2}, {0, 17}, {0, 20}, {17, 17}}}) {
        CHECK_THROWS(prim.log_ratio_full(v.data(), v.data(), s0, s1), std::invalid_argument);
        CHECK_THROWS(ext.log_ratio_full(v.data(), v.data(), s0, s1), std::invalid_argument);
        CHECK_THROWS(prim.log_ratio_coarse(v.data(), v.data(), s0, s1, 0), std::invalid_argument);
        CHECK_THROWS(ext.log_ratio_coarse(v.data(), v.data(), s0, s1, 1), std::invalid_argument);
    }
    for (auto [s0, s1, k] : std::array<std::tuple<std::int64_t, std::int64_t, std::int64_t>, 5>{
             {{0, 3, 1}, {4, 2, 0}, {0, 6, 3}, {0, 8, -1}, {0, 0, 63}}}) {
        CHECK_THROWS(prim.log_ratio_coarse(v.data(), v.data(), s0, s1, k), std::invalid_argument);
        CHECK_THROWS(ext.log_ratio_coarse(v.data(), v.data(), s0, s1, k), std::invalid_argument);
    }
}

PIGS_TEST(log_shape_overflow_underflow_and_sign_change) {
    const auto zero = pigs::log_shape(0.0, 0.0);
    CHECK(zero.ok);
    CHECK_CLOSE(zero.value, 0.0, 0.0, 64.0 * kEps);

    // Root at y = 0: e^x = 13/4
    const double x0 = std::log(3.25);
    CHECK(pigs::log_shape(x0 - 1e-4, 0.0).ok);
    const auto neg = pigs::log_shape(x0 + 1e-4, 0.0);
    CHECK(!neg.ok && neg.value == -kInf);

    // Large exponents where naive exp(x), exp(y) overflow/underflow
    const auto big_y = pigs::log_shape(700.0, 1e6);
    CHECK(big_y.ok && std::isfinite(big_y.value));
    CHECK_CLOSE(big_y.value, 1e6 + std::log(1.0 / 45.0), 1e-14, 1e-10);

    const auto big_x = pigs::log_shape(1e6, 700.0);
    CHECK(!big_x.ok && big_x.value == -kInf);

    const auto neg_both = pigs::log_shape(-1e6, -1e6);
    CHECK(neg_both.ok && std::isfinite(neg_both.value));
    CHECK_CLOSE(neg_both.value, std::log(64.0 / 45.0), 1e-14, 1e-14);
}

PIGS_TEST(extrapolated_ratio_block_boundaries_offsets_and_policies) {
    TestRng tr(202);
    const std::int64_t m = 9;
    const double tau = kBeta / 8.0;
    pigs::ExtrapolatedAction ext(tau, m, false);

    // All ranges (s0, s1) with NaN poisoning outside touched 4-link blocks
    for (std::int64_t s0 = 0; s0 < m; ++s0) {
        for (std::int64_t s1 = s0; s1 < m; ++s1) {
            std::vector<double> v_old(m), v_new(m), po(m, kNaN), pn(m, kNaN), prop;
            for (std::int64_t i = 0; i < m; ++i) {
                v_old[i] = 1.0 + tr.uniform();
                v_new[i] = 1.0 + tr.uniform();
            }
            prop = v_old;
            for (std::int64_t i = s0; i <= s1; ++i) {
                pn[i] = v_new[i];
                prop[i] = v_new[i];
            }
            for (std::int64_t b = 0; b < (m - 1) / 4; ++b) {
                if (4 * b <= s1 && 4 * b + 4 >= s0) {
                    for (std::int64_t j = 0; j <= 4; ++j) po[4 * b + j] = v_old[4 * b + j];
                }
            }
            const auto res = ext.log_ratio_full(po.data(), pn.data(), s0, s1);
            CHECK(res.ok);
            const double want = ext_log_weight_direct(prop, tau) - ext_log_weight_direct(v_old, tau);
            const double tol = 32.0 * kEps * (tau * (abs_sum(v_old) + abs_sum(prop)) + 1.0);
            CHECK_CLOSE(res.value, want, 0.0, tol);
        }
    }

    // Constant shift of whole path by +1 gives -4 tau * n_blocks; null proposal gives exact +0.0
    std::vector<double> c_old(m, 1e6), c_new(m, 1e6 + 1.0);
    const auto shift = ext.log_ratio_full(c_old.data(), c_new.data(), 0, m - 1);
    CHECK(shift.ok);
    CHECK_CLOSE(shift.value, -4.0 * tau * 2.0, 1e-12, 1e-12);
    const auto null_prop = ext.log_ratio_full(c_old.data(), c_old.data(), 2, 6);
    CHECK(null_prop.ok && null_prop.value == 0.0 && !std::signbit(null_prop.value));

    // Negative proposal: reject vs raise; negative current throws, untouched negative ignored
    const std::int64_t m17 = 17;
    pigs::ExtrapolatedAction ext_rej(0.125, m17, false);
    pigs::ExtrapolatedAction ext_raise(0.125, m17, true);
    std::vector<double> v_old(m17, 1.0), v_new(m17, 1.0);
    const std::array<double, 5> neg_blk{0.0, 40.0, 0.0, 40.0, 0.0};
    for (int j = 0; j < 5; ++j) v_new[4 + j] = neg_blk[j];
    const auto rej = ext_rej.log_ratio_full(v_old.data(), v_new.data(), 2, 8);
    CHECK(!rej.ok && rej.value == -kInf);
    CHECK_THROWS(ext_raise.log_ratio_full(v_old.data(), v_new.data(), 2, 8), std::runtime_error);

    std::vector<double> v_bad_cur(m17, 1.0), v_good(m17, 1.2);
    for (int j = 0; j < 5; ++j) v_bad_cur[8 + j] = neg_blk[j];
    CHECK_THROWS(ext_rej.log_ratio_full(v_bad_cur.data(), v_good.data(), 10, 10),
                 std::runtime_error);
    // Range 0..3 does not touch block 8..12: succeeds
    const auto ok_far = ext_rej.log_ratio_full(v_bad_cur.data(), v_good.data(), 0, 3);
    CHECK(ok_far.ok && std::isfinite(ok_far.value));
}

PIGS_TEST(block_coarse_dominated_boundary_and_range) {
    const double ln64 = std::log(64.0);
    auto make_block = [](double y, double tau, double ends) {
        const double s = ends + y / (3.0 * tau);
        return std::array<double, 5>{ends, s, s, s, ends};
    };
    for (double tau : {0.01, 0.5}) {
        for (double ends : {0.0, -1.0}) {
            const auto below = make_block(ln64 - 1e-9, tau, ends);
            const auto above = make_block(ln64 + 1e-9, tau, ends);
            CHECK(!pigs::block_coarse_dominated(below.data(), 0, tau));
            CHECK(pigs::block_coarse_dominated(above.data(), 0, tau));
        }
    }
    // Offset check and ExtrapolatedAction::coarse_dominated over a sub-range
    const double tau = 0.0625;
    std::vector<double> v(13, 0.0);
    const auto hot = make_block(ln64 + 0.5, tau, 0.0);
    for (int j = 0; j < 5; ++j) v[4 + j] = hot[j];
    CHECK(!pigs::block_coarse_dominated(v.data(), 0, tau));
    CHECK(pigs::block_coarse_dominated(v.data(), 4, tau));
    CHECK(!pigs::block_coarse_dominated(v.data(), 8, tau));

    std::vector<double> zeros(13, 0.0);
    pigs::ExtrapolatedAction ext(tau, 13, false);
    CHECK(!ext.coarse_dominated(zeros.data(), v.data(), 0, 3));
    CHECK(ext.coarse_dominated(zeros.data(), v.data(), 5, 7));
}

PIGS_TEST_MAIN()
