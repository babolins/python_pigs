// Actions: port of pigs/action/{base,primitive,extrapolated}.py.
//
// Both actions return log weight ratios ln(W_new / W_old) = -(S_new - S_old) over the slices
// s0..s1 (inclusive). `v_old` is the path's slice energies (length M), `v_new` holds the proposed
// energies on s0..s1 only (other entries are never read). Errors are thrown where the Numba
// kernels raise: std::invalid_argument (-> ValueError) and std::runtime_error (-> RuntimeError).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace pigs {

struct LogWeight {
    double value;
    bool ok;
};

namespace action_detail {

inline constexpr double kC0 = 64.0 / 45.0;
inline constexpr double kC1 = -4.0 / 9.0;
inline constexpr double kC2 = 1.0 / 45.0;
inline constexpr double kInf = std::numeric_limits<double>::infinity();

struct Differences {
    double a, a_minus_b, a_minus_c;
};

// port of extrapolated.py: _differences
inline Differences differences(double v0, double v1, double v2, double v3, double v4) {
    const double ends = 0.5 * (v0 + v4);
    return {ends + v1 + v2 + v3, v1 - v2 + v3 - ends, v1 + v2 + v3 - 3.0 * ends};
}

}  // namespace action_detail

// port of extrapolated.py: log_shape. (ln f, true) for f = 64/45 - 4/9 e^x + 1/45 e^y if f > 0,
// else (-inf, false).
inline LogWeight log_shape(double x, double y) {
    using namespace action_detail;
    const double m = std::max({0.0, x, y});
    const double s = kC0 * std::exp(-m) + kC1 * std::exp(x - m) + kC2 * std::exp(y - m);
    if (s > 0.0) return {m + std::log(s), true};
    return {-kInf, false};
}

// port of extrapolated.py: block_log_weight (block of slices i..i+4 of v).
inline LogWeight block_log_weight(const double* v, std::int64_t i, double tau) {
    using namespace action_detail;
    const Differences d = differences(v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4]);
    const LogWeight f = log_shape(tau * d.a_minus_b, tau * d.a_minus_c);
    if (!f.ok) return {-kInf, false};
    return {-tau * d.a + f.value, true};
}

// port of extrapolated.py: block_coarse_dominated, tau (a - c) > ln 64.
inline bool block_coarse_dominated(const double* v, std::int64_t i, double tau) {
    const auto d = action_detail::differences(v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4]);
    return tau * d.a_minus_c > std::log(64.0);
}

// port of primitive.py: make_log_ratio_coarse (shared by every action).
inline double log_ratio_coarse(const double* v_old, const double* v_new, std::int64_t s0,
                               std::int64_t s1, std::int64_t k, double tau, std::int64_t n_slices) {
    const std::int64_t last = n_slices - 1;
    if (k < 0 || s0 < 0 || s1 > last || s0 > s1)
        throw std::invalid_argument("log_ratio_coarse: bad range or level (s0=" +
                                    std::to_string(s0) + ", s1=" + std::to_string(s1) +
                                    ", k=" + std::to_string(k) + ")");
    if (k > 62) throw std::invalid_argument("log_ratio_coarse: level too large");
    const std::int64_t h = std::int64_t{1} << k;
    if ((s1 - s0) % h != 0)
        throw std::invalid_argument("log_ratio_coarse: range not aligned to spacing (s0=" +
                                    std::to_string(s0) + ", s1=" + std::to_string(s1) +
                                    ", k=" + std::to_string(k) + ")");
    double total = 0.0;
    for (std::int64_t s = s0; s <= s1; s += h) {
        double d = v_new[s] - v_old[s];
        if (s == 0 || s == last) d *= 0.5;
        total += d;
    }
    return -(static_cast<double>(h) * tau) * total;
}

// port of primitive.py: PrimitiveAction.
class PrimitiveAction {
public:
    PrimitiveAction(double tau, std::int64_t n_slices) : tau_(tau), n_slices_(n_slices) {}

    double log_ratio_coarse(const double* v_old, const double* v_new, std::int64_t s0,
                            std::int64_t s1, std::int64_t k) const {
        return pigs::log_ratio_coarse(v_old, v_new, s0, s1, k, tau_, n_slices_);
    }
    LogWeight log_ratio_full(const double* v_old, const double* v_new, std::int64_t s0,
                             std::int64_t s1) const {
        return {log_ratio_coarse(v_old, v_new, s0, s1, 0), true};
    }
    bool coarse_dominated(const double*, const double*, std::int64_t, std::int64_t) const {
        return false;
    }
    std::int64_t n_slices() const { return n_slices_; }

private:
    double tau_;
    std::int64_t n_slices_;
};

// port of extrapolated.py: ExtrapolatedAction.build_kernels.
class ExtrapolatedAction {
public:
    ExtrapolatedAction(double tau, std::int64_t n_slices, bool raise_on_negative)
        : tau_(tau),
          n_slices_(n_slices),
          n_blocks_((n_slices - 1) / 4),
          raise_on_negative_(raise_on_negative) {}

    double log_ratio_coarse(const double* v_old, const double* v_new, std::int64_t s0,
                            std::int64_t s1, std::int64_t k) const {
        return pigs::log_ratio_coarse(v_old, v_new, s0, s1, k, tau_, n_slices_);
    }

    LogWeight log_ratio_full(const double* v_old, const double* v_new, std::int64_t s0,
                             std::int64_t s1) const {
        using namespace action_detail;
        if (s0 < 0 || s1 > n_slices_ - 1 || s0 > s1)
            throw std::invalid_argument("log_ratio_full: need 0 <= s0 <= s1 <= M - 1 (s0=" +
                                        std::to_string(s0) + ", s1=" + std::to_string(s1) + ")");
        double total = 0.0;
        for (std::int64_t b = block_begin(s0); b <= block_end(s1); ++b) {
            const std::int64_t i = 4 * b;
            const double o0 = v_old[i], o1 = v_old[i + 1], o2 = v_old[i + 2], o3 = v_old[i + 3],
                         o4 = v_old[i + 4];
            const double d0 = in(i, s0, s1) ? v_new[i] - o0 : 0.0;
            const double d1 = in(i + 1, s0, s1) ? v_new[i + 1] - o1 : 0.0;
            const double d2 = in(i + 2, s0, s1) ? v_new[i + 2] - o2 : 0.0;
            const double d3 = in(i + 3, s0, s1) ? v_new[i + 3] - o3 : 0.0;
            const double d4 = in(i + 4, s0, s1) ? v_new[i + 4] - o4 : 0.0;
            const Differences old_d = differences(o0, o1, o2, o3, o4);
            const LogWeight old_f = log_shape(tau_ * old_d.a_minus_b, tau_ * old_d.a_minus_c);
            if (!old_f.ok)
                throw std::runtime_error(
                    "ExtrapolatedAction: the current configuration has a negative weight in "
                    "block " +
                    std::to_string(b) + " (slices " + std::to_string(i) + " to " +
                    std::to_string(i + 4) +
                    "); the time step is too large for this action (increase n_slices, or use "
                    "PrimitiveAction)");
            // Proposed values: v_new inside s0..s1, v_old outside.
            const Differences new_d =
                differences(o0 + d0, o1 + d1, o2 + d2, o3 + d3, o4 + d4);
            const LogWeight new_f = log_shape(tau_ * new_d.a_minus_b, tau_ * new_d.a_minus_c);
            if (!new_f.ok) {
                if (raise_on_negative_)
                    throw std::runtime_error(
                        "ExtrapolatedAction (negative_policy='raise'): a proposal has a "
                        "negative weight in the block of slices " +
                        std::to_string(i) + " to " + std::to_string(i + 4));
                return {-kInf, false};
            }
            const double da = 0.5 * (d0 + d4) + d1 + d2 + d3;
            total += -tau_ * da + (new_f.value - old_f.value);
        }
        return {total, true};
    }

    bool coarse_dominated(const double* v_old, const double* v_new, std::int64_t s0,
                          std::int64_t s1) const {
        using namespace action_detail;
        for (std::int64_t b = block_begin(s0); b <= block_end(s1); ++b) {
            const std::int64_t i = 4 * b;
            const double e0 = in(i, s0, s1) ? v_new[i] : v_old[i];
            const double e1 = in(i + 1, s0, s1) ? v_new[i + 1] : v_old[i + 1];
            const double e2 = in(i + 2, s0, s1) ? v_new[i + 2] : v_old[i + 2];
            const double e3 = in(i + 3, s0, s1) ? v_new[i + 3] : v_old[i + 3];
            const double e4 = in(i + 4, s0, s1) ? v_new[i + 4] : v_old[i + 4];
            if (tau_ * differences(e0, e1, e2, e3, e4).a_minus_c > std::log(64.0)) return true;
        }
        return false;
    }
    std::int64_t n_slices() const { return n_slices_; }

private:
    static bool in(std::int64_t s, std::int64_t s0, std::int64_t s1) { return s0 <= s && s <= s1; }
    // Python floor division for (s0 - 1) // 4 (s0 may be 0).
    std::int64_t block_begin(std::int64_t s0) const {
        return std::max<std::int64_t>(0, s0 == 0 ? 0 : (s0 - 1) / 4);
    }
    std::int64_t block_end(std::int64_t s1) const { return std::min(n_blocks_ - 1, s1 / 4); }

    double tau_;
    std::int64_t n_slices_;
    std::int64_t n_blocks_;
    bool raise_on_negative_;
};

}  // namespace pigs
