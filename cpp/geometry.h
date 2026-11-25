// Unit-vector and rotation helpers; port of pigs/_kernels/geometry.py (same names).
// Vectors are length-3 arrays (`const double*` in, `Vec3` out); kernels that write to `out`
// read their inputs first, so `out` may alias an input. No allocation, no exceptions:
// the samplers require sigma >= 0 (not NaN), which callers validate.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

#include "rng.h"

namespace pigs {

using Vec3 = std::array<double, 3>;

inline constexpr double kPi = std::numbers::pi;

// Below this norm a + b is treated as zero in normalized_midpoint.
inline constexpr double kAntipodalNorm = 1e-150;

// Above this width sample_truncated_angle uses uniform proposals (sqrt(2 pi)).
inline const double kUniformProposalSigma = std::sqrt(2.0 * std::numbers::pi);

// acos with its argument clamped to [-1, 1].
inline double safe_acos(double c) noexcept {
    if (c >= 1.0) return 0.0;
    if (c <= -1.0) return kPi;
    return std::acos(c);
}

// Angle in [0, pi] between a and b: atan2(|a x b|, a . b).
inline double angle_between(const double* a, const double* b) noexcept {
    const double c0 = a[1] * b[2] - a[2] * b[1];
    const double c1 = a[2] * b[0] - a[0] * b[2];
    const double c2 = a[0] * b[1] - a[1] * b[0];
    return std::atan2(std::sqrt(c0 * c0 + c1 * c1 + c2 * c2),
                      a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}

// Deterministic orthonormal (e1, e2) perpendicular to unit u, (u, e1, e2) right-handed.
inline std::pair<Vec3, Vec3> perpendicular_basis(const double* u) noexcept {
    const double u0 = u[0], u1 = u[1], u2 = u[2];
    const double a0 = std::abs(u0), a1 = std::abs(u1), a2 = std::abs(u2);
    double r0, r1, r2;
    if (a0 <= a1 && a0 <= a2) {
        r0 = 1.0; r1 = 0.0; r2 = 0.0;
    } else if (a1 <= a2) {
        r0 = 0.0; r1 = 1.0; r2 = 0.0;
    } else {
        r0 = 0.0; r1 = 0.0; r2 = 1.0;
    }
    const double d = r0 * u0 + r1 * u1 + r2 * u2;
    double p0 = r0 - d * u0, p1 = r1 - d * u1, p2 = r2 - d * u2;
    const double n = std::sqrt(p0 * p0 + p1 * p1 + p2 * p2);
    p0 /= n; p1 /= n; p2 /= n;
    const double q0 = u1 * p2 - u2 * p1;
    const double q1 = u2 * p0 - u0 * p2;
    const double q2 = u0 * p1 - u1 * p0;
    const double m = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    return {Vec3{p0, p1, p2}, Vec3{q0 / m, q1 / m, q2 / m}};
}

// Uniformly random unit vector perpendicular to unit u; draws exactly one uniform.
inline Vec3 random_perpendicular_axis(const double* u, Rng& rng) noexcept {
    const auto [e1, e2] = perpendicular_basis(u);
    const double phi = 2.0 * kPi * rng.uniform();
    const double c = std::cos(phi);
    const double s = std::sin(phi);
    return {c * e1[0] + s * e2[0], c * e1[1] + s * e2[1], c * e1[2] + s * e2[2]};
}

// Rotate v by angle (right-handed) about unit axis (Rodrigues); out may alias v.
inline void rotate_about_axis(const double* v, const double* axis, double angle,
                              double* out) noexcept {
    const double k0 = axis[0], k1 = axis[1], k2 = axis[2];
    const double v0 = v[0], v1 = v[1], v2 = v[2];
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double kv = (k0 * v0 + k1 * v1 + k2 * v2) * (1.0 - c);
    out[0] = c * v0 + s * (k1 * v2 - k2 * v1) + kv * k0;
    out[1] = c * v1 + s * (k2 * v0 - k0 * v2) + kv * k1;
    out[2] = c * v2 + s * (k0 * v1 - k1 * v0) + kv * k2;
}

// 3x3 row-major matrix R of the right-handed rotation about unit axis, so R v is rotated v.
inline void rotation_matrix(const double* axis, double angle, double* out) noexcept {
    const double k0 = axis[0], k1 = axis[1], k2 = axis[2];
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double t = 1.0 - c;
    out[0] = c + t * k0 * k0;
    out[1] = t * k0 * k1 - s * k2;
    out[2] = t * k0 * k2 + s * k1;
    out[3] = t * k1 * k0 + s * k2;
    out[4] = c + t * k1 * k1;
    out[5] = t * k1 * k2 - s * k0;
    out[6] = t * k2 * k0 - s * k1;
    out[7] = t * k2 * k1 + s * k0;
    out[8] = c + t * k2 * k2;
}

// |N(0, sigma^2)| conditioned on <= pi. Requires sigma >= 0 (inf allowed), not NaN.
inline double sample_truncated_angle(double sigma, Rng& rng) noexcept {
    if (sigma <= kUniformProposalSigma) {
        while (true) {
            const double theta = std::abs(sigma * rng.normal());
            if (theta <= kPi) return theta;
        }
    }
    const double inv = 0.5 / (sigma * sigma);
    while (true) {
        const double theta = kPi * rng.uniform();
        if (rng.uniform() < std::exp(-theta * theta * inv)) return theta;
    }
}

// Length of a 2D Gaussian vector (width sigma) conditioned on <= pi, by CDF inversion with
// exactly one uniform. Requires sigma >= 0 (inf allowed), not NaN.
inline double sample_truncated_rayleigh(double sigma, Rng& rng) noexcept {
    const double u = rng.uniform();
    if (sigma == 0.0) return 0.0;
    if (sigma == std::numeric_limits<double>::infinity()) return kPi * std::sqrt(u);
    const double mass = -std::expm1(-(kPi * kPi) / (2.0 * sigma * sigma));
    return std::min(sigma * std::sqrt(-2.0 * std::log1p(-u * mass)), kPi);
}

// (a + b) / |a + b| for unit vectors; for antipodal inputs, e1 of perpendicular_basis(a).
inline Vec3 normalized_midpoint(const double* a, const double* b) noexcept {
    const double s0 = a[0] + b[0], s1 = a[1] + b[1], s2 = a[2] + b[2];
    const double n = std::sqrt(s0 * s0 + s1 * s1 + s2 * s2);
    if (n > kAntipodalNorm) return {s0 / n, s1 / n, s2 / n};
    return perpendicular_basis(a).first;
}

}  // namespace pigs
