// The built-in terms (formulas of pigs.potentials.library and pigs.trial.library). They are
// precompiled into pigs._core (cpp/bind_builtins.cpp); parameter fields are named as below.
#pragma once

#include <cmath>
#include <limits>

#include "plugin.h"

namespace pigs::builtin {

inline constexpr double kPi = 3.14159265358979323846;

// ---- potentials

// k |x - center|^2 / 2; center (d,), or null data for the origin.
struct HarmonicTrap {
    double k;
    ArrayN<1> center;
    double one_body(const Bead& b) const {
        double s = 0.0;
        for (std::int64_t a = 0; a < b.d; ++a) {
            const double dx = center.data != nullptr ? b.x[a] - center(a) : b.x[a];
            s += dx * dx;
        }
        return 0.5 * k * s;
    }
};
PIGS_POTENTIAL(HarmonicTrap, k, center)

// k sum_a x_a^4
struct QuarticTrap {
    double k;
    double one_body(const Bead& b) const {
        double s = 0.0;
        for (std::int64_t a = 0; a < b.d; ++a) {
            const double x2 = b.x[a] * b.x[a];
            s += x2 * x2;
        }
        return k * s;
    }
};
PIGS_POTENTIAL(QuarticTrap, k)

// -strength axis.u
struct ExternalField {
    double strength;
    ArrayN<1> axis;
    double one_body(const Bead& b) const {
        if (b.u == nullptr) return 0.0;
        return -strength * (axis(0) * b.u[0] + axis(1) * b.u[1] + axis(2) * b.u[2]);
    }
};
PIGS_POTENTIAL(ExternalField, strength, axis)

// C/(4 pi) (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3; +inf at r = 0.
struct DipoleDipole {
    double strength;
    template <class V>
    V pair(const Pair<V>& q) const {
        const V ui_dr = q.ui[0] * q.dr[0] + q.ui[1] * q.dr[1] + q.ui[2] * q.dr[2];
        const V uj_dr = q.uj[0] * q.dr[0] + q.uj[1] * q.dr[1] + q.uj[2] * q.dr[2];
        const V uiuj = q.ui[0] * q.uj[0] + q.ui[1] * q.uj[1] + q.ui[2] * q.uj[2];
        const V v = strength / (4.0 * kPi) * (uiuj - 3.0 * ui_dr * uj_dr / q.r2) /
                    (q.r2 * pigs::sqrt(q.r2));
        return pigs::select(q.r2 == V(0.0), V(std::numeric_limits<double>::infinity()), v);
    }
};
PIGS_POTENTIAL(DipoleDipole, strength)

// The same with every dipole along the unit vector axis.
struct DipoleDipoleFixed {
    double strength;
    ArrayN<1> axis;
    template <class V>
    V pair(const Pair<V>& q) const {
        const V n_dr = axis(0) * q.dr[0] + axis(1) * q.dr[1] + axis(2) * q.dr[2];
        const double nn = axis(0) * axis(0) + axis(1) * axis(1) + axis(2) * axis(2);
        const V v = strength / (4.0 * kPi) * (nn - 3.0 * n_dr * n_dr / q.r2) /
                    (q.r2 * pigs::sqrt(q.r2));
        return pigs::select(q.r2 == V(0.0), V(std::numeric_limits<double>::infinity()), v);
    }
};
PIGS_POTENTIAL(DipoleDipoleFixed, strength, axis)

// ui^T S_ij uj (pair) and u^T S_pp u (one body); tensor (N, N, 3, 3). Used as
// IncludedImages<CouplingTensor>.
struct CouplingTensor {
    ArrayN<4> tensor;
    double one_body(const Bead& b) const {
        if (b.u == nullptr) return 0.0;
        double s = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) s += b.u[a] * tensor(b.p, b.p, a, c) * b.u[c];
        return s;
    }
    double pair(const Pair<double>& q) const {
        double s = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) s += q.ui[a] * tensor(q.i, q.j, a, c) * q.uj[c];
        return s;
    }
};
PIGS_POTENTIAL(CouplingTensor, tensor)

// ---- trial wavefunctions (ln phi)

// -alpha |x|^2
struct GaussianTrial {
    double alpha;
    double one_body(const Bead& b) const {
        double s = 0.0;
        for (std::int64_t a = 0; a < b.d; ++a) s += b.x[a] * b.x[a];
        return -alpha * s;
    }
    Laplacians one_body_derivs(const Bead& b, double* grad_x, double*) const {
        for (std::int64_t a = 0; a < b.d; ++a) grad_x[a] += -2.0 * alpha * b.x[a];
        return {-2.0 * alpha * static_cast<double>(b.d), 0.0};
    }
};
PIGS_TRIAL(GaussianTrial, alpha)

// -alpha |x|; at r = 0 adds nothing and returns lap -inf (0 if alpha == 0).
struct ExponentialTrial {
    double alpha;
    double one_body(const Bead& b) const {
        double s = 0.0;
        for (std::int64_t a = 0; a < b.d; ++a) s += b.x[a] * b.x[a];
        return -alpha * std::sqrt(s);
    }
    Laplacians one_body_derivs(const Bead& b, double* grad_x, double*) const {
        double s = 0.0;
        for (std::int64_t a = 0; a < b.d; ++a) s += b.x[a] * b.x[a];
        const double r = std::sqrt(s);
        if (r == 0.0) return {alpha > 0.0 ? -std::numeric_limits<double>::infinity() : 0.0, 0.0};
        for (std::int64_t a = 0; a < b.d; ++a) grad_x[a] += -alpha * b.x[a] / r;
        return {-alpha * static_cast<double>(b.d - 1) / r, 0.0};
    }
};
PIGS_TRIAL(ExponentialTrial, alpha)

// a (axis . u)
struct FieldAlignedRotorTrial {
    double a;
    ArrayN<1> axis;
    double one_body(const Bead& b) const {
        if (b.u == nullptr) return 0.0;
        return a * (axis(0) * b.u[0] + axis(1) * b.u[1] + axis(2) * b.u[2]);
    }
    Laplacians one_body_derivs(const Bead& b, double*, double* grad_u) const {
        if (b.u == nullptr) return {0.0, 0.0};
        const double c = axis(0) * b.u[0] + axis(1) * b.u[1] + axis(2) * b.u[2];
        for (int k = 0; k < 3; ++k) grad_u[k] += a * (axis(k) - c * b.u[k]);
        return {0.0, -2.0 * a * c};
    }
};
PIGS_TRIAL(FieldAlignedRotorTrial, a, axis)

// -c |dr|^2
struct PairGaussianTrial {
    double c;
    double pair(const Pair<double>& q) const { return -c * q.r2; }
    PairLaplacians pair_derivs(const Pair<double>& q, double* grad_dr, double*, double*) const {
        for (std::int64_t a = 0; a < q.d; ++a) grad_dr[a] += -2.0 * c * q.dr[a];
        return {-2.0 * c * static_cast<double>(q.d), 0.0, 0.0};
    }
};
PIGS_TRIAL(PairGaussianTrial, c)

}  // namespace pigs::builtin
