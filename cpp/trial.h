// Trial wavefunction: the engine's view of a PigsTrialTerm (pigs/abi.h). Python-free; the plugin
// (a Numba cfunc table or compiled C++) is owned by whoever builds the Trial.
//
// Mirrors pigs/trial/kernels.py: log_ratio is ln Psi(new) - ln Psi(old) for end-slice particle p
// moving to (xp, up); kinetic_local is sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pigs/abi.h"

namespace pigs {

class Trial {
public:
    // A product of terms: each composable (derivs) or, alone, one with kinetic_local. No terms
    // is the constant trial.
    explicit Trial(std::vector<PigsTrialTerm> terms) : terms_(std::move(terms)) {
        for (const PigsTrialTerm& t : terms_) {
            if (t.abi_version != PIGS_ABI_VERSION)
                throw std::invalid_argument("trial plugin was built for a different pigs ABI version");
            if (t.log_ratio == nullptr || (t.derivs == nullptr) == (t.kinetic_local == nullptr))
                throw std::invalid_argument(
                    "a trial plugin needs log_ratio and exactly one of derivs and kinetic_local");
            if (t.kinetic_local != nullptr && terms_.size() != 1)
                throw std::invalid_argument(
                    "a trial term with kinetic_local (CustomTrial) cannot be combined with others");
        }
    }

    // x_end (n, d), u_end (n, w), species (n,), xp (d,), up (w,); work has >= PIGS_WORK_SIZE
    // doubles (the term may use the first d).
    double log_ratio(const double* x_end, const double* u_end, const std::int64_t* species,
                     std::int64_t n, std::int64_t d, std::int64_t w, std::int64_t p,
                     const double* xp, const double* up, double* work) const {
        double total = 0.0;
        for (const PigsTrialTerm& t : terms_)
            total += t.log_ratio(t.ctx, x_end, u_end, species, n, d, w, p, xp, up, work);
        return total;
    }

    // lam, B: per-particle prefactors (n,). Not thread safe (scratch owned by the object).
    double kinetic_local(const double* x_end, const double* u_end, const std::int64_t* species,
                         std::int64_t n, std::int64_t d, std::int64_t w, const double* lam,
                         const double* B) {
        if (terms_.empty()) return 0.0;
        if (terms_[0].kinetic_local != nullptr)
            return terms_[0].kinetic_local(terms_[0].ctx, x_end, u_end, species, n, d, w, lam, B);
        const auto un = static_cast<std::size_t>(n);
        gx_.assign(un * static_cast<std::size_t>(d), 0.0);
        gu_.assign(un * static_cast<std::size_t>(w), 0.0);
        lx_.assign(un, 0.0);
        lu_.assign(un, 0.0);
        for (const PigsTrialTerm& t : terms_)
            t.derivs(t.ctx, x_end, u_end, species, n, d, w, gx_.data(), gu_.data(), lx_.data(),
                     lu_.data());
        double total = 0.0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (lam[i] != 0.0) {
                double g2 = 0.0;
                for (std::int64_t a = 0; a < d; ++a) g2 += gx_[i * d + a] * gx_[i * d + a];
                total -= lam[i] * (lx_[i] + g2);
            }
            if (B[i] != 0.0) {
                double g2 = 0.0;
                for (std::int64_t a = 0; a < w; ++a) g2 += gu_[i * w + a] * gu_[i * w + a];
                total -= B[i] * (lu_[i] + g2);
            }
        }
        return total;
    }

private:
    std::vector<PigsTrialTerm> terms_;
    std::vector<double> gx_, gu_, lx_, lu_;
};

}  // namespace pigs
