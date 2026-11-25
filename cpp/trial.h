// Trial wavefunction: the engine's view of a PigsTrialTerm (pigs/abi.h). Python-free; the plugin
// (a Numba cfunc table or compiled C++) is owned by whoever builds the Trial.
//
// Mirrors pigs/trial/kernels.py: log_ratio is ln Psi(new) - ln Psi(old) for end-slice particle p
// moving to (xp, up); kinetic_local is sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "pigs/abi.h"

namespace pigs {

class Trial {
public:
    explicit Trial(const PigsTrialTerm& term) : term_(term) {
        if (term_.abi_version != PIGS_ABI_VERSION)
            throw std::invalid_argument("trial plugin was built for a different pigs ABI version");
        if (term_.log_ratio == nullptr || term_.kinetic_local == nullptr)
            throw std::invalid_argument("trial plugin has a null function pointer");
    }

    // x_end (n, d), u_end (n, w), species (n,), xp (d,), up (w,); work has >= PIGS_WORK_SIZE
    // doubles (the term may use the first d).
    double log_ratio(const double* x_end, const double* u_end, const std::int64_t* species,
                     std::int64_t n, std::int64_t d, std::int64_t w, std::int64_t p,
                     const double* xp, const double* up, double* work) const {
        return term_.log_ratio(term_.ctx, x_end, u_end, species, n, d, w, p, xp, up, work);
    }

    // lam, B: per-particle prefactors (n,).
    double kinetic_local(const double* x_end, const double* u_end, const std::int64_t* species,
                         std::int64_t n, std::int64_t d, std::int64_t w, const double* lam,
                         const double* B) const {
        return term_.kinetic_local(term_.ctx, x_end, u_end, species, n, d, w, lam, B);
    }

private:
    PigsTrialTerm term_;
};

}  // namespace pigs
