// Energy cache over physics plugins (ABI: pigs/abi.h); port of the cache logic of
// pigs/potentials/kernels.py (delta, commit, recompute). Header-only and Python-free.
//
// An Energy sums one or more PigsEnergyTerm plugins. The three cache arrays belong to the
// caller (the path) and are referenced, not copied: v_slice (M,), e_particle (M, N) and
// pair (M, N, N); the last two are only used by the strategies that maintain them. The
// per-bead methods allocate nothing, but use scratch owned by the object when several plugins
// have pair terms: use one Energy per thread (copies share the cache arrays).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pigs/abi.h"

namespace pigs {

// "none": no per-particle cache (2(N-1) evaluations per proposal); "particle": e_particle[s, p]
// (N-1 evaluations, plus N-1 on acceptance); "pair": also every pair term (small N only).
enum class CacheStrategy { none, particle, pair };

inline CacheStrategy parse_cache_strategy(const std::string& name) {
    if (name == "none") return CacheStrategy::none;
    if (name == "particle") return CacheStrategy::particle;
    if (name == "pair") return CacheStrategy::pair;
    throw std::invalid_argument("strategy must be one of ('none', 'particle', 'pair'), got '" +
                                name + "'");
}

class Energy {
public:
    // `e_particle` and `pair` may be null for strategies that do not use them.
    Energy(std::vector<PigsEnergyTerm> terms, CacheStrategy strategy, double* v_slice,
           double* e_particle, double* pair, std::int64_t n_slices, std::int64_t n,
           std::int64_t d, std::int64_t w)
        : terms_(std::move(terms)),
          strategy_(strategy),
          v_slice_(v_slice),
          e_particle_(e_particle),
          pair_(pair),
          m_(n_slices),
          n_(n),
          d_(d),
          w_(w) {
        for (const PigsEnergyTerm& t : terms_) {
            if (t.has_pair) ++n_pair_terms_;
            if (!t.pairwise && strategy != CacheStrategy::none)
                throw std::invalid_argument(
                    "a many-body (non-pairwise) potential needs the 'none' cache strategy");
        }
        has_pair_ = n_pair_terms_ > 0;
        if (n_pair_terms_ > 1) row_.resize(static_cast<std::size_t>(n));
        if (terms_.size() > 1) e_row_.resize(static_cast<std::size_t>(n));
        drift_row_.resize(static_cast<std::size_t>(n));
        drift_pair_.resize(static_cast<std::size_t>(n));
    }

    CacheStrategy strategy() const noexcept { return strategy_; }
    bool has_pair() const noexcept { return has_pair_; }

    // Energy of particle p at (xp, up) among the others of the slice (x_s, u_s). Writes
    // pair_out[j] (j != p) with the summed pair terms if any plugin has a pair term.
    double particle_energy(const double* x_s, const double* u_s, const std::int64_t* species,
                           std::int64_t p, const double* xp, const double* up, double* pair_out,
                           double* work) {
        double e = 0.0;
        if (n_pair_terms_ <= 1) {
            for (const PigsEnergyTerm& t : terms_)
                e += t.particle_energy(t.ctx, x_s, u_s, species, n_, d_, w_, p, xp, up, pair_out,
                                       work);
            return e;
        }
        for (std::int64_t j = 0; j < n_; ++j)
            if (j != p) pair_out[j] = 0.0;
        for (const PigsEnergyTerm& t : terms_) {
            if (!t.has_pair) {
                e += t.particle_energy(t.ctx, x_s, u_s, species, n_, d_, w_, p, xp, up, pair_out,
                                       work);
                continue;
            }
            e += t.particle_energy(t.ctx, x_s, u_s, species, n_, d_, w_, p, xp, up, row_.data(),
                                   work);
            for (std::int64_t j = 0; j < n_; ++j)
                if (j != p) pair_out[j] += row_[static_cast<std::size_t>(j)];
        }
        return e;
    }

    // Total energy of the slice (each pair once); e_out[p] = energy of particle p.
    double slice_energy(const double* x_s, const double* u_s, const std::int64_t* species,
                        double* e_out, double* work) {
        double total = 0.0;
        for (std::size_t k = 0; k < terms_.size(); ++k) {
            const PigsEnergyTerm& t = terms_[k];
            if (k == 0) {
                total += t.slice_energy(t.ctx, x_s, u_s, species, n_, d_, w_, e_out, work);
            } else {
                total += t.slice_energy(t.ctx, x_s, u_s, species, n_, d_, w_, e_row_.data(), work);
                for (std::int64_t i = 0; i < n_; ++i) e_out[i] += e_row_[static_cast<std::size_t>(i)];
            }
        }
        return total;
    }

    // Change of V when particle p of slice s moves to (xp, up); fills pair_out with the new
    // pair terms. Changes neither the cache nor the path.
    double delta(const double* x_s, const double* u_s, std::int64_t s, std::int64_t p,
                 const double* xp, const double* up, const std::int64_t* species, double* pair_out,
                 double* work) {
        double old;
        if (strategy_ != CacheStrategy::none) {
            old = e_particle_[s * n_ + p];
        } else {
            // pair_out is overwritten by the call for the new position, which comes last.
            old = particle_energy(x_s, u_s, species, p, x_s + p * d_, u_s + p * w_, pair_out, work);
        }
        return particle_energy(x_s, u_s, species, p, xp, up, pair_out, work) - old;
    }

    // Accepts the move just evaluated by delta (same arguments; dv and pair_out are its
    // result). Updates the cache of slice s, then writes xp, up into x_s[p], u_s[p] (which
    // they may alias). May overwrite pair_out.
    void commit(double* x_s, double* u_s, std::int64_t s, std::int64_t p, const double* xp,
                const double* up, const std::int64_t* species, double dv, double* pair_out,
                double* work) {
        v_slice_[s] += dv;
        if (strategy_ != CacheStrategy::none) {
            double* e = e_particle_ + s * n_;
            e[p] += dv;
            if (has_pair_) {
                if (strategy_ == CacheStrategy::pair) {
                    double* pr = pair_ + (s * n_ + p) * n_;
                    for (std::int64_t j = 0; j < n_; ++j) {
                        if (j == p) continue;
                        e[j] += pair_out[j] - pr[j];
                        pr[j] = pair_out[j];
                        pair_[(s * n_ + j) * n_ + p] = pair_out[j];
                    }
                } else {
                    // The old terms come from the same kernel; it overwrites pair_out, so
                    // add the new first.
                    for (std::int64_t j = 0; j < n_; ++j)
                        if (j != p) e[j] += pair_out[j];
                    particle_energy(x_s, u_s, species, p, x_s + p * d_, u_s + p * w_, pair_out,
                                    work);
                    for (std::int64_t j = 0; j < n_; ++j)
                        if (j != p) e[j] -= pair_out[j];
                }
            }
        }
        // Last, because the old coordinates were needed above.
        for (std::int64_t a = 0; a < d_; ++a) x_s[p * d_ + a] = xp[a];
        for (std::int64_t a = 0; a < w_; ++a) u_s[p * w_ + a] = up[a];
    }

    // Recomputes every entry the strategy maintains from the whole path (x: (M, N, d),
    // u: (M, N, w)) and returns the largest absolute change. Allocation-free.
    double recompute(const double* x, const double* u, const std::int64_t* species, double* work) {
        double drift = 0.0;
        double* e_out = drift_row_.data();
        double* pair_out = drift_pair_.data();
        for (std::int64_t s = 0; s < m_; ++s) {
            const double* x_s = x + s * n_ * d_;
            const double* u_s = u + s * n_ * w_;
            const double v = slice_energy(x_s, u_s, species, e_out, work);
            drift = std::fmax(drift, std::fabs(v - v_slice_[s]));
            v_slice_[s] = v;
            if (strategy_ != CacheStrategy::none) {
                for (std::int64_t p = 0; p < n_; ++p) {
                    drift = std::fmax(drift, std::fabs(e_out[p] - e_particle_[s * n_ + p]));
                    e_particle_[s * n_ + p] = e_out[p];
                }
            }
            if (strategy_ == CacheStrategy::pair && has_pair_) {
                for (std::int64_t p = 0; p < n_; ++p) {
                    particle_energy(x_s, u_s, species, p, x_s + p * d_, u_s + p * w_, pair_out,
                                    work);
                    for (std::int64_t j = 0; j < n_; ++j) {
                        if (j == p) continue;
                        double& c = pair_[(s * n_ + p) * n_ + j];
                        drift = std::fmax(drift, std::fabs(pair_out[j] - c));
                        c = pair_out[j];
                    }
                }
            }
        }
        return drift;
    }

private:
    std::vector<PigsEnergyTerm> terms_;
    CacheStrategy strategy_;
    double* v_slice_;
    double* e_particle_;
    double* pair_;
    std::int64_t m_, n_, d_, w_;
    int n_pair_terms_ = 0;
    bool has_pair_ = false;
    std::vector<double> row_;         // pair_out of one plugin when several have pair terms
    std::vector<double> e_row_;       // e_out of one plugin when there are several
    std::vector<double> drift_row_;   // recompute scratch
    std::vector<double> drift_pair_;  // recompute scratch
};

}  // namespace pigs
