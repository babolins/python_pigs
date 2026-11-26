// Turns C++ terms (pigs/potential.h, pigs/trial.h) into physics plugins (pigs/abi.h).
//
// A runtime-compiled module is one translation unit that includes this header, defines its
// terms (each registered with PIGS_POTENTIAL / PIGS_CUSTOM_POTENTIAL / PIGS_TRIAL) and ends
// with one export macro, which generates the extern "C" symbols listed in abi.h:
//
//   PIGS_EXPORT_ENERGY_MODULE(D, BOUNDARY, Term1, Term2, ...)
//   PIGS_EXPORT_TRIAL_MODULE(D, BOUNDARY, Term1, ...)
//
// D = number of spatial dimensions (1..3, or 0 for none); BOUNDARY = pigs::Open or
// pigs::Periodic (open dimensions of a periodic system have +inf box lengths). Terms may be
// wrapped in pigs::IncludedImages<T> / pigs::NotPairwise<T> (pigs/potential.h). All terms of a
// module form ONE plugin: the energy of the sum, the product of the trials, with one
// displacement per pair and every term's cutoff applied.
//
// Define PIGS_NO_SIMD before including to avoid xsimd (batched terms then run one pair at a time).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "abi.h"
#include "boundary.h"
#include "potential.h"
#include "trial.h"
#include "vmath.h"

namespace pigs {

struct Open {};      // no periodic dimension
struct Periodic {};  // periodic in every dimension whose box length is finite

namespace detail {

template <int D, class B>
struct BoundaryOf;
template <int D>
struct BoundaryOf<D, Open> {
    using type = OpenBoundary<D>;
    static type make(const double*) { return type{}; }
};
template <int D>
struct BoundaryOf<D, Periodic> {
    using type = PeriodicBoundary<D>;
    static type make(const double* box) {
        bool periodic[D > 0 ? D : 1] = {};
        for (int a = 0; a < D; ++a) periodic[a] = std::isfinite(box[a]);
        return type(box, periodic);
    }
};

template <class T>
T load_term(const PigsTermParams& p) noexcept {
    T t{};
    pigs_load(t, p);  // found by argument-dependent lookup (macro-generated)
    return t;
}

template <class... T, std::size_t... I>
std::tuple<T...> load_terms(const PigsTermParams* p, std::index_sequence<I...>) noexcept {
    return std::tuple<T...>{load_term<T>(p[I])...};
}

template <std::size_t N, class F>
inline void each_index(F&& f) {
    [&]<std::size_t... I>(std::index_sequence<I...>) { (f(std::integral_constant<std::size_t, I>{}), ...); }(
        std::make_index_sequence<N>{});
}

// The setup is checked here; errors become the message of the make functions.
template <int D, std::size_t N>
void check_setup(const PigsSetup& s) {
    if (s.abi_version != PIGS_ABI_VERSION)
        throw std::runtime_error("module and pigs were built for different ABI versions");
    if (s.ndim != D) throw std::runtime_error("module was compiled for a different dimension");
    if (static_cast<std::size_t>(s.n_terms) != N)
        throw std::runtime_error("setup has the wrong number of terms");
}

template <class V>
inline V load(const double* p) {
    if constexpr (std::is_same_v<V, double>)
        return *p;
    else
        return V::load_unaligned(p);
}
template <class V>
inline Index<V> load_index(const std::int64_t* p) {
    if constexpr (std::is_same_v<V, double>)
        return *p;
    else
        return Index<V>::load_unaligned(p);
}

#ifndef PIGS_NO_SIMD
inline constexpr std::int64_t lanes = batch_size;
#else
inline constexpr std::int64_t lanes = 1;
#endif

// Scratch of the pair loops: grows to the largest slice seen, per thread, never shrinks.
struct Buffers {
    double* d;
    std::int64_t* i;
};
inline Buffers buffers(std::int64_t n, int D) {
    thread_local std::vector<double> dv;
    thread_local std::vector<std::int64_t> iv;
    const auto nd = static_cast<std::size_t>(n * (3 * D + 8) + 8);
    const auto ni = static_cast<std::size_t>(2 * n + 8);
    if (dv.size() < nd) dv.resize(nd);
    if (iv.size() < ni) iv.resize(ni);
    return {dv.data(), iv.data()};
}

// The partners of one particle, compacted: component a of partner m is dr[a * stride + m].
struct Compact {
    const double* dr;
    const double* r2;
    const double* uj;  // 3 components, or null without orientations
    const std::int64_t* j;
    const std::int64_t* sj;
    std::int64_t stride;
};
struct Mover {
    const double* up;  // null without orientations
    std::int64_t p, sp, d;
};

template <class V, int D>
inline Pair<V> build_pair(const Compact& c, const Mover& mv, std::int64_t m) {
    Pair<V> q;
    for (int a = 0; a < 3; ++a) {
        q.dr[a] = a < D ? load<V>(c.dr + a * c.stride + m) : V(0.0);
        q.ui[a] = V(mv.up != nullptr ? mv.up[a] : 0.0);
        q.uj[a] = c.uj != nullptr ? load<V>(c.uj + a * c.stride + m) : V(0.0);
    }
    q.r2 = load<V>(c.r2 + m);
    q.i = mv.p;
    q.si = mv.sp;
    q.j = load_index<V>(c.j + m);
    q.sj = load_index<V>(c.sj + m);
    q.d = mv.d;
    return q;
}

// Evaluates a pair term on `count` compacted partners into res (batches, then a scalar tail).
template <int D, class T>
inline void eval_pair_term(const T& t, const Compact& c, const Mover& mv, std::int64_t count,
                           double* res) {
    std::int64_t m = 0;
#ifndef PIGS_NO_SIMD
    if constexpr (HasBatchedPair<T>) {
        for (; m + batch_size <= count; m += batch_size) {
            const Batch v = t.template pair<Batch>(build_pair<Batch, D>(c, mv, m));
            v.store_unaligned(res + m);
        }
    }
#endif
    for (; m < count; ++m) {
        const Pair<double> q = build_pair<double, D>(c, mv, m);
        if constexpr (HasBatchedPair<T>)
            res[m] = t.template pair<double>(q);
        else
            res[m] = t.pair(q);
    }
}

inline void write_error(char* err, std::int64_t err_size, const char* msg) noexcept {
    if (err == nullptr || err_size <= 0) return;
    std::snprintf(err, static_cast<std::size_t>(err_size), "%s", msg);
}

}  // namespace detail

// ================================================================================ energy plugin

template <int D, class B, class... T>
class EnergyPlugin {
    static constexpr std::size_t N = sizeof...(T);
    static constexpr bool custom = (HasCustom<T> || ...);
    static constexpr bool any_pair = (HasPair<T> || ...);
    static constexpr bool any_raw = ((HasPair<T> && included_images<T>) || ...);
    static constexpr bool any_image = ((HasPair<T> && !included_images<T>) || ...);
    static_assert(!custom || N == 1, "a many-body (custom) potential must be the only term");
    static_assert(((HasOneBody<T> || HasPair<T> || HasCustom<T>) && ...),
                  "a potential term needs one_body, pair or (custom) particle_energy/slice_energy");

public:
    explicit EnergyPlugin(const PigsSetup& s) {
        detail::check_setup<D, N>(s);
        for (int a = 0; a < D; ++a) {
            periodic_[a] = std::is_same_v<B, Periodic> && std::isfinite(s.box[a]);
            box_[a] = periodic_[a] ? s.box[a] : INFINITY;
        }
        for (std::size_t k = 0; k < N; ++k) {
            params_[k] = s.params[k];
            cut2_[k] = s.cutoffs[k] * s.cutoffs[k];
        }
    }

    PigsEnergyTerm term() noexcept {
        PigsEnergyTerm t{};
        t.abi_version = PIGS_ABI_VERSION;
        t.has_pair = (any_pair || custom) ? 1 : 0;
        t.pairwise = pairwise<std::tuple_element_t<0, std::tuple<T...>>> ? 1 : 0;
        t.ctx = this;
        t.particle_energy = &EnergyPlugin::particle_energy;
        t.slice_energy = &EnergyPlugin::slice_energy;
        return t;
    }

private:
    using Terms = std::tuple<T...>;

    Terms load() const noexcept {
        return detail::load_terms<T...>(params_.data(), std::make_index_sequence<N>{});
    }

    static double one_body_sum(const Terms& terms, const double* x, const double* u,
                               const std::int64_t* species, std::int64_t p, std::int64_t d,
                               std::int64_t w) noexcept {
        double e = 0.0;
        detail::each_index<N>([&](auto idx) {
            using Term = std::tuple_element_t<idx, Terms>;
            if constexpr (HasOneBody<Term>)
                e += std::get<idx>(terms).one_body(
                    Bead{x, w > 0 ? u : nullptr, p, species[p], d});
        });
        return e;
    }

    // Terms evaluated in one fused pass over the partners. Batched terms go through the gather
    // and compaction path only where a SIMD batch has at least 4 lanes (x86 AVX2 / AVX-512); with
    // 1 or 2 lanes (NEON) the fused pass is faster (benchmarks/README.md).
    static constexpr bool fused = detail::lanes < 4 || !(HasBatchedPair<T> || ...);

    // Pair values of particle p (at xp, up) with the partners j in [0, jmax), j != p, summed
    // over the terms, into out[j]; returns e plus the out[j] in ascending order (accumulated in the
    // pass itself: a separate loop would be a serial chain of adds). x has D components per
    // particle (checked at construction).
    double row(const Terms& terms, const double* x, const double* u, const std::int64_t* species,
             std::int64_t n, std::int64_t d, std::int64_t w, std::int64_t p, const double* xp,
             const double* up, std::int64_t jmax, double* out, double e = 0.0) const noexcept {
        if constexpr (fused) {
            return row_fused(terms, x, u, species, d, w, p, xp, up, jmax, out, e);
        } else {
            row_gathered(terms, x, u, species, n, d, w, p, xp, up, jmax, out);
            for (std::int64_t j = 0; j < jmax; ++j)
                if (j != p) e += out[j];
            return e;
        }
    }

    // One pass: displacement (minimum image and/or raw, only as the terms need), r2, cutoff
    // test, evaluation, accumulation. No buffers.
    double row_fused(const Terms& terms, const double* x, const double* u,
                     const std::int64_t* species, std::int64_t d, std::int64_t w, std::int64_t p,
                     const double* xp, const double* up, std::int64_t jmax, double* out,
                     double e) const noexcept {
        constexpr int K = D > 0 ? D : 1;
        Pair<double> q{};
        for (int a = 0; a < 3 && w > 0; ++a) q.ui[a] = up[a];
        q.i = p;
        q.si = species[p];
        q.d = d;
        // Locals: stores through `out` could alias members, which would be reloaded every pair.
        double len[K], cut2[N];
        bool per[K];
        for (int a = 0; a < D; ++a) {
            len[a] = box_[a];
            per[a] = periodic_[a];
        }
        for (std::size_t k = 0; k < N; ++k) cut2[k] = cut2_[k];
        double xpl[K];
        for (int a = 0; a < D; ++a) xpl[a] = xp[a];
        for (std::int64_t j = 0; j < jmax; ++j) {
            if (j == p) continue;
            const double* xj = x + j * D;
            double raw[K], img[K];
            double r2_raw = 0.0, r2_img = 0.0;
            for (int a = 0; a < D; ++a) {
                const double dd = xpl[a] - xj[a];
                raw[a] = dd;
                r2_raw += dd * dd;
                if constexpr (any_image) {
                    img[a] = per[a] ? dd - len[a] * std::nearbyint(dd / len[a]) : dd;
                    r2_img += img[a] * img[a];
                }
            }
            q.j = j;
            q.sj = species[j];
            if (w > 0)
                for (int a = 0; a < 3; ++a) q.uj[a] = u[j * w + a];
            double acc = 0.0;
            detail::each_index<N>([&](auto idx) {
                using Term = std::tuple_element_t<idx, Terms>;
                if constexpr (HasPair<Term>) {
                    constexpr bool is_raw = included_images<Term>;
                    const double r2 = is_raw ? r2_raw : r2_img;
                    if (r2 > cut2[idx]) return;  // beyond the cutoff: exactly 0
                    q.r2 = r2;
                    for (int a = 0; a < D; ++a) q.dr[a] = is_raw ? raw[a] : img[a];
                    if constexpr (HasBatchedPair<Term>)
                        acc += std::get<idx>(terms).template pair<double>(q);
                    else
                        acc += std::get<idx>(terms).pair(q);
                }
            });
            out[j] = acc;
            e += acc;
        }
        return e;
    }

    // The batched path: displacements for all partners, then per term the partners inside the
    // cutoff compacted into buffers and evaluated in SIMD batches.
    void row_gathered(const Terms& terms, const double* x, const double* u,
                      const std::int64_t* species, std::int64_t n, std::int64_t d, std::int64_t w,
                      std::int64_t p, const double* xp, const double* up, std::int64_t jmax,
                      double* out) const noexcept {
        detail::Buffers buf = detail::buffers(n, D);
        double* rdr = buf.d;               // D * n: minimum-image displacements
        double* r2 = rdr + D * n;          // n
        double* rdr_raw = r2 + n;          // D * n (only with IncludedImages terms)
        double* r2_raw = rdr_raw + D * n;  // n
        double* cdr = r2_raw + n;          // D * n: compacted
        double* cr2 = cdr + D * n;         // n
        double* cuj = cr2 + n;             // 3 * n
        double* res = cuj + 3 * n;         // n
        std::int64_t* cj = buf.i;
        std::int64_t* csj = cj + n;

        for (std::int64_t j = 0; j < jmax; ++j) r2[j] = 0.0;
        if constexpr (any_raw)
            for (std::int64_t j = 0; j < jmax; ++j) r2_raw[j] = 0.0;
        for (int a = 0; a < D; ++a) {
            double* da = rdr + a * n;
            const double xa = xp[a];
            const double* xj = x + a;
            if constexpr (any_raw) {
                double* ra = rdr_raw + a * n;
                for (std::int64_t j = 0; j < jmax; ++j) {
                    const double raw = xa - xj[j * D];
                    ra[j] = raw;
                    r2_raw[j] += raw * raw;
                }
            }
            if (periodic_[a]) {
                const double len = box_[a];
                for (std::int64_t j = 0; j < jmax; ++j) {
                    double dd = xa - xj[j * D];
                    dd -= len * std::nearbyint(dd / len);
                    da[j] = dd;
                    r2[j] += dd * dd;
                }
            } else {
                for (std::int64_t j = 0; j < jmax; ++j) {
                    const double dd = xa - xj[j * D];
                    da[j] = dd;
                    r2[j] += dd * dd;
                }
            }
        }
        for (std::int64_t j = 0; j < jmax; ++j)
            if (j != p) out[j] = 0.0;

        const detail::Mover mv{w > 0 ? up : nullptr, p, species[p], d};
        detail::each_index<N>([&](auto idx) {
            using Term = std::tuple_element_t<idx, Terms>;
            if constexpr (HasPair<Term>) {
                constexpr bool raw = included_images<Term>;
                const double* sdr = raw ? rdr_raw : rdr;
                const double* sr2 = raw ? r2_raw : r2;
                const double c2 = cut2_[idx];
                std::int64_t m = 0;
                for (std::int64_t j = 0; j < jmax; ++j) {
                    if (j == p || sr2[j] > c2) continue;  // beyond the cutoff: exactly 0
                    cj[m] = j;
                    csj[m] = species[j];
                    cr2[m] = sr2[j];
                    for (int a = 0; a < D; ++a) cdr[a * n + m] = sdr[a * n + j];
                    if (w > 0)
                        for (int a = 0; a < 3; ++a) cuj[a * n + m] = u[j * w + a];
                    ++m;
                }
                const detail::Compact c{cdr, cr2, w > 0 ? cuj : nullptr, cj, csj, n};
                detail::eval_pair_term<D>(std::get<idx>(terms), c, mv, m, res);
                for (std::int64_t k = 0; k < m; ++k) out[cj[k]] += res[k];
            }
        });
    }

    Slice slice(const double* x, const double* u, const std::int64_t* species, std::int64_t n,
                std::int64_t d, std::int64_t w) const noexcept {
        return Slice{x, u, species, n, d, w, box_.data()};
    }

    static double particle_energy(void* ctx, const double* x, const double* u,
                                  const std::int64_t* species, std::int64_t n, std::int64_t d,
                                  std::int64_t w, std::int64_t p, const double* xp,
                                  const double* up, double* pair_out, double*) noexcept {
        const auto& self = *static_cast<const EnergyPlugin*>(ctx);
        const Terms terms = self.load();
        if constexpr (custom) {
            return std::get<0>(terms).particle_energy(self.slice(x, u, species, n, d, w), p, xp, up,
                                                      pair_out);
        } else {
            double e = one_body_sum(terms, xp, up, species, p, d, w);
            if constexpr (any_pair) {
                e = self.row(terms, x, u, species, n, d, w, p, xp, up, n, pair_out, e);
            }
            return e;
        }
    }

    static double slice_energy(void* ctx, const double* x, const double* u,
                               const std::int64_t* species, std::int64_t n, std::int64_t d,
                               std::int64_t w, double* e_out, double*) noexcept {
        const auto& self = *static_cast<const EnergyPlugin*>(ctx);
        const Terms terms = self.load();
        if constexpr (custom) {
            return std::get<0>(terms).slice_energy(self.slice(x, u, species, n, d, w), e_out);
        } else {
            double total = 0.0;
            for (std::int64_t p = 0; p < n; ++p) {
                e_out[p] = one_body_sum(terms, x + p * d, u + p * w, species, p, d, w);
                total += e_out[p];
            }
            if constexpr (any_pair) {
                // The row output lives past the 8n + ... doubles that row() uses internally.
                std::vector<double>& rowv = row_scratch(n);
                for (std::int64_t i = 0; i < n; ++i) {
                    self.row(terms, x, u, species, n, d, w, i, x + i * d, u + i * w, i, rowv.data());
                    for (std::int64_t j = 0; j < i; ++j) {
                        const double v = rowv[static_cast<std::size_t>(j)];
                        e_out[i] += v;
                        e_out[j] += v;
                        total += v;
                    }
                }
            }
            return total;
        }
    }

    static std::vector<double>& row_scratch(std::int64_t n) {
        thread_local std::vector<double> v;
        if (v.size() < static_cast<std::size_t>(n)) v.resize(static_cast<std::size_t>(n));
        return v;
    }

    std::array<double, (D > 0 ? D : 1)> box_{};
    std::array<bool, (D > 0 ? D : 1)> periodic_{};
    std::array<PigsTermParams, N> params_{};
    std::array<double, N> cut2_{};
};

// =================================================================================== trial plugin

template <int D, class B, class... T>
class TrialPlugin {
    static constexpr std::size_t N = sizeof...(T);
    static_assert(((HasOneBody<T> || HasPair<T>) && ...), "a trial term needs one_body or pair");
    static_assert(((!HasPair<T> || HasScalarPair<T>) && ...), "trial pair terms are scalar");
    static_assert(((!HasOneBody<T> || HasOneBodyDerivs<T>) && ...),
                  "a trial term with one_body needs one_body_derivs");
    static_assert(((!HasPair<T> || HasPairDerivs<T>) && ...),
                  "a trial term with pair needs pair_derivs");
    using Bnd = typename detail::BoundaryOf<D, B>::type;
    using Terms = std::tuple<T...>;

public:
    explicit TrialPlugin(const PigsSetup& s) : bnd_(detail::BoundaryOf<D, B>::make(s.box)) {
        detail::check_setup<D, N>(s);
        for (std::size_t k = 0; k < N; ++k) {
            params_[k] = s.params[k];
            cut2_[k] = s.cutoffs[k] * s.cutoffs[k];
        }
    }

    PigsTrialTerm term() noexcept {
        PigsTrialTerm t{};
        t.abi_version = PIGS_ABI_VERSION;
        t.ctx = this;
        t.log_ratio = &TrialPlugin::log_ratio;
        t.derivs = &TrialPlugin::derivs;
        t.kinetic_local = nullptr;
        return t;
    }

private:
    Terms load() const noexcept {
        return detail::load_terms<T...>(params_.data(), std::make_index_sequence<N>{});
    }

    // Pair of particles (i at xi, ui) and (j at xj, uj) with displacement from the boundary.
    Pair<double> make_pair(const double* xi, const double* ui, const double* xj, const double* uj,
                           std::int64_t i, std::int64_t j, std::int64_t si, std::int64_t sj,
                           std::int64_t d, std::int64_t w) const noexcept {
        Pair<double> q{};
        double s = 0.0;
        if (d == D) {
            for (int a = 0; a < D; ++a) {
                q.dr[a] = bnd_.min_image(xi[a] - xj[a], a);
                s += q.dr[a] * q.dr[a];
            }
        }
        q.r2 = s;
        if (w > 0)
            for (int a = 0; a < 3; ++a) {
                q.ui[a] = ui[a];
                q.uj[a] = uj[a];
            }
        q.i = i;
        q.j = j;
        q.si = si;
        q.sj = sj;
        q.d = d;
        return q;
    }

    static double log_ratio(void* ctx, const double* x, const double* u, const std::int64_t* species,
                            std::int64_t n, std::int64_t d, std::int64_t w, std::int64_t p,
                            const double* xp, const double* up, double*) noexcept {
        const auto& self = *static_cast<const TrialPlugin*>(ctx);
        const Terms terms = self.load();
        const std::int64_t sp = species[p];
        double total = 0.0;
        detail::each_index<N>([&](auto idx) {
            using Term = std::tuple_element_t<idx, Terms>;
            const Term& t = std::get<idx>(terms);
            if constexpr (HasOneBody<Term>)
                total += t.one_body(Bead{xp, w > 0 ? up : nullptr, p, sp, d}) -
                         t.one_body(Bead{x + p * d, w > 0 ? u + p * w : nullptr, p, sp, d});
            if constexpr (HasPair<Term>) {
                const double c2 = self.cut2_[idx];
                for (std::int64_t j = 0; j < n; ++j) {
                    if (j == p) continue;
                    const std::int64_t sj = species[j];
                    const Pair<double> qn =
                        self.make_pair(xp, up, x + j * d, u + j * w, p, j, sp, sj, d, w);
                    if (!(qn.r2 > c2)) total += t.pair(qn);
                    const Pair<double> qo = self.make_pair(x + p * d, u + p * w, x + j * d,
                                                           u + j * w, p, j, sp, sj, d, w);
                    if (!(qo.r2 > c2)) total -= t.pair(qo);
                }
            }
        });
        return total;
    }

    static void derivs(void* ctx, const double* x, const double* u, const std::int64_t* species,
                       std::int64_t n, std::int64_t d, std::int64_t w, double* grad_x,
                       double* grad_u, double* lap_x, double* lap_u) noexcept {
        const auto& self = *static_cast<const TrialPlugin*>(ctx);
        const Terms terms = self.load();
        detail::each_index<N>([&](auto idx) {
            using Term = std::tuple_element_t<idx, Terms>;
            const Term& t = std::get<idx>(terms);
            if constexpr (HasOneBody<Term>) {
                for (std::int64_t i = 0; i < n; ++i) {
                    const Laplacians l = t.one_body_derivs(
                        Bead{x + i * d, w > 0 ? u + i * w : nullptr, i, species[i], d},
                        grad_x + i * d, grad_u + i * w);
                    lap_x[i] += l.lap_x;
                    lap_u[i] += l.lap_u;
                }
            }
            if constexpr (HasPair<Term>) {
                const double c2 = self.cut2_[idx];
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = i + 1; j < n; ++j) {
                        const Pair<double> q = self.make_pair(x + i * d, u + i * w, x + j * d,
                                                              u + j * w, i, j, species[i],
                                                              species[j], d, w);
                        if (q.r2 > c2) continue;
                        double g_dr[3] = {0, 0, 0}, g_ui[3] = {0, 0, 0}, g_uj[3] = {0, 0, 0};
                        const PairLaplacians l = t.pair_derivs(q, g_dr, g_ui, g_uj);
                        for (std::int64_t a = 0; a < d; ++a) {
                            grad_x[i * d + a] += g_dr[a];
                            grad_x[j * d + a] -= g_dr[a];
                        }
                        for (std::int64_t a = 0; a < w; ++a) {
                            grad_u[i * w + a] += g_ui[a];
                            grad_u[j * w + a] += g_uj[a];
                        }
                        lap_x[i] += l.lap_dr;
                        lap_x[j] += l.lap_dr;
                        lap_u[i] += l.lap_ui;
                        lap_u[j] += l.lap_uj;
                    }
                }
            }
        });
    }

    Bnd bnd_;
    std::array<PigsTermParams, N> params_{};
    std::array<double, N> cut2_{};
};

// ====================================================================================== exports

namespace detail {

template <class T>
PigsTermInfo term_info() {
    const TermDesc d = pigs_describe(static_cast<const T*>(nullptr));  // ADL, macro-generated
    PigsTermInfo i{};
    i.name = d.name;
    i.kind = d.kind;
    i.has_one_body = HasOneBody<T> ? 1 : 0;
    i.has_pair = (HasPair<T> || HasCustom<T>) ? 1 : 0;
    i.pairwise = pairwise<T> ? 1 : 0;
    i.n_fields = d.n_fields;
    i.fields = d.fields;
    return i;
}

template <class... T>
int32_t module_terms(const PigsTermInfo** out) noexcept {
    static const PigsTermInfo infos[] = {term_info<T>()...};
    *out = infos;
    return static_cast<int32_t>(sizeof...(T));
}

// Builds a Plugin from the setup; returns 0, or 1 after writing a message to err.
template <class Plugin, class Out>
int32_t make(const PigsSetup* s, Out* out, char* err, std::int64_t err_size) noexcept {
    try {
        auto* plugin = new Plugin(*s);
        *out = plugin->term();
        return 0;
    } catch (const std::exception& e) {
        write_error(err, err_size, e.what());
    } catch (...) {
        write_error(err, err_size, "unknown error while building the plugin");
    }
    return 1;
}

}  // namespace detail
}  // namespace pigs

#define PIGS_EXPORT_COMMON_(...)                                                               \
    extern "C" {                                                                               \
    __attribute__((visibility("default"))) int32_t pigs_module_abi_version(void) {             \
        return PIGS_ABI_VERSION;                                                               \
    }                                                                                          \
    __attribute__((visibility("default"))) int32_t pigs_module_terms(                          \
        const PigsTermInfo** terms) {                                                          \
        return pigs::detail::module_terms<__VA_ARGS__>(terms);                                 \
    }                                                                                          \
    __attribute__((visibility("default"))) void pigs_free_ctx(void* ctx) {                     \
        delete static_cast<PigsModulePlugin_*>(ctx);                                           \
    }                                                                                          \
    }

#define PIGS_EXPORT_ENERGY_MODULE(D, BOUNDARY, ...)                                            \
    using PigsModulePlugin_ = pigs::EnergyPlugin<D, BOUNDARY, __VA_ARGS__>;                    \
    PIGS_EXPORT_COMMON_(__VA_ARGS__)                                                           \
    extern "C" __attribute__((visibility("default"))) int32_t pigs_make_energy(                \
        const PigsSetup* s, PigsEnergyTerm* out, char* err, int64_t err_size) {                \
        return pigs::detail::make<PigsModulePlugin_>(s, out, err, err_size);                   \
    }

#define PIGS_EXPORT_TRIAL_MODULE(D, BOUNDARY, ...)                                             \
    using PigsModulePlugin_ = pigs::TrialPlugin<D, BOUNDARY, __VA_ARGS__>;                     \
    PIGS_EXPORT_COMMON_(__VA_ARGS__)                                                           \
    extern "C" __attribute__((visibility("default"))) int32_t pigs_make_trial(                 \
        const PigsSetup* s, PigsTrialTerm* out, char* err, int64_t err_size) {                 \
        return pigs::detail::make<PigsModulePlugin_>(s, out, err, err_size);                   \
    }
