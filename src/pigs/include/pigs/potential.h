// The public C++ term API: what a user writes (see docs "Writing terms in C++") and what the
// plugin machinery in pigs/plugin.h needs from it. Header-only.
//
// A term is a struct; its fields are its parameters (double, or pigs::Array), registered with
// a macro, for example
//
//   struct LennardJones {
//       double eps, sigma;
//       template <class V>                       // batched pair: V = double or a SIMD batch
//       V pair(const pigs::Pair<V>& q) const {
//           const V s2 = sigma * sigma / q.r2, s6 = s2 * s2 * s2;
//           return 4.0 * eps * (s6 * s6 - s6);
//       }
//   };
//   PIGS_POTENTIAL(LennardJones, eps, sigma)
//
// A potential term may define `double one_body(const pigs::Bead&) const` and one pair form:
// batched (`template <class V> V pair(const pigs::Pair<V>&) const`) or scalar
// (`double pair(const pigs::Pair<double>&) const`). A many-body potential is a
// PIGS_CUSTOM_POTENTIAL with particle_energy / slice_energy (see below).
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "abi.h"
#include "vmath.h"

namespace pigs {

// One particle: position x (d,), orientation u (3 components; nullptr if the system has none),
// its index p and species.
struct Bead {
    const double* x;
    const double* u;
    std::int64_t p, species, d;
};

// A pair (i, j), evaluated with V = double or a batch of V's lanes (each lane a different
// partner j). `dr` = x_i - x_j (3 components of type V; components >= d are 0): the minimum
// image for ordinary terms, the raw difference for terms of IncludedImages<T>. r2 = |dr|^2.
// ui, uj: orientations (3 components, 0 without a rotational DOF). i, si: the moving particle
// and its species; j, sj: the partner(s) and species (Index<V>); d: spatial dimensions.
template <class V>
struct Pair {
    V dr[3];
    V r2;
    V ui[3], uj[3];
    std::int64_t i, si;
    Index<V> j, sj;
    std::int64_t d;  // number of spatial dimensions (dr has d meaningful components)
};

// A live float64 array of runtime shape (row-major), e.g. a species table: `pigs::Array
// table;` then table(si, sj). `data` and `shape` are the caller's parameter, read at every call;
// operator() takes one index per dimension (it needs shape[1..] only). A field of type
// pigs::Array has no declared number of dimensions (PigsField.ndim = -1); pigs::ArrayN<K> does.
struct Array {
    const double* data = nullptr;
    const std::int64_t* shape = nullptr;

    template <class... I>
    const double& operator()(I... idx) const noexcept {
        const std::int64_t ix[sizeof...(I)] = {static_cast<std::int64_t>(idx)...};
        std::int64_t off = 0;
        for (std::size_t k = 0; k < sizeof...(I); ++k) off = (k == 0 ? 0 : off * shape[k]) + ix[k];
        return data[off];
    }
};
template <int K>
struct ArrayN : Array {};

// A whole slice, for many-body potentials. box[a] is the periodic length of dimension a, or
// +inf if it is open.
struct Slice {
    const double* x;  // (n, d)
    const double* u;  // (n, w)
    const std::int64_t* species;
    std::int64_t n, d, w;
    const double* box;

    // out[a] = minimum image of xi[a] - xj[a]; out may alias an input.
    void displacement(const double* xi, const double* xj, double* out) const noexcept {
        for (std::int64_t a = 0; a < d; ++a) {
            double dd = xi[a] - xj[a];
            if (std::isfinite(box[a])) dd -= box[a] * std::nearbyint(dd / box[a]);
            out[a] = dd;
        }
    }
};

// ---- Detecting a term's form ---------------------------------------------------------------

template <class T>
concept HasOneBody = requires(const T& t, const Bead& b) {
    { t.one_body(b) } -> std::convertible_to<double>;
};
template <class T>
concept HasBatchedPair = requires(const T& t, const Pair<double>& q) {
    { t.template pair<double>(q) } -> std::convertible_to<double>;
};
template <class T>
concept HasScalarPair = !HasBatchedPair<T> && requires(const T& t, const Pair<double>& q) {
    { t.pair(q) } -> std::convertible_to<double>;
};
template <class T>
concept HasPair = HasBatchedPair<T> || HasScalarPair<T>;
template <class T>
concept HasCustom = requires(const T& t, const Slice& s, const double* xp, double* out) {
    { t.particle_energy(s, std::int64_t{}, xp, xp, out) } -> std::convertible_to<double>;
    { t.slice_energy(s, out) } -> std::convertible_to<double>;
};

// ---- Flags the Python side sets per term, by wrapping it in the export macro ----------------

// Pair displacement is the raw x_i - x_j (the term sums its own images), as images="included".
template <class T>
struct IncludedImages : T {};
// A many-body potential whose pair_out entries are not the per-particle energy changes
// (pairwise=False): only the "none" cache strategy applies.
template <class T>
struct NotPairwise : T {};

template <class T>
inline constexpr bool included_images = false;
template <class T>
inline constexpr bool included_images<IncludedImages<T>> = true;
template <class T>
inline constexpr bool included_images<NotPairwise<T>> = included_images<T>;
template <class T>
inline constexpr bool pairwise = true;
template <class T>
inline constexpr bool pairwise<NotPairwise<T>> = false;
template <class T>
inline constexpr bool pairwise<IncludedImages<T>> = pairwise<T>;

// ---- Registration ----------------------------------------------------------------------------

template <class F>
inline constexpr int field_ndim = 0;  // double
template <>
inline constexpr int field_ndim<Array> = -1;
template <int K>
inline constexpr int field_ndim<ArrayN<K>> = K;

inline void load_field(double& f, const PigsTermParams& p, std::size_t k) noexcept {
    f = p.data[k][0];
}
inline void load_field(Array& f, const PigsTermParams& p, std::size_t k) noexcept {
    f.data = p.data[k];
    f.shape = p.shape[k];
}

// What the macros record about a term (the flags and counts are computed by pigs/plugin.h).
struct TermDesc {
    const char* name;
    std::int32_t kind;
    const PigsField* fields;
    std::int32_t n_fields;
};

}  // namespace pigs

// ---- Macros ------------------------------------------------------------------------------------

#define PIGS_NARGS_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, N, ...) N
#define PIGS_NARGS(...) \
    PIGS_NARGS_(__VA_ARGS__ __VA_OPT__(, ) 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define PIGS_CAT_(a, b) a##b
#define PIGS_CAT(a, b) PIGS_CAT_(a, b)
#define PIGS_EACH_1(M, c, a) M(c, a)
#define PIGS_EACH_2(M, c, a, ...) M(c, a) PIGS_EACH_1(M, c, __VA_ARGS__)
#define PIGS_EACH_3(M, c, a, ...) M(c, a) PIGS_EACH_2(M, c, __VA_ARGS__)
#define PIGS_EACH_4(M, c, a, ...) M(c, a) PIGS_EACH_3(M, c, __VA_ARGS__)
#define PIGS_EACH_5(M, c, a, ...) M(c, a) PIGS_EACH_4(M, c, __VA_ARGS__)
#define PIGS_EACH_6(M, c, a, ...) M(c, a) PIGS_EACH_5(M, c, __VA_ARGS__)
#define PIGS_EACH_7(M, c, a, ...) M(c, a) PIGS_EACH_6(M, c, __VA_ARGS__)
#define PIGS_EACH_8(M, c, a, ...) M(c, a) PIGS_EACH_7(M, c, __VA_ARGS__)
#define PIGS_EACH_9(M, c, a, ...) M(c, a) PIGS_EACH_8(M, c, __VA_ARGS__)
#define PIGS_EACH_10(M, c, a, ...) M(c, a) PIGS_EACH_9(M, c, __VA_ARGS__)
#define PIGS_EACH_11(M, c, a, ...) M(c, a) PIGS_EACH_10(M, c, __VA_ARGS__)
#define PIGS_EACH_12(M, c, a, ...) M(c, a) PIGS_EACH_11(M, c, __VA_ARGS__)
#define PIGS_EACH_13(M, c, a, ...) M(c, a) PIGS_EACH_12(M, c, __VA_ARGS__)
#define PIGS_EACH_14(M, c, a, ...) M(c, a) PIGS_EACH_13(M, c, __VA_ARGS__)
#define PIGS_EACH_15(M, c, a, ...) M(c, a) PIGS_EACH_14(M, c, __VA_ARGS__)
#define PIGS_EACH_16(M, c, a, ...) M(c, a) PIGS_EACH_15(M, c, __VA_ARGS__)
// PIGS_EACH(M, c, f1, f2, ...) -> M(c, f1) M(c, f2) ...  (up to 16 fields)
#define PIGS_EACH(M, c, ...) \
    __VA_OPT__(PIGS_CAT(PIGS_EACH_, PIGS_NARGS(__VA_ARGS__))(M, c, __VA_ARGS__))

#define PIGS_LOAD_FIELD_(Name, f) pigs::load_field(t.f, p, k++);
#define PIGS_FIELD_DESC_(Name, f) {#f, pigs::field_ndim<decltype(Name::f)>},

// Defined in the term's namespace and found by argument-dependent lookup.
#define PIGS_TERM_(KIND, Name, ...)                                                          \
    inline void pigs_load(Name& t, const PigsTermParams& p) noexcept {                       \
        [[maybe_unused]] std::size_t k = 0;                                                  \
        PIGS_EACH(PIGS_LOAD_FIELD_, Name, __VA_ARGS__)                                       \
    }                                                                                        \
    inline pigs::TermDesc pigs_describe(const Name*) {                                       \
        static const PigsField fields[] = {PIGS_EACH(PIGS_FIELD_DESC_, Name, __VA_ARGS__){   \
            nullptr, 0}};                                                                    \
        return {#Name, KIND, fields,                                                         \
                static_cast<std::int32_t>(sizeof(fields) / sizeof(fields[0]) - 1)};          \
    }

// Register a potential term and its fields (the parameters, in declaration order).
#define PIGS_POTENTIAL(Name, ...) PIGS_TERM_(PIGS_POTENTIAL_TERM, Name, __VA_ARGS__)
// Register a many-body potential: members
//   double particle_energy(const pigs::Slice&, int64_t p, const double* xp, const double* up,
//                          double* pair_out) const
//   double slice_energy(const pigs::Slice&, double* e_out) const
// with the semantics of PigsEnergyTerm in pigs/abi.h.
#define PIGS_CUSTOM_POTENTIAL(Name, ...) PIGS_TERM_(PIGS_CUSTOM_POTENTIAL, Name, __VA_ARGS__)
