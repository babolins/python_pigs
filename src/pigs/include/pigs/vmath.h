// Scalar / SIMD math for physics terms: the same function names work on `double` and on SIMD
// batches of doubles (xsimd, installed with pigs: docs/developer/building.md), so a term written as
// `template <class V> V pair(const pigs::Pair<V>&)` runs on both.
//
//   exp log sqrt erfc abs min max select gather ipow
//
// Integer powers: write multiplications (or ipow<N>); never std::pow.
// Define PIGS_NO_SIMD before including pigs headers to skip xsimd (compiles faster); batched
// terms are then evaluated one partner at a time with V = double.
#pragma once

#include <cmath>
#include <cstdint>

#ifndef PIGS_NO_SIMD
#include <xsimd/xsimd.hpp>
#endif

namespace pigs {

// The integer type that indexes a V: int64 for double, an int64 batch for a SIMD batch.
template <class V>
struct IndexOf {
    using type = std::int64_t;
};
template <class V>
using Index = typename IndexOf<V>::type;

inline double exp(double x) { return std::exp(x); }
inline double log(double x) { return std::log(x); }
inline double sqrt(double x) { return std::sqrt(x); }
inline double erfc(double x) { return std::erfc(x); }
inline double abs(double x) { return std::fabs(x); }
inline double min(double a, double b) { return b < a ? b : a; }
inline double max(double a, double b) { return a < b ? b : a; }
inline double select(bool c, double a, double b) { return c ? a : b; }
inline double gather(const double* ptr, std::int64_t i) { return ptr[i]; }

#ifndef PIGS_NO_SIMD
using Batch = xsimd::batch<double>;
inline constexpr std::int64_t batch_size = static_cast<std::int64_t>(Batch::size);

template <class A>
struct IndexOf<xsimd::batch<double, A>> {
    using type = xsimd::batch<std::int64_t, A>;
};

template <class A>
xsimd::batch<double, A> exp(const xsimd::batch<double, A>& x) { return xsimd::exp(x); }
template <class A>
xsimd::batch<double, A> log(const xsimd::batch<double, A>& x) { return xsimd::log(x); }
template <class A>
xsimd::batch<double, A> sqrt(const xsimd::batch<double, A>& x) { return xsimd::sqrt(x); }
// erfc is std::erfc on each lane: xsimd::erfc is up to 3.4e4 ulp off on [1, 3] (30 ulp on [0, 1]),
// libm's is within 2.5 ulp. exp, log and sqrt stay xsimd (under 1 ulp).
template <class A>
xsimd::batch<double, A> erfc(const xsimd::batch<double, A>& x) {
    alignas(A::alignment()) double v[xsimd::batch<double, A>::size];
    x.store_aligned(v);
    for (double& e : v) e = std::erfc(e);
    return xsimd::batch<double, A>::load_aligned(v);
}
template <class A>
xsimd::batch<double, A> abs(const xsimd::batch<double, A>& x) { return xsimd::abs(x); }
template <class A>
xsimd::batch<double, A> min(const xsimd::batch<double, A>& a, const xsimd::batch<double, A>& b) {
    return xsimd::select(b < a, b, a);
}
template <class A>
xsimd::batch<double, A> min(const xsimd::batch<double, A>& a, double b) {
    return min(a, xsimd::batch<double, A>(b));
}
template <class A>
xsimd::batch<double, A> max(const xsimd::batch<double, A>& a, const xsimd::batch<double, A>& b) {
    return xsimd::select(a < b, b, a);
}
template <class A>
xsimd::batch<double, A> max(const xsimd::batch<double, A>& a, double b) {
    return max(a, xsimd::batch<double, A>(b));
}
template <class A>
xsimd::batch<double, A> select(const xsimd::batch_bool<double, A>& c,
                               const xsimd::batch<double, A>& a,
                               const xsimd::batch<double, A>& b) {
    return xsimd::select(c, a, b);
}
template <class A>
xsimd::batch<double, A> select(const xsimd::batch_bool<double, A>& c, double a,
                               const xsimd::batch<double, A>& b) {
    return xsimd::select(c, xsimd::batch<double, A>(a), b);
}
template <class A>
xsimd::batch<double, A> select(const xsimd::batch_bool<double, A>& c,
                               const xsimd::batch<double, A>& a, double b) {
    return xsimd::select(c, a, xsimd::batch<double, A>(b));
}
template <class A>
xsimd::batch<double, A> gather(const double* ptr, const xsimd::batch<std::int64_t, A>& i) {
    return xsimd::batch<double, A>::gather(ptr, i);
}
#endif

// x^N for a small positive integer N, by multiplication.
template <int N, class V>
V ipow(const V& x) {
    static_assert(N >= 1, "ipow needs N >= 1");
    if constexpr (N == 1) {
        return x;
    } else {
        const V h = ipow<N / 2>(x);
        if constexpr (N % 2 == 0)
            return h * h;
        else
            return h * h * x;
    }
}

}  // namespace pigs
