// pigs/vmath.h (xsimd batches) against libm: ns per element and the largest error in ulp, on
// arrays of 4096 values in the ranges the physics terms use.  Prints a markdown table.
#include <pigs/vmath.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int n = 4096;

template <class F>
double best_ns(F&& f, int reps = 200) {
    double best = 1e30;
    for (int r = 0; r < 9; r++) {
        auto t0 = Clock::now();
        for (int i = 0; i < reps; i++) f();
        best = std::min(best, std::chrono::duration<double, std::nano>(Clock::now() - t0).count());
    }
    return best / reps / n;
}

double ulp_error(double got, long double ref) {
    double r = static_cast<double>(ref), ulp = std::nextafter(std::fabs(r), INFINITY) - std::fabs(r);
    return static_cast<double>(std::fabs(static_cast<long double>(got) - ref) / ulp);
}

template <class Batch1, class Scalar, class Ref>
void row(const char* name, double lo, double hi, Batch1 vec, Scalar scalar, Ref ref) {
    std::mt19937_64 gen(1);
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<double> x(n), y(n), z(n);
    for (auto& v : x) v = dist(gen);
    auto run_vec = [&] {
        for (int i = 0; i < n; i += pigs::batch_size)
            vec(pigs::Batch::load_unaligned(x.data() + i)).store_unaligned(y.data() + i);
    };
    auto run_libm = [&] {
        for (int i = 0; i < n; i++) z[i] = scalar(x[i]);
    };
    const double t_vec = best_ns(run_vec), t_libm = best_ns(run_libm);
    run_vec();
    run_libm();
    double worst_vec = 0, worst_libm = 0;
    for (int i = 0; i < n; i++) {
        long double r = ref(static_cast<long double>(x[i]));
        worst_vec = std::max(worst_vec, ulp_error(y[i], r));
        worst_libm = std::max(worst_libm, ulp_error(z[i], r));
    }
    std::printf("| %s [%g, %g] | %.2f | %.2f | %.2f | %.2f | %.2f |\n", name, lo, hi, t_vec, t_libm,
                t_libm / t_vec, worst_vec, worst_libm);
}

int main() {
    std::printf("batch of %d doubles\n\n", static_cast<int>(pigs::batch_size));
    std::printf("| function, range | xsimd ns/elem | libm ns/elem | libm / xsimd | xsimd max ulp | libm max ulp |\n");
    std::printf("|---|--:|--:|--:|--:|--:|\n");
    row("exp", -30, 5, [](pigs::Batch b) { return pigs::exp(b); }, [](double v) { return std::exp(v); },
        [](long double v) { return expl(v); });
    row("log", 1e-3, 1e3, [](pigs::Batch b) { return pigs::log(b); }, [](double v) { return std::log(v); },
        [](long double v) { return logl(v); });
    row("sqrt", 0, 100, [](pigs::Batch b) { return pigs::sqrt(b); }, [](double v) { return std::sqrt(v); },
        [](long double v) { return sqrtl(v); });
    row("erfc", 0, 1, [](pigs::Batch b) { return pigs::erfc(b); }, [](double v) { return std::erfc(v); },
        [](long double v) { return erfcl(v); });
    row("erfc", 1, 3, [](pigs::Batch b) { return pigs::erfc(b); }, [](double v) { return std::erfc(v); },
        [](long double v) { return erfcl(v); });
    row("erfc", 3, 6, [](pigs::Batch b) { return pigs::erfc(b); }, [](double v) { return std::erfc(v); },
        [](long double v) { return erfcl(v); });
}
