// Minimal zero-dependency C++20 unit test harness and deterministic SplitMix64 Rng for CTest.
#pragma once

#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rng.h"

namespace pigs_test {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void fail(const char* file, int line, const std::string& msg) {
    std::ostringstream os;
    os << file << ":" << line << ": " << msg;
    throw Failure(os.str());
}

inline void check_near(double got, double want, double atol, double rtol, const char* expr_got,
                       const char* expr_want, const char* file, int line) {
    const double diff = std::abs(got - want);
    const double bound = atol + rtol * std::abs(want);
    if (!(diff <= bound)) {
        std::ostringstream os;
        os.precision(17);
        os << "CHECK_CLOSE failed: " << expr_got << " = " << got << " vs " << expr_want << " = "
           << want << " (|diff| = " << diff << " > " << bound << ")";
        fail(file, line, os.str());
    }
}

// Deterministic SplitMix64 wrapped as a NumPy bitgen_t so pigs::Rng works without Python.
class TestRng {
public:
    explicit TestRng(std::uint64_t seed = 0x123456789abcdef0ULL) noexcept : state_(seed) {
        bg_.state = this;
        bg_.next_uint64 = &next_u64;
        bg_.next_uint32 = &next_u32;
        bg_.next_double = &next_dbl;
        bg_.next_raw = &next_u64;
    }

    pigs::Rng rng() noexcept { return pigs::Rng(&bg_); }
    std::uint64_t draw_count() const noexcept { return draws_; }
    double uniform() noexcept { return next_dbl(this); }
    double uniform(double lo, double hi) noexcept { return lo + (hi - lo) * uniform(); }
    double normal() noexcept { return rng().normal(); }

private:
    static std::uint64_t next_u64(void* st) noexcept {
        auto* self = static_cast<TestRng*>(st);
        ++self->draws_;
        std::uint64_t z = (self->state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    static std::uint32_t next_u32(void* st) noexcept {
        return static_cast<std::uint32_t>(next_u64(st) >> 32);
    }
    static double next_dbl(void* st) noexcept {
        return static_cast<double>(next_u64(st) >> 11) * (1.0 / 9007199254740992.0);
    }

    std::uint64_t state_;
    std::uint64_t draws_ = 0;
    bitgen_t bg_{};
};

inline int run_all() {
    int passed = 0, failed = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            ++passed;
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
    }
    std::cout << passed << " passed, " << failed << " failed\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace pigs_test

#define PIGS_TEST(name)                                                                           \
    static void pigs_test_fn_##name();                                                            \
    static ::pigs_test::Registrar pigs_test_reg_##name(#name, &pigs_test_fn_##name);              \
    static void pigs_test_fn_##name()

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) ::pigs_test::fail(__FILE__, __LINE__, "CHECK(" #cond ") failed");            \
    } while (0)

#define CHECK_CLOSE(got, want, rtol, atol)                                                        \
    ::pigs_test::check_near((got), (want), (atol), (rtol), #got, #want, __FILE__, __LINE__)

#define CHECK_THROWS(expr, ExcType)                                                               \
    do {                                                                                          \
        bool threw = false;                                                                       \
        try {                                                                                     \
            (void)(expr);                                                                         \
        } catch (const ExcType&) {                                                                \
            threw = true;                                                                         \
        }                                                                                         \
        if (!threw)                                                                               \
            ::pigs_test::fail(__FILE__, __LINE__,                                                 \
                              "Expected " #ExcType " from " #expr " but none was thrown");        \
    } while (0)

#define PIGS_TEST_MAIN()                                                                          \
    int main() { return ::pigs_test::run_all(); }
