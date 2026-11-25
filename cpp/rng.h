// Random numbers from a NumPy bit generator (port of the draws the Numba kernels take from
// a numpy.random.Generator). Python-free: see py_rng.h for obtaining the bitgen_t.
#pragma once

#include <algorithm>
#include <cstdint>

#include <numpy/random/distributions.h>  // bitgen_t, random_standard_normal (libnpyrandom)

namespace pigs {

// Thin handle on a bitgen_t; copying it shares the generator state. Draws are bitwise
// identical to Generator.random() / Generator.standard_normal(), and advance the same state.
class Rng {
public:
    explicit Rng(bitgen_t* bitgen) noexcept : bitgen_(bitgen) {}

    // Uniform on [0, 1): Generator.random().
    double uniform() noexcept { return bitgen_->next_double(bitgen_->state); }

    // Standard normal: Generator.standard_normal().
    double normal() noexcept { return random_standard_normal(bitgen_); }

    // Uniform integer in 0..n-1 from one uniform; port of pigs/moves/base.py random_index
    // (the min guards against rounding up to n). Requires n >= 1.
    std::int64_t index(std::int64_t n) noexcept {
        return std::min(static_cast<std::int64_t>(uniform() * static_cast<double>(n)), n - 1);
    }

private:
    bitgen_t* bitgen_;
};

}  // namespace pigs
