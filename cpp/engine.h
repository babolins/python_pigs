// The schedule: a weighted set of moves and the sweep dispatch (port of
// MoveSchedule.build_runner in pigs/moves/schedule.py). Python-free.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "moves.h"
#include "rng.h"

namespace pigs {

class Schedule {
public:
    // `scales` (n_moves) is read at every attempt and `counts` (n_moves rows of `width`
    // int64) is incremented in place; both are owned by the caller.
    Schedule(std::vector<std::unique_ptr<Move>> moves, const std::vector<double>& weights,
             const double* scales, std::int64_t* counts, std::size_t width)
        : moves_(std::move(moves)), scales_(scales), counts_(counts), width_(width) {
        if (moves_.empty() || weights.size() != moves_.size())
            throw std::invalid_argument("moves and weights must be non-empty and of equal length");
        double total = 0.0;
        for (double w : weights) {
            if (!(w >= 0.0)) throw std::invalid_argument("weights must be >= 0");
            total += w;
            cumulative_.push_back(total);
        }
        if (!(total > 0.0)) throw std::invalid_argument("at least one weight must be nonzero");
        total_ = total;
    }

    std::size_t n_moves() const noexcept { return moves_.size(); }

    // One schedule step: pick move i with probability weights[i] / sum, then attempt it.
    void step(Rng& rng) {
        const double u = rng.uniform() * total_;
        std::size_t i = 0;
        while (i < moves_.size() - 1 && !(u < cumulative_[i])) ++i;
        attempt_one(rng, i);
    }
    void run_steps(Rng& rng, std::int64_t n) {
        for (std::int64_t k = 0; k < n; ++k) step(rng);
    }
    // n attempts of move i, without the selection draw.
    void attempt(Rng& rng, std::size_t i, std::int64_t n) {
        for (std::int64_t k = 0; k < n; ++k) attempt_one(rng, i);
    }

private:
    void attempt_one(Rng& rng, std::size_t i) {
        moves_[i]->attempt(rng, scales_[i], counts_ + i * width_);
    }

    std::vector<std::unique_ptr<Move>> moves_;
    std::vector<double> cumulative_;
    double total_ = 0.0;
    const double* scales_;
    std::int64_t* counts_;
    std::size_t width_;
};

}  // namespace pigs
