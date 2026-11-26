// Monte Carlo moves: ports of pigs/moves/{single_bead,bisection,rigid}.py (their docstrings
// are the contract: same random draws in the same order, same counters, same energy / trial /
// action calls; a rejected attempt changes neither the path nor the cache). Header-only and
// Python-free.
//
// Each move is a class template over the DOF type and the action type, behind the small
// virtual interface `Move::attempt` (one virtual call per attempt). The coordinate array a
// move acts on is x for a translation DOF and u for the linear rotor (DofTraits).
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

#include "action.h"
#include "energy.h"
#include "linear_rotor.h"
#include "rng.h"
#include "translation.h"
#include "trial.h"

namespace pigs {

// Column layout of a move's int64 counter row (pigs/moves/base.py).
inline constexpr int kAttempts = 0;
inline constexpr int kAccepts = 1;
inline constexpr int kNegativeWeights = 2;
inline constexpr int kCoarseDominated = 3;
inline constexpr int kStages = 4;

enum class MoveKind { single_bead, bisection, rigid };

template <class Dof>
struct DofTraits;
template <int D, class Boundary>
struct DofTraits<TranslationDOF<D, Boundary>> {
    static constexpr int width = D;
    static constexpr bool is_x = true;
};
template <>
struct DofTraits<LinearRotorDOF> {
    static constexpr int width = 3;
    static constexpr bool is_x = false;
};

// The path, the energy cache and the scratch shared by every move of an engine (moves run one
// after another, so they share the scratch; nothing allocates per attempt). The arrays are
// referenced, not owned: x (M, N, d), u (M, N, w), species (N), v_slice (M).
struct State {
    double* x;
    double* u;
    const std::int64_t* species;
    double* v_slice;
    std::int64_t M, N, d, w;
    Energy* energy;
    Trial trial;

    // Scratch (layout of pigs.moves.base.MoveScratch).
    std::vector<double> v_new, pair_out, x_new, u_new, x_path, u_path, pair_rows, dv, transform;
    std::array<double, PIGS_WORK_SIZE> work{};

    State(double* x_, double* u_, const std::int64_t* species_, double* v_slice_, std::int64_t m,
          std::int64_t n, std::int64_t d_, std::int64_t w_, Energy* energy_, const Trial& trial_)
        : x(x_), u(u_), species(species_), v_slice(v_slice_), M(m), N(n), d(d_), w(w_),
          energy(energy_), trial(trial_) {
        const auto sz = [](std::int64_t k) { return static_cast<std::size_t>(k > 0 ? k : 1); };
        v_new.resize(sz(m));
        pair_out.resize(sz(n));
        x_new.resize(sz(d_));
        u_new.resize(sz(w_));
        x_path.resize(sz(m * d_));
        u_path.resize(sz(m * w_));
        pair_rows.resize(sz(m * n));
        dv.resize(sz(m));
        transform.resize(9);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

class Move {
public:
    virtual ~Move() = default;
    // One attempt; increments the counter row `counts`.
    virtual void attempt(Rng& rng, double scale, std::int64_t* counts) = 0;
};

namespace moves_detail {

template <class Dof, class Action>
class Common : public Move {
protected:
    static constexpr int W = DofTraits<Dof>::width;
    static constexpr bool X = DofTraits<Dof>::is_x;

    Common(const Dof& dof, const Action& action, State& st) : dof_(dof), action_(action), st_(st) {}

    // The coordinate array this move acts on, and its proposal scratch (M, W).
    double* coord() const { return X ? st_.x : st_.u; }
    double* path_scratch() { return X ? st_.x_path.data() : st_.u_path.data(); }
    double* x_slice(std::int64_t s) const { return st_.x + s * st_.N * st_.d; }
    double* u_slice(std::int64_t s) const { return st_.u + s * st_.N * st_.w; }

    // (xp, up) of particle p at slice s with the moved coordinate replaced by v.
    void split(const double* v, std::int64_t s, std::int64_t p, const double*& xp,
               const double*& up) const {
        if constexpr (X) {
            xp = v;
            up = st_.u + (s * st_.N + p) * st_.w;
        } else {
            xp = st_.x + (s * st_.N + p) * st_.d;
            up = v;
        }
    }

    double delta(const double* v, std::int64_t s, std::int64_t p, double* pair_out) {
        const double *xp, *up;
        split(v, s, p, xp, up);
        return st_.energy->delta(x_slice(s), u_slice(s), s, p, xp, up, st_.species, pair_out,
                                 st_.work.data());
    }
    void commit(const double* v, std::int64_t s, std::int64_t p, double dv, double* pair_out) {
        const double *xp, *up;
        split(v, s, p, xp, up);
        st_.energy->commit(x_slice(s), u_slice(s), s, p, xp, up, st_.species, dv, pair_out,
                           st_.work.data());
    }
    double trial_ratio(const double* v, std::int64_t s, std::int64_t p) {
        const double *xp, *up;
        split(v, s, p, xp, up);
        return st_.trial.log_ratio(x_slice(s), u_slice(s), st_.species, st_.N, st_.d, st_.w, p, xp,
                                   up, st_.work.data());
    }

    const Dof& dof_;
    const Action& action_;
    State& st_;
};

}  // namespace moves_detail

// pigs/moves/single_bead.py
template <class Dof, class Action>
class SingleBead final : public moves_detail::Common<Dof, Action> {
    using B = moves_detail::Common<Dof, Action>;
    using B::W;
    using B::X;

public:
    SingleBead(const Dof& dof, const Action& action, State& st) : B(dof, action, st) {}

    void attempt(Rng& rng, double scale, std::int64_t* counts) override {
        State& st = this->st_;
        const Dof& dof = this->dof_;
        const std::int64_t M = st.M, N = st.N;
        counts[kAttempts] += 1;
        const std::int64_t p = rng.index(N);
        const std::int64_t s = rng.index(M);
        const double* c = this->coord();
        const auto at = [&](std::int64_t t) { return c + (t * N + p) * W; };
        double* nw = X ? st.x_new.data() : st.u_new.data();
        dof.sample_near(at(s), scale * dof.bridge_sigma(p, 0), rng, nw);

        double log_a = 0.0;
        if (s > 0) log_a += dof.log_link(at(s - 1), nw, p, 0) - dof.log_link(at(s - 1), at(s), p, 0);
        if (s < M - 1)
            log_a += dof.log_link(nw, at(s + 1), p, 0) - dof.log_link(at(s), at(s + 1), p, 0);

        const double dv = this->delta(nw, s, p, st.pair_out.data());
        st.v_new[s] = st.v_slice[s] + dv;
        const LogWeight lw = this->action_.log_ratio_full(st.v_slice, st.v_new.data(), s, s);
        if (!lw.ok) {
            counts[kNegativeWeights] += 1;
            return;
        }
        log_a += lw.value;
        if (s == 0 || s == M - 1) log_a += this->trial_ratio(nw, s, p);

        if (std::log(rng.uniform()) < log_a) {
            this->commit(nw, s, p, dv, st.pair_out.data());
            counts[kAccepts] += 1;
            if (this->action_.coarse_dominated(st.v_slice, st.v_new.data(), s, s))
                counts[kCoarseDominated] += 1;
        }
    }
};

// pigs/moves/bisection.py
template <class Dof, class Action>
class Bisection final : public moves_detail::Common<Dof, Action> {
    using B = moves_detail::Common<Dof, Action>;
    using B::W;

public:
    Bisection(const Dof& dof, const Action& action, State& st, int levels)
        : B(dof, action, st), levels_(levels), n_(std::int64_t{1} << levels) {
        if (levels < 1 || st.M - n_ < 1)
            throw std::invalid_argument("bisection needs levels >= 1 and n_slices - 1 >= 2**levels");
    }

    void attempt(Rng& rng, double scale, std::int64_t* counts) override {
        State& st = this->st_;
        const Dof& dof = this->dof_;
        const Action& action = this->action_;
        const std::int64_t M = st.M, N = st.N, last = M - 1;
        const std::int64_t at_stage = kStages;
        const std::int64_t accepted_at = kStages + levels_ + 1;
        double* v_new = st.v_new.data();
        const double* v_slice = st.v_slice;
        double* y = this->path_scratch();
        const double* c = this->coord();

        counts[kAttempts] += 1;
        const std::int64_t p = rng.index(N);
        const std::int64_t s0 = rng.index(M - n_);
        const std::int64_t s1 = s0 + n_;
        const auto old = [&](std::int64_t t) { return c + (t * N + p) * W; };
        const auto ys = [&](std::int64_t t) { return y + t * W; };
        for (int a = 0; a < W; ++a) {
            ys(s0)[a] = old(s0)[a];
            ys(s1)[a] = old(s1)[a];
        }
        const bool moves_start = s0 == 0;
        const bool moves_end = s1 == last;

        // Stage 0: the ends of the path that lie in the segment.
        double prev = 0.0;
        v_new[s0] = v_slice[s0];
        v_new[s1] = v_slice[s1];
        if (moves_start || moves_end) {
            counts[at_stage] += 1;
            const double sig0 = scale * dof.link_sigma(p, levels_);
            if (moves_start) dof.sample_near(old(s1), sig0, rng, ys(0));
            if (moves_end) dof.sample_near(ys(s0), sig0, rng, ys(last));
            double log_a = dof.log_link(ys(s0), ys(s1), p, levels_) -
                           dof.log_link(old(s0), old(s1), p, levels_);
            if (moves_start) {
                log_a += dof.log_near_density(old(0), ys(s1), sig0);
                log_a -= dof.log_near_density(ys(0), old(s1), sig0);
                log_a += this->trial_ratio(ys(0), 0, p);
                new_slice_energy(0, p);
            }
            if (moves_end) {
                log_a += dof.log_near_density(old(last), old(s0), sig0);
                log_a -= dof.log_near_density(ys(last), ys(s0), sig0);
                log_a += this->trial_ratio(ys(last), last, p);
                new_slice_energy(last, p);
            }
            prev = action.log_ratio_coarse(v_slice, v_new, s0, s1, levels_);
            log_a += prev;
            if (!(std::log(rng.uniform()) < log_a)) return;
            counts[accepted_at] += 1;
        }

        // Stages 1..L: midpoints of segments of 2h links, h = 2**(L - stage).
        for (int stage = 1; stage <= levels_; ++stage) {
            counts[at_stage + stage] += 1;
            const int k = levels_ - stage;
            const std::int64_t h = std::int64_t{1} << k;
            const double sig = scale * dof.bridge_sigma(p, k);
            double log_a = 0.0;
            for (std::int64_t s = s0 + h; s < s1; s += 2 * h)
                dof.sample_bridge(ys(s - h), ys(s + h), sig, rng, ys(s));
            for (std::int64_t s = s0 + h; s < s1; s += 2 * h) {
                log_a += free_part(y, s, h, k, p) - free_part(c, s, h, k, p, true);
                log_a += dof.log_bridge_density(old(s), old(s - h), old(s + h), sig);
                log_a -= dof.log_bridge_density(ys(s), ys(s - h), ys(s + h), sig);
                new_slice_energy(s, p);
            }
            if (stage < levels_) {
                const double cur = action.log_ratio_coarse(v_slice, v_new, s0, s1, k);
                log_a += cur - prev;
                prev = cur;
            } else {
                const LogWeight lw = action.log_ratio_full(v_slice, v_new, s0, s1);
                if (!lw.ok) {
                    counts[kNegativeWeights] += 1;
                    return;
                }
                log_a += lw.value - prev;
            }
            if (!(std::log(rng.uniform()) < log_a)) return;
            counts[accepted_at + stage] += 1;
        }

        // Every stage accepted: the proposal is final (v_slice is still the old energies).
        if (action.coarse_dominated(v_slice, v_new, s0, s1)) counts[kCoarseDominated] += 1;
        for (std::int64_t s = s0; s <= s1; ++s) {
            if ((s0 < s && s < s1) || (s == 0 && moves_start) || (s == last && moves_end))
                this->commit(ys(s), s, p, st.dv[s], st.pair_rows.data() + s * N);
        }
        counts[kAccepts] += 1;
    }

private:
    // dv[s], pair_rows[s] and v_new[s] for particle p moved to y[s].
    void new_slice_energy(std::int64_t s, std::int64_t p) {
        State& st = this->st_;
        const double dv = this->delta(this->path_scratch() + s * W, s, p,
                                      st.pair_rows.data() + s * st.N);
        st.dv[s] = dv;
        st.v_new[s] = st.v_slice[s] + dv;
    }

    // Free-propagator weight of the links around midpoint s over its coarse link. `z` is the
    // proposed path of the particle (row stride W) or, with `full`, the whole coordinate array.
    double free_part(const double* z, std::int64_t s, std::int64_t h, int k, std::int64_t p,
                     bool full = false) const {
        const Dof& dof = this->dof_;
        const std::int64_t stride = full ? this->st_.N * W : W;
        const double* base = full ? z + p * W : z;
        const double* a = base + (s - h) * stride;
        const double* m = base + s * stride;
        const double* b = base + (s + h) * stride;
        return dof.log_link(a, m, p, k) + dof.log_link(m, b, p, k) - dof.log_link(a, b, p, k + 1);
    }

    int levels_;
    std::int64_t n_;
};

// pigs/moves/rigid.py
template <class Dof, class Action>
class Rigid final : public moves_detail::Common<Dof, Action> {
    using B = moves_detail::Common<Dof, Action>;
    using B::W;

public:
    Rigid(const Dof& dof, const Action& action, State& st) : B(dof, action, st) {}

    void attempt(Rng& rng, double scale, std::int64_t* counts) override {
        State& st = this->st_;
        const Dof& dof = this->dof_;
        const std::int64_t M = st.M, N = st.N, last = M - 1;
        double* y = this->path_scratch();
        const double* c = this->coord();
        double* transform = st.transform.data();

        counts[kAttempts] += 1;
        const std::int64_t p = rng.index(N);
        dof.sample_rigid(scale, rng, transform);

        for (std::int64_t s = 0; s < M; ++s) {
            dof.apply_rigid(transform, c + (s * N + p) * W, y + s * W);
            st.dv[s] = this->delta(y + s * W, s, p, st.pair_rows.data() + s * N);
            st.v_new[s] = st.v_slice[s] + st.dv[s];
        }
        const LogWeight lw = this->action_.log_ratio_full(st.v_slice, st.v_new.data(), 0, last);
        if (!lw.ok) {
            counts[kNegativeWeights] += 1;
            return;
        }
        double log_a = lw.value;
        log_a += this->trial_ratio(y, 0, p);
        log_a += this->trial_ratio(y + last * W, last, p);

        if (std::log(rng.uniform()) < log_a) {
            for (std::int64_t s = 0; s < M; ++s)
                this->commit(y + s * W, s, p, st.dv[s], st.pair_rows.data() + s * N);
            counts[kAccepts] += 1;
            if (this->action_.coarse_dominated(st.v_slice, st.v_new.data(), 0, last))
                counts[kCoarseDominated] += 1;
        }
    }
};

// Number of counter columns a move of this kind needs.
inline std::int64_t counter_width(MoveKind kind, int levels) {
    return kind == MoveKind::bisection ? kStages + 2 * (levels + 1) : kStages;
}

using ActionRef = std::variant<const PrimitiveAction*, const ExtrapolatedAction*>;

// Instantiates a move of `kind` for this DOF and action. The DOF and the action must outlive
// the move (the move holds references).
template <class Dof>
std::unique_ptr<Move> make_move(MoveKind kind, int levels, const Dof& dof, ActionRef action,
                                State& st) {
    const std::int64_t needed = kind == MoveKind::bisection ? levels + 1 : 1;
    if (static_cast<std::int64_t>(dof.n_levels()) < needed ||
        static_cast<std::int64_t>(dof.n_particles()) != st.N)
        throw std::invalid_argument(
            "the DOF tables must have one row per particle and a column per level used");
    return std::visit(
        [&](const auto* a) -> std::unique_ptr<Move> {
            using A = std::remove_cv_t<std::remove_pointer_t<decltype(a)>>;
            switch (kind) {
                case MoveKind::single_bead: return std::make_unique<SingleBead<Dof, A>>(dof, *a, st);
                case MoveKind::bisection:
                    return std::make_unique<Bisection<Dof, A>>(dof, *a, st, levels);
                default: return std::make_unique<Rigid<Dof, A>>(dof, *a, st);
            }
        },
        action);
}

}  // namespace pigs
