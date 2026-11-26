// pigs._core.Engine: the sweep engine (moves, schedule, path updates) over components built
// through the test bindings (DOFs, action, Energy, Trial). The Engine uses the C++ instances of
// those bound objects directly and keeps them, and every array it was given, alive.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bindings.h"
#include "engine.h"
#include "py_energy.h"
#include "py_rng.h"
#include "py_translation.h"
#include "py_trial.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {

namespace {

template <class T>
using Arr = nb::ndarray<T, nb::c_contig, nb::device::cpu>;
// Path arrays: C-contiguity is checked by hand because NumPy's strides of an empty array
// (a path without orientations has u of shape (M, N, 0)) do not satisfy nanobind's check.
using Path3 = nb::ndarray<double, nb::device::cpu>;

void require_c_contiguous(const Path3& a, const char* name) {
    std::int64_t expected = 1;
    for (std::size_t i = a.ndim(); i-- > 0;) {
        if (a.shape(i) != 1 && a.stride(i) != expected)
            throw nb::value_error((std::string(name) + " must be C-contiguous").c_str());
        expected *= static_cast<std::int64_t>(a.shape(i));
    }
}

using Np4 = nb::ndarray<nb::numpy, double, nb::ndim<4>>;

void expect(const auto& a, std::initializer_list<std::int64_t> shape, const char* name) {
    bool ok = a.ndim() == shape.size();
    std::size_t k = 0;
    for (std::int64_t s : shape) {
        if (!ok) break;
        ok = static_cast<std::int64_t>(a.shape(k++)) == s;
    }
    if (!ok) throw nb::value_error((std::string(name) + " has the wrong shape").c_str());
}

class PyEngine {
public:
    PyEngine(Path3 x, Path3 u, Arr<const std::int64_t> species, Arr<const double> lam,
             Arr<const double> B, nb::object translation, nb::object rotation, nb::object action,
             nb::object energy, nb::object trial, const nb::list& moves,
             Arr<const double> weights, Arr<double> scales, Arr<std::int64_t> counts)
        : x_(x), u_(u), species_(species), lam_(lam), B_(B), weights_(weights), scales_(scales), counts_(counts),
          translation_(std::move(translation)), rotation_(std::move(rotation)),
          action_(std::move(action)), energy_obj_(std::move(energy)), trial_obj_(std::move(trial)) {
        if (x.ndim() != 3 || u.ndim() != 3) throw nb::value_error("x and u must be 3-D");
        if (x.size() != 0) require_c_contiguous(x, "x");
        if (u.size() != 0) require_c_contiguous(u, "u");
        M_ = static_cast<std::int64_t>(x.shape(0));
        N_ = static_cast<std::int64_t>(x.shape(1));
        d_ = static_cast<std::int64_t>(x.shape(2));
        w_ = static_cast<std::int64_t>(u.shape(2));
        expect(u, {M_, N_, w_}, "u");
        expect(species, {N_}, "species");
        expect(lam, {N_}, "lam");
        expect(B, {N_}, "B");
        if (w_ != 0 && w_ != 3) throw nb::value_error("u must have 0 or 3 components");
        if (M_ < 1 || N_ < 1) throw nb::value_error("x must have at least one slice and particle");

        const bool has_t = !translation_.is_none(), has_r = !rotation_.is_none();
        if (has_t) {
            if (!nb::isinstance<PyTranslationDOF>(translation_))
                throw nb::type_error("translation must be a testing.TranslationDOF or None");
            t_ = nb::cast<PyTranslationDOF*>(translation_);
            if (static_cast<std::int64_t>(t_->d()) != d_)
                throw nb::value_error("x.shape[2] must equal the ndim of the translation DOF");
        } else if (d_ != 0) {
            throw nb::value_error("x.shape[2] must be 0 without a translation DOF");
        }
        if (has_r) {
            if (!nb::isinstance<LinearRotorDOF>(rotation_))
                throw nb::type_error("rotation must be a testing.LinearRotorDOF or None");
            r_ = nb::cast<LinearRotorDOF*>(rotation_);
            if (w_ != 3) throw nb::value_error("u.shape[2] must be 3 with a rotation DOF");
        } else if (w_ != 0) {
            throw nb::value_error("u.shape[2] must be 0 without a rotation DOF");
        }

        std::int64_t action_slices;
        if (nb::isinstance<PrimitiveAction>(action_)) {
            auto* a = nb::cast<PrimitiveAction*>(action_);
            action_ref_ = a;
            action_slices = a->n_slices();
        } else if (nb::isinstance<ExtrapolatedAction>(action_)) {
            auto* a = nb::cast<ExtrapolatedAction*>(action_);
            action_ref_ = a;
            action_slices = a->n_slices();
        } else {
            throw nb::type_error("action must be a testing.PrimitiveAction or ExtrapolatedAction");
        }
        if (action_slices != M_) throw nb::value_error("the action's n_slices must equal M");

        if (!nb::isinstance<PyEnergy>(energy_obj_))
            throw nb::type_error("energy must be a testing.Energy");
        auto* e = nb::cast<PyEnergy*>(energy_obj_);
        if (e->n_slices() != M_ || e->n_particles() != N_)
            throw nb::value_error("the energy cache does not match the path (M, N)");
        energy_ = e->build(d_, w_);
        if (nb::isinstance<nb::list>(trial_obj_))  // a list of trial plugins
            trial_obj_ = nb::type<PyTrial>()(trial_obj_);
        if (!nb::isinstance<PyTrial>(trial_obj_))
            throw nb::type_error("trial must be a testing.Trial");
        auto* tr = nb::cast<PyTrial*>(trial_obj_);
        state_ = std::make_unique<State>(x_.data(), u_.data(), species_.data(), e->v_slice_data(),
                                         M_, N_, d_, w_, energy_.get(), tr->trial());

        const std::size_t n_moves = moves.size();
        if (n_moves == 0) throw nb::value_error("at least one move is needed");
        expect(weights, {static_cast<std::int64_t>(n_moves)}, "weights");
        expect(scales, {static_cast<std::int64_t>(n_moves)}, "scales");
        if (counts.ndim() != 2 || counts.shape(0) != n_moves)
            throw nb::value_error("counts must have shape (n_moves, width)");
        const std::size_t width = counts.shape(1);

        std::vector<std::unique_ptr<Move>> built;
        for (nb::handle h : moves) {
            if (!nb::isinstance<nb::tuple>(h) || nb::len(h) != 3)
                throw nb::value_error("each move must be a (kind, dof, levels) tuple");
            nb::tuple t = nb::borrow<nb::tuple>(h);
            const auto kind_name = nb::cast<std::string>(t[0]);
            const auto dof_name = nb::cast<std::string>(t[1]);
            const int levels = nb::cast<int>(t[2]);
            MoveKind kind;
            if (kind_name == "single_bead") kind = MoveKind::single_bead;
            else if (kind_name == "bisection") kind = MoveKind::bisection;
            else if (kind_name == "rigid") kind = MoveKind::rigid;
            else throw nb::value_error(("unknown move kind '" + kind_name + "'").c_str());
            if (kind == MoveKind::bisection && levels < 1)
                throw nb::value_error("bisection needs levels >= 1");
            if (static_cast<std::int64_t>(width) < counter_width(kind, levels))
                throw nb::value_error("counts has too few columns for a move");
            try {
                if (dof_name == "translation") {
                    if (t_ == nullptr) throw nb::value_error("a move acts on an absent DOF");
                    built.push_back(t_->make_move(kind, levels, *state_, action_ref_));
                } else if (dof_name == "rotation") {
                    if (r_ == nullptr) throw nb::value_error("a move acts on an absent DOF");
                    built.push_back(make_move(kind, levels, *r_, action_ref_, *state_));
                } else {
                    throw nb::value_error(("unknown dof '" + dof_name + "'").c_str());
                }
            } catch (const std::invalid_argument& err) {
                throw nb::value_error(err.what());
            }
        }
        const std::vector<double> w(weights.data(), weights.data() + n_moves);
        try {
            schedule_ = std::make_unique<Schedule>(std::move(built), w, scales_.data(),
                                                   counts_.data(), width);
        } catch (const std::invalid_argument& err) {
            throw nb::value_error(err.what());
        }
    }

    void run_steps(nb::object rng, std::int64_t n) {
        Rng r = rng_from_generator(rng);
        nb::gil_scoped_release release;
        schedule_->run_steps(r, n);
    }

    void attempt(nb::object rng, std::int64_t move, std::int64_t n) {
        check_move(move);
        Rng r = rng_from_generator(rng);
        nb::gil_scoped_release release;
        schedule_->attempt(r, static_cast<std::size_t>(move), n);
    }

    Np4 sample(nb::object rng, std::int64_t n_samples, std::int64_t between, int coord,
               std::int64_t move) {
        if (n_samples < 0 || between < 0) throw nb::value_error("counts must be >= 0");
        if (coord != 0 && coord != 1) throw nb::value_error("coord must be 0 (x) or 1 (u)");
        if (move != -1) check_move(move);
        const double* src = coord == 0 ? x_.data() : u_.data();
        const std::int64_t cw = coord == 0 ? d_ : w_;
        const std::size_t bead = static_cast<std::size_t>(M_ * N_ * cw);
        Rng r = rng_from_generator(rng);
        const std::size_t total = static_cast<std::size_t>(n_samples) * bead;
        double* out = new double[total > 0 ? total : 1];
        nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        Np4 arr(out, {static_cast<std::size_t>(n_samples), static_cast<std::size_t>(M_),
                      static_cast<std::size_t>(N_), static_cast<std::size_t>(cw)},
                owner);
        {
            nb::gil_scoped_release release;
            for (std::int64_t i = 0; i < n_samples; ++i) {
                if (move == -1) schedule_->run_steps(r, between);
                else schedule_->attempt(r, static_cast<std::size_t>(move), between);
                std::copy(src, src + bead, out + static_cast<std::size_t>(i) * bead);
            }
        }
        return arr;
    }

    double recompute() {
        return energy_->recompute(x_.data(), u_.data(), species_.data(), state_->work.data());
    }

    void project() {
        for (std::int64_t s = 0; s < M_; ++s)
            for (std::int64_t p = 0; p < N_; ++p) {
                if (t_ != nullptr) t_->project_bead(x_.data() + (s * N_ + p) * d_);
                if (r_ != nullptr) r_->project(u_.data() + (s * N_ + p) * w_);
            }
    }

    double kinetic_local(Arr<const double> x_end, Arr<const double> u_end) {
        expect(x_end, {N_, d_}, "x_end");
        expect(u_end, {N_, w_}, "u_end");
        return state_->trial.kinetic_local(x_end.data(), u_end.data(), species_.data(), N_, d_, w_,
                                           lam_.data(), B_.data());
    }

private:
    void check_move(std::int64_t move) const {
        if (move < 0 || static_cast<std::size_t>(move) >= schedule_->n_moves())
            throw nb::index_error("move index out of range");
    }

    // Python arguments (keep the arrays and the bound components alive).
    Path3 x_, u_;
    Arr<const std::int64_t> species_;
    Arr<const double> lam_, B_, weights_;
    Arr<double> scales_;
    Arr<std::int64_t> counts_;
    nb::object translation_, rotation_, action_, energy_obj_, trial_obj_;

    std::int64_t M_ = 0, N_ = 0, d_ = 0, w_ = 0;
    PyTranslationDOF* t_ = nullptr;
    LinearRotorDOF* r_ = nullptr;
    ActionRef action_ref_;
    std::unique_ptr<Energy> energy_;
    std::unique_ptr<State> state_;
    std::unique_ptr<Schedule> schedule_;
};

}  // namespace

void bind_engine(nb::module_& m) {
    nb::class_<PyEngine>(m, "Engine")
        .def(nb::init<Path3, Path3, Arr<const std::int64_t>, Arr<const double>,
                      Arr<const double>, nb::object, nb::object, nb::object, nb::object,
                      nb::object, const nb::list&, Arr<const double>, Arr<double>,
                      Arr<std::int64_t>>(),
             "x"_a.noconvert(), "u"_a.noconvert(), "species"_a.noconvert(), "lam"_a.noconvert(),
             "B"_a.noconvert(), "translation"_a.none(), "rotation"_a.none(), "action"_a, "energy"_a, "trial"_a,
             "moves"_a, "weights"_a.noconvert(), "scales"_a.noconvert(), "counts"_a.noconvert())
        .def("run_steps", &PyEngine::run_steps, "rng"_a, "n"_a)
        .def("attempt", &PyEngine::attempt, "rng"_a, "move"_a, "n"_a)
        .def("sample", &PyEngine::sample, "rng"_a, "n_samples"_a, "between"_a, "coord"_a,
             "move"_a = -1)
        .def("recompute", &PyEngine::recompute)
        .def("project", &PyEngine::project)
        .def("kinetic_local", &PyEngine::kinetic_local, "x_end"_a, "u_end"_a);
}

}  // namespace pigs
