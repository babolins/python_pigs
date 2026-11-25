// Test bindings (pigs._core.testing.Energy) for energy.h: the cache over Numba-exported (or
// other) energy plugins, called with NumPy arrays. The cache arrays are shared, not copied.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bindings.h"
#include "energy.h"

namespace nb = nanobind;

namespace pigs {

namespace {

using RoArr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using RwArr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
using Species = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class A>
void expect(const A& a, std::initializer_list<std::int64_t> shape, const char* name) {
    bool ok = a.ndim() == shape.size();
    std::size_t k = 0;
    for (std::int64_t s : shape) {
        if (!ok) break;
        ok = static_cast<std::int64_t>(a.shape(k++)) == s;
    }
    if (!ok) throw std::invalid_argument(std::string(name) + " has the wrong shape");
}

class PyEnergy {
public:
    PyEnergy(const nb::list& plugins, const std::string& strategy, RwArr v_slice,
             RwArr e_particle, RwArr pair)
        : strategy_(parse_cache_strategy(strategy)),
          v_slice_(v_slice),
          e_particle_(e_particle),
          pair_(pair),
          m_(static_cast<std::int64_t>(v_slice.shape(0))),
          n_(static_cast<std::int64_t>(e_particle.shape(1))) {
        expect(v_slice, {m_}, "v_slice");
        expect(e_particle, {m_, n_}, "e_particle");
        if (strategy_ == CacheStrategy::pair) {
            expect(pair, {m_, n_, n_}, "pair");
        } else if (pair.size() != 0) {
            throw std::invalid_argument("pair must have shape (0, 0, 0) unless strategy is 'pair'");
        }
        if (plugins.size() == 0) throw std::invalid_argument("at least one plugin is needed");
        for (nb::handle h : plugins) {
            plugins_.push_back(nb::borrow(h));
            const auto address = nb::cast<std::uintptr_t>(plugins_.back().attr("address"));
            const auto* t = reinterpret_cast<const PigsEnergyTerm*>(address);
            if (t == nullptr || t->abi_version != PIGS_ABI_VERSION)
                throw std::invalid_argument("energy plugin with a different ABI version");
            if (t->particle_energy == nullptr || t->slice_energy == nullptr)
                throw std::invalid_argument("energy plugin without functions");
            terms_.push_back(*t);
        }
        // Validates "particle"/"pair" against non-pairwise plugins (d, w do not matter here).
        make(0, 0);
    }

    double particle_energy(RoArr x_s, RoArr u_s, std::int64_t p, RoArr xp, RoArr up,
                           Species species, RwArr pair_out) {
        Energy& e = slice(x_s, u_s, species, pair_out);
        check_particle(p, xp, up, e);
        return e.particle_energy(x_s.data(), u_s.data(), species.data(), p, xp.data(), up.data(),
                                 pair_out.data(), work_.data());
    }

    double slice_energy(RoArr x_s, RoArr u_s, Species species, RwArr e_out) {
        Energy& e = slice(x_s, u_s, species, e_out);
        return e.slice_energy(x_s.data(), u_s.data(), species.data(), e_out.data(), work_.data());
    }

    double delta(RoArr x_s, RoArr u_s, std::int64_t s, std::int64_t p, RoArr xp, RoArr up,
                 Species species, RwArr pair_out) {
        Energy& e = slice(x_s, u_s, species, pair_out);
        check_particle(p, xp, up, e);
        check_slice(s);
        return e.delta(x_s.data(), u_s.data(), s, p, xp.data(), up.data(), species.data(),
                       pair_out.data(), work_.data());
    }

    void commit(RwArr x_s, RwArr u_s, std::int64_t s, std::int64_t p, RoArr xp, RoArr up,
                Species species, double dv, RwArr pair_out) {
        Energy& e = slice(x_s, u_s, species, pair_out);
        check_particle(p, xp, up, e);
        check_slice(s);
        e.commit(x_s.data(), u_s.data(), s, p, xp.data(), up.data(), species.data(), dv,
                 pair_out.data(), work_.data());
    }

    double recompute(RoArr x, RoArr u, Species species) {
        if (x.ndim() != 3 || u.ndim() != 3 || static_cast<std::int64_t>(x.shape(0)) != m_ ||
            static_cast<std::int64_t>(u.shape(0)) != m_ ||
            static_cast<std::int64_t>(x.shape(1)) != n_ ||
            static_cast<std::int64_t>(u.shape(1)) != n_)
            throw std::invalid_argument("x and u must have shapes (M, N, d) and (M, N, w)");
        if (static_cast<std::int64_t>(species.shape(0)) != n_)
            throw std::invalid_argument("species must have length N");
        Energy& e = make(static_cast<std::int64_t>(x.shape(2)), static_cast<std::int64_t>(u.shape(2)));
        return e.recompute(x.data(), u.data(), species.data(), work_.data());
    }

private:
    // The Energy for the (d, w) of the arrays at hand (rebuilt when they change).
    Energy& make(std::int64_t d, std::int64_t w) {
        if (!energy_ || d != d_ || w != w_) {
            energy_ = std::make_unique<Energy>(
                terms_, strategy_, v_slice_.data(), e_particle_.data(),
                pair_.size() != 0 ? pair_.data() : nullptr, m_, n_, d, w);
            d_ = d;
            w_ = w;
        }
        return *energy_;
    }

    template <class X, class U, class Out>
    Energy& slice(const X& x_s, const U& u_s, const Species& species, const Out& out) {
        if (x_s.ndim() != 2 || u_s.ndim() != 2 || static_cast<std::int64_t>(x_s.shape(0)) != n_ ||
            static_cast<std::int64_t>(u_s.shape(0)) != n_)
            throw std::invalid_argument("x_s and u_s must have shapes (N, d) and (N, w)");
        if (static_cast<std::int64_t>(species.shape(0)) != n_ || out.ndim() != 1 ||
            static_cast<std::int64_t>(out.shape(0)) != n_)
            throw std::invalid_argument("species and pair_out/e_out must have length N");
        return make(static_cast<std::int64_t>(x_s.shape(1)), static_cast<std::int64_t>(u_s.shape(1)));
    }

    void check_particle(std::int64_t p, const RoArr& xp, const RoArr& up, const Energy&) const {
        if (p < 0 || p >= n_) throw std::out_of_range("particle index out of range");
        if (xp.ndim() != 1 || static_cast<std::int64_t>(xp.shape(0)) != d_ || up.ndim() != 1 ||
            static_cast<std::int64_t>(up.shape(0)) != w_)
            throw std::invalid_argument("xp and up must have shapes (d,) and (w,)");
    }

    void check_slice(std::int64_t s) const {
        if (s < 0 || s >= m_) throw std::out_of_range("slice index out of range");
    }

    CacheStrategy strategy_;
    std::vector<nb::object> plugins_;  // keep the plugins (cfuncs, tables, params) alive
    std::vector<PigsEnergyTerm> terms_;
    RwArr v_slice_, e_particle_, pair_;  // the shared cache arrays
    std::int64_t m_, n_, d_ = -1, w_ = -1;
    std::unique_ptr<Energy> energy_;
    std::array<double, PIGS_WORK_SIZE> work_{};
};

}  // namespace

void bind_energy(nb::module_& m) {
    nb::class_<PyEnergy>(m, "Energy")
        .def(nb::init<const nb::list&, const std::string&, RwArr, RwArr, RwArr>(),
             nb::arg("plugins"), nb::arg("strategy"), nb::arg("v_slice"), nb::arg("e_particle"),
             nb::arg("pair"))
        .def("particle_energy", &PyEnergy::particle_energy, nb::arg("x_s"), nb::arg("u_s"),
             nb::arg("p"), nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("pair_out"))
        .def("slice_energy", &PyEnergy::slice_energy, nb::arg("x_s"), nb::arg("u_s"),
             nb::arg("species"), nb::arg("e_out"))
        .def("delta", &PyEnergy::delta, nb::arg("x_s"), nb::arg("u_s"), nb::arg("s"), nb::arg("p"),
             nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("pair_out"))
        .def("commit", &PyEnergy::commit, nb::arg("x_s"), nb::arg("u_s"), nb::arg("s"),
             nb::arg("p"), nb::arg("xp"), nb::arg("up"), nb::arg("species"), nb::arg("dv"),
             nb::arg("pair_out"))
        .def("recompute", &PyEnergy::recompute, nb::arg("x"), nb::arg("u"), nb::arg("species"));
}

}  // namespace pigs
