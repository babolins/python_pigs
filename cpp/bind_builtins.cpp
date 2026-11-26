// pigs._core.builtin_terms() and pigs._core.builtin_plugin(): the built-in physics terms
// (pigs/builtins.h) as plugins precompiled into this module, for D = 0..3 and both boundaries.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bindings.h"
#include "pigs/builtins.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace pigs {
namespace {

using ParamArr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

// A built-in plugin as a Python object: owns the plugin, and the parameter arrays and the
// pointer tables it reads (live, so in-place changes of the arrays take effect).
struct BuiltinPlugin {
    std::string family;
    std::uintptr_t address = 0;
    std::vector<nb::object> arrays;
    std::vector<const double*> data;
    std::vector<std::vector<std::int64_t>> shapes;
    std::vector<const std::int64_t*> shape_ptrs;
    PigsTermParams params{};
    std::array<double, 3> box{};
    double cutoff = 0.0;
    std::shared_ptr<void> plugin;
    PigsEnergyTerm eterm{};
    PigsTrialTerm tterm{};
};

template <class T>
constexpr bool is_trial = HasOneBodyDerivs<T> || HasPairDerivs<T>;

template <class T, int D, class B>
void build_db(BuiltinPlugin& b) {
    PigsSetup s{PIGS_ABI_VERSION, D, b.box.data(), 1, &b.params, &b.cutoff};
    if constexpr (is_trial<T>) {
        auto p = std::make_shared<TrialPlugin<D, B, T>>(s);
        b.tterm = p->term();
        b.address = reinterpret_cast<std::uintptr_t>(&b.tterm);
        b.family = "trial";
        b.plugin = p;
    } else {
        auto p = std::make_shared<EnergyPlugin<D, B, T>>(s);
        b.eterm = p->term();
        b.address = reinterpret_cast<std::uintptr_t>(&b.eterm);
        b.family = "energy";
        b.plugin = p;
    }
}

template <class T>
void build(BuiltinPlugin& b, int ndim, bool periodic) {
    const auto go = [&]<int D>() {
        if constexpr (D == 0) {
            build_db<T, D, Open>(b);  // no spatial dimensions: nothing to be periodic in
        } else if (periodic)
            build_db<T, D, Periodic>(b);
        else
            build_db<T, D, Open>(b);
    };
    switch (ndim) {
        case 0: go.template operator()<0>(); break;
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        default: throw nb::value_error("ndim must be 0, 1, 2 or 3");
    }
}

struct Entry {
    PigsTermInfo info;
    void (*build)(BuiltinPlugin&, int, bool);
};

template <class T>
Entry entry() {
    return {detail::term_info<T>(), &build<T>};
}

const std::vector<Entry>& registry() {
    static const std::vector<Entry> r = {
        entry<builtin::HarmonicTrap>(),
        entry<builtin::QuarticTrap>(),
        entry<builtin::ExternalField>(),
        entry<builtin::DipoleDipole>(),
        entry<builtin::DipoleDipoleFixed>(),
        entry<IncludedImages<builtin::CouplingTensor>>(),
        entry<builtin::GaussianTrial>(),
        entry<builtin::ExponentialTrial>(),
        entry<builtin::FieldAlignedRotorTrial>(),
        entry<builtin::PairGaussianTrial>(),
    };
    return r;
}

nb::dict builtin_terms() {
    nb::dict out;
    for (const Entry& e : registry()) {
        nb::dict d;
        d["name"] = std::string(e.info.name);
        d["kind"] = e.info.kind;
        d["has_one_body"] = static_cast<bool>(e.info.has_one_body);
        d["has_pair"] = static_cast<bool>(e.info.has_pair);
        d["pairwise"] = static_cast<bool>(e.info.pairwise);
        nb::list fields;
        for (int k = 0; k < e.info.n_fields; ++k)
            fields.append(nb::make_tuple(std::string(e.info.fields[k].name), e.info.fields[k].ndim));
        d["fields"] = fields;
        out[e.info.name] = d;
    }
    return out;
}

std::unique_ptr<BuiltinPlugin> builtin_plugin(const std::string& name, int ndim, bool periodic,
                                              nb::ndarray<const double, nb::ndim<1>, nb::c_contig,
                                                          nb::device::cpu> box,
                                              double cutoff, const nb::list& params) {
    const Entry* entry = nullptr;
    for (const Entry& e : registry())
        if (name == e.info.name) entry = &e;
    if (entry == nullptr) throw nb::key_error(("no built-in term named '" + name + "'").c_str());
    if (static_cast<int>(box.shape(0)) != ndim) throw nb::value_error("box must have length ndim");
    if (static_cast<int>(params.size()) != entry->info.n_fields)
        throw nb::value_error(("'" + name + "' takes " + std::to_string(entry->info.n_fields) +
                               " parameter arrays")
                                  .c_str());
    auto b = std::make_unique<BuiltinPlugin>();
    for (int a = 0; a < ndim; ++a) b->box[static_cast<std::size_t>(a)] = box.data()[a];
    b->cutoff = cutoff;
    const auto nf = static_cast<std::size_t>(entry->info.n_fields);
    b->shapes.resize(nf);
    for (std::size_t k = 0; k < nf; ++k) {
        // convert=false: the plugin must read the caller's array itself, not a copy.
        ParamArr arr;
        if (!nb::try_cast<ParamArr>(params[k], arr, false))
            throw nb::type_error(("parameter '" + std::string(entry->info.fields[k].name) +
                                  "' must be a C-contiguous float64 array")
                                     .c_str());
        const int want = entry->info.fields[k].ndim;
        if (static_cast<int>(arr.ndim()) != want)
            throw nb::value_error(("parameter '" + std::string(entry->info.fields[k].name) +
                                   "' must have " + std::to_string(want) + " dimensions")
                                      .c_str());
        for (std::size_t a = 0; a < arr.ndim(); ++a)
            b->shapes[k].push_back(static_cast<std::int64_t>(arr.shape(a)));
        b->arrays.push_back(nb::borrow(params[k]));
        b->data.push_back(arr.data());
    }
    for (std::size_t k = 0; k < nf; ++k) b->shape_ptrs.push_back(b->shapes[k].data());
    b->params = PigsTermParams{b->data.data(), b->shape_ptrs.data()};
    entry->build(*b, ndim, periodic);
    return b;
}

}  // namespace

void bind_builtins(nb::module_& m) {
    nb::class_<BuiltinPlugin>(m, "BuiltinPlugin")
        .def_prop_ro("address", [](const BuiltinPlugin& b) { return b.address; })
        .def_prop_ro("family", [](const BuiltinPlugin& b) { return b.family; });
    m.def("builtin_terms", &builtin_terms,
          "Info of the built-in terms: name -> dict(name, kind, has_one_body, has_pair, "
          "pairwise, fields=[(name, ndim)]).");
    m.def("builtin_plugin", &builtin_plugin, "name"_a, "ndim"_a, "periodic"_a, "box"_a, "cutoff"_a,
          "params"_a,
          "A precompiled plugin of a built-in term (.address, .family); keeps the parameter "
          "arrays alive and reads them at every call.");
}

}  // namespace pigs
