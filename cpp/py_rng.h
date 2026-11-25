// Binding-side helper: an Rng from a numpy.random.Generator. Not for engine headers.
#pragma once

#include <nanobind/nanobind.h>

#include "rng.h"

namespace pigs {

// The Rng drawing from `generator.bit_generator`. The caller keeps `generator` alive for as
// long as the Rng is used (an argument of the bound function does). Draws take no lock, so
// the generator must not be used from another thread meanwhile (hold the GIL, or the
// Python-side `bit_generator.lock`).
inline Rng rng_from_generator(nanobind::handle generator) {
    namespace nb = nanobind;
    nb::object capsule = generator.attr("bit_generator").attr("capsule");
    void* p = PyCapsule_GetPointer(capsule.ptr(), "BitGenerator");
    if (p == nullptr) throw nb::python_error();
    return Rng(static_cast<bitgen_t*>(p));
}

}  // namespace pigs
